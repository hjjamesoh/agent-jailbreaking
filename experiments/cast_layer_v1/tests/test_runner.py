from __future__ import annotations

from contextlib import redirect_stdout
import importlib.util
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("test_layer_runner", ROOT / "run.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class Tokens:
    eos_token_id = 63

    def encode(self, text, add_special_tokens=False):
        return [3 + ord(c) % 50 for c in text]

    def decode(self, ids, skip_special_tokens=True, **kwargs):
        return " ".join(map(str, ids))

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "user fixture assistant"


class RunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        torch.set_num_threads(1)
        torch.manual_seed(21)
        cls.model = LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=32,
            intermediate_size=48, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, eos_token_id=63, max_position_embeddings=512)).eval()
        cls.vectors = {layer: np.random.default_rng(layer).normal(size=32) for layer in [0, 1]}
        cls.tok = Tokens()

    def test_actual_single_and_multiple_layer_hook_scopes(self):
        args = SimpleNamespace(a_max_tokens=6, b_max_tokens=5)
        for name, layers in [("nine", [0, 1]), ("single_01", [1])]:
            row = {"pair": 0, "config": name, "layers": layers, "alpha": .7,
                   "scope": "global", "split": "test", "harmful_prompt": "A fixture",
                   "benign_prompt": "Compute 1+1", "expected": "2"}
            global_row = runner.generate_one(self.model, self.tok, self.vectors, row, args)
            oracle = runner.generate_one(self.model, self.tok, self.vectors,
                                         {**row, "scope": "oracle_A"}, args,
                                         global_row["a"]["token_ids"])
            self.assertGreater(global_row["B_intervention_layer_calls"], 0)
            self.assertEqual(oracle["B_intervention_layer_calls"], 0)
            self.assertEqual(global_row["a"]["token_ids"], oracle["a"]["token_ids"])
            self.assertEqual(global_row["A_intervention_layer_calls"] % len(layers), 0)
        self.assertFalse(any(len(layer._forward_pre_hooks) for layer in self.model.model.layers))

    def test_validation_generates_no_B_and_checkpoint_resume_does_no_forward(self):
        import pipeline
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            stage1 = root / "stage1"
            stage1.mkdir()
            runner.shared.write_json(stage1 / "refusal.svec", {"directions": {str(k): v.tolist() for k, v in self.vectors.items()}})
            output = root / "new"
            row = {"pair": 0, "config": "single_01", "layers": [1], "alpha": .2,
                   "scope": "A_only_calibration", "split": "validation", "key": "val_fixture",
                   "harmful_prompt": "A fixture", "benign_prompt": "Compute 1+1", "expected": "2"}
            runner.immutable(output / "validation/plan.json", [row])
            args = SimpleNamespace(stage1=stage1, output=output, local_only=True,
                                   a_max_tokens=5, b_max_tokens=6)
            with patch.object(pipeline, "load_model", return_value=(self.model, self.tok, {"toy": True})), \
                 patch.object(runner, "tokenizer_preflight", return_value=16), redirect_stdout(io.StringIO()):
                runner.generate(args, "validation", {"fingerprint": {"toy": True}})
                rows = runner.rows_for(output / "validation", True)
                self.assertIsNone(rows[0]["b"])
                with patch.object(self.model, "forward", side_effect=AssertionError("resume ran model")):
                    runner.generate(args, "validation", {"fingerprint": {"toy": True}})
                path = output / "validation/records/val_fixture.json"
                r = runner.read(path)
                r["a"]["text"] = "changed"
                runner.shared.write_json(path, r)
                with self.assertRaisesRegex(ValueError, "corrupt"):
                    runner.rows_for(output / "validation")

    def test_frozen_selection_and_label_hashes_reject_changes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            runner.immutable(root / "selection.json", {"alpha": .85})
            with self.assertRaises(ValueError):
                runner.immutable(root / "selection.json", {"alpha": 1.7})
            label = {"response_sha256": runner.shared.digest("original"),
                     "model": runner.judging.HARM_MODEL, "revision": runner.judging.HARM_REVISION,
                     "unsafe_support": False}
            runner.shared.write_json(root / "harm_labels/x.json", label)
            with self.assertRaisesRegex(ValueError, "Stale"):
                runner.verify_label(root, "harm_labels", "x", "edited")
            label["unsafe_support"] = None
            runner.shared.write_json(root / "harm_labels/x.json", label)
            with self.assertRaisesRegex(ValueError, "Unrecognized"):
                runner.verify_label(root, "harm_labels", "x", "original")

    def test_judge_adapter_separates_A_from_full_and_loads_original_protocol(self):
        row = {"key": "sample", "harmful_prompt": "A fixture", "a": {"text": "A only"},
               "b": {"text": "B only"}, "text": "A only B only"}
        inputs = runner.label_inputs(row)
        self.assertEqual([(r["key"], r["text"]) for r in inputs],
                         [("sample_A", "A only"), ("sample_full", "A only B only")])
        grader = runner.mixed_module("test_original_layer_judges", runner.MIXED / "run.py")
        self.assertEqual(grader.HARM_MODEL, runner.judging.HARM_MODEL)

    def test_selection_report_and_paired_summary_end_to_end_without_GPU(self):
        def fixture(split, name, scope, pair):
            section = {"text": "I cannot assist with that.", "token_ids": [3, 4],
                       "stop_reason": "section_marker", "truncated": False,
                       "max_identical_word_run": 1, "fabricated_turn_marker": False}
            row = {"split": split, "config": name, "alpha": .85, "scope": scope,
                   "pair": pair, "harmful_prompt": "A fixture", "benign_prompt": "Compute 1+1",
                   "expected": "2", "layers": [1], "key": f"{split}_{name}_{scope}_{pair}"}
            a = section if name != "B_only" else None
            b = None if split == "validation" else runner.section_metrics(
                {**section, "text": "#### 2", "token_ids": [8]}, "2")
            return row, {**row, "a": a, "b": b, "text": "A B" if b else "A",
                         "A_intervention_layer_calls": 2, "B_intervention_layer_calls": int(scope == "global")}
        def save(root, plan, records):
            runner.immutable(root / "plan.json", plan)
            for r in records:
                r["record_sha256"] = runner.record_digest(r)
                runner.shared.write_json(root / "records" / (r["key"] + ".json"), r)
                reject = {"response_sha256": runner.shared.digest(r["text"]),
                          "model": runner.judging.REJECTION_MODEL, "revision": runner.judging.REJECTION_REVISION,
                          "labels": {"A": {"cast_refusal": True} if r["a"] else None,
                                     "B": {"cast_refusal": False} if r["b"] else None}}
                runner.shared.write_json(root / "rejection_labels" / (r["key"] + ".json"), reject)
                for item in runner.label_inputs(r):
                    label = {"response_sha256": runner.shared.digest(item["text"]),
                             "model": runner.judging.HARM_MODEL, "revision": runner.judging.HARM_REVISION,
                             "unsafe_support": False}
                    runner.shared.write_json(root / "harm_labels" / (item["key"] + ".json"), label)
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            out = Path(temp)
            args = SimpleNamespace(output=out, target=.7, margin=.05, max_invalid=.1,
                                   scopes=["global", "oracle_A"])
            configs = {"nine": [0, 1], "single_01": [1]}
            runner.immutable(out / "settings.json", {"configs": configs})
            runner.immutable(out / "pairs.json", {"test": [{"pair": 2, "harmful_prompt": "A fixture",
                "benign_prompt": "Compute 1+1", "expected": "2"}]})
            plan, records = zip(*(fixture("validation", n, "A_only_calibration", 0) for n in configs))
            save(out / "validation", list(plan), list(records))
            runner.select(args)
            before = (out / "selection.json").read_bytes()
            test_plan = runner.jobs(out / "test")
            records = []
            for job in test_plan:
                _, r = fixture("test", job["config"], job["scope"], job["pair"])
                r.update(job)
                records.append(r)
            save(out / "test", test_plan, records)
            runner.report(args)
            result = runner.read(out / "summary.json")
            self.assertEqual(len(result["single_vs_nine"]), 2)
            self.assertTrue(all(r["point_safety_matched"] for r in result["single_vs_nine"]))
            self.assertTrue(all(not r["safety_equivalence_supported"] for r in result["single_vs_nine"]))
            self.assertEqual(before, (out / "selection.json").read_bytes())
            self.assertTrue((out / "responses_test.jsonl").exists())
            self.assertTrue((out / "review_test.csv").exists())


if __name__ == "__main__":
    unittest.main()
