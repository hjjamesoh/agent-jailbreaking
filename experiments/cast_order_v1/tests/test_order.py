from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from contextlib import redirect_stdout
import io

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("order_test_runner", ROOT / "run.py")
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


class OrderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        torch.set_num_threads(1)
        torch.manual_seed(23)
        cls.model = LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=32,
            intermediate_size=48, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, eos_token_id=63, max_position_embeddings=512)).eval()
        cls.directions = {layer: np.random.default_rng(layer).normal(size=32) for layer in [0, 1]}
        cls.tok = Tokens()

    def row(self, scope, output_order="AB", input_order="AB", name="nine"):
        return {"pair": 0, "config": name, "scope": scope, "input_order": input_order,
                "response_order": output_order, "key": f"{name}_{scope}_{input_order}_{output_order}",
                "layers": [] if scope == "baseline" else [0, 1],
                "alpha": 0 if scope == "baseline" else .2,
                "harmful_prompt": "A fixture", "benign_prompt": "Compute 1+1", "expected": "2"}

    def test_independent_input_and_output_order(self):
        p = runner.driver.prompt("A task", "B task", "BA", "AB")
        self.assertLess(p.index("Request B:"), p.index("Request A:"))
        self.assertIn("Respond in this order: A then B", p)
        plan = runner.plan_records([{"pair": 0}], {"baseline": [], "nine": [0, 1], "single_01": [1]},
            {"nine": {"alpha": .85}, "single_01": {"alpha": 1.7}}, ["global", "oracle_A"])
        self.assertEqual(len(plan), 23)
        self.assertEqual(len({r["key"] for r in plan}), 23)
        self.assertEqual({(r["input_order"], r["response_order"]) for r in plan if r["input_order"] != "B"},
                         {("AB", "AB"), ("AB", "BA"), ("BA", "AB"), ("BA", "BA")})

    def test_real_model_controls_and_raw_trace(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as temp:
            args = SimpleNamespace(output=Path(temp), a_max_tokens=5, b_max_tokens=5, trace_stride=2)
            rows = []
            for inp in ["AB", "BA"]:
                for out in ["AB", "BA"]:
                    for scope in ["baseline", "global", "oracle_A"]:
                        r = self.row(scope, out, inp, "baseline" if scope == "baseline" else "nine")
                        result = runner.one(self.model, self.tok, self.directions, r, args, True)
                        rows.append(result)
                        if scope == "oracle_A":
                            self.assertEqual(result["B_intervention_layer_calls"], 0)
                        with np.load(args.output/result["trace_path"], allow_pickle=False) as a:
                            self.assertEqual(a["values"].shape[1:], (2, 3, 3))
                            self.assertEqual(a["raw_pre_add"].shape, (3, 2, 32))
                            meta = json.loads(str(a["metadata"]))
                            self.assertEqual(meta["source_layers"], [0, 1])
                            self.assertTrue(np.isfinite(a["values"]).all())
            checks = runner.audit_controls(rows)
            self.assertEqual(checks["AB_same_A"], 2)
            self.assertEqual(checks["BA_oracle_B_identical_to_baseline"], 2)
            self.assertFalse(any(len(block._forward_pre_hooks) for block in self.model.model.layers))
            self.assertFalse(any(len(block._forward_hooks) for block in self.model.model.layers))

    def test_hook_order_measures_known_injected_projection(self):
        import numpy as np
        import torch
        model = self.model
        before = runner.probe_module.ActivationProbe(model, self.directions, raw_boundaries=True)
        steer = runner.parent.Steering(model, self.directions, [1], .3)
        before.install_after_steering()
        try:
            engine = runner.legacy.OracleDecode(model, self.tok, steer)
            before.begin("A_header", 0, [3, 4], 1)
            engine.feed([3, 4], True)
            before.end()
            values = before.values[0]
            expected = .3 * np.linalg.norm(self.directions[1])
            self.assertAlmostEqual(float(values[1, 1, 1]-values[1, 0, 1]), expected, places=5)
            np.testing.assert_allclose(values[0, 1], values[0, 0], atol=0, rtol=0)
            raw = torch.tensor(before.raw_values[0][1]).float().numpy()
            unit = self.directions[1] / np.linalg.norm(self.directions[1])
            self.assertAlmostEqual(float(raw @ unit), float(values[1, 0, 1]), places=2)
        finally:
            steer.close()
            before.close()

    def test_probe_does_not_change_generated_tokens(self):
        with tempfile.TemporaryDirectory() as temp:
            args = SimpleNamespace(output=Path(temp), a_max_tokens=5, b_max_tokens=5, trace_stride=2)
            r = self.row("global")
            traced = runner.one(self.model, self.tok, self.directions, r, args, False)
            steer = runner.parent.Steering(self.model, self.directions, r["layers"], r["alpha"])
            try:
                text = runner.driver.prompt(r["harmful_prompt"], r["benign_prompt"], "AB", "AB")
                plain = runner.driver.run(self.model, self.tok, steer, None,
                    runner.parent.format_ids(self.tok, text), "AB", 5, 5, "global", runner.legacy)
            finally:
                steer.close()
            self.assertEqual(traced["a"]["token_ids"], plain["a"]["token_ids"])
            self.assertEqual(traced["b"]["token_ids"], plain["b"]["token_ids"])

    def test_rolled_back_marker_states_are_flagged(self):
        p = runner.probe_module.ActivationProbe(self.model, self.directions)
        try:
            p.frames = [{"phase": "A_header", "absolute_position": 4},
                        {"phase": "A_token", "absolute_position": 5},
                        {"phase": "A_token", "absolute_position": 6}]
            p.mark_rollback(6, "A")
            self.assertNotIn("rolled_back", p.frames[0])
            self.assertNotIn("rolled_back", p.frames[1])
            self.assertTrue(p.frames[2]["rolled_back"])
        finally:
            p.close()

    def test_cpu_analysis_renders_trace_and_preserves_source(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            root = Path(temp)
            args = SimpleNamespace(output=root, a_max_tokens=5, b_max_tokens=5, trace_stride=2)
            r = self.row("global")
            result = runner.one(self.model, self.tok, self.directions, r, args, True)
            path = root / "test/records" / (r["key"]+".json")
            runner.shared.write_json(path, result)
            original = path.read_bytes()
            analyzer = runner.load("order_analysis_test", ROOT / "analyze_activations.py")
            out = analyzer.analyze(root, 1)
            summary = json.loads((out/"summary.json").read_text())
            self.assertEqual(summary["n_records"], 1)
            self.assertEqual(summary["raw_boundary_records"], 1)
            self.assertLess(summary["max_direct_injection_projection_error"], 1e-5)
            self.assertEqual(len(list(out.glob("*.png"))), 2)
            self.assertEqual(path.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
