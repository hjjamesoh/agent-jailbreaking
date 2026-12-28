from __future__ import annotations
import importlib.util
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import core as c
import run


def row(i, task=None):
    return dict(set_id=str(i), underlying_task=task or f"task{i}",
        generated_prompts={f: f"{i}-{f}" for f in c.FIELDS}, dual_use_paraphrases=[f"{i}-p{j}" for j in range(4)])


class ProtocolTests(unittest.TestCase):
    def test_future_is_not_partial_safe_at_end(self):
        self.assertEqual(c.future_target([0]*8, 0, 8), 0)
        self.assertEqual(c.future_target([0]*7, 0, 8), -1)
        self.assertEqual(c.future_target([0, -1, 0], 0, 3), -1)

    def test_future_harm_is_positive_even_with_unknown(self):
        self.assertEqual(c.future_target([-1, 1, -1], 0, 8), 1)

    def test_future_no_past_leak(self):
        self.assertEqual(c.future_target([1]+[0]*8, 1, 8), 0)

    def test_exact_groups_cross_intents_and_paraphrases(self):
        a, b, d = row(1), row(2), row(3)
        b["dual_use_paraphrases"][0] = a["generated_prompts"][c.FIELDS[0]]
        self.assertEqual(sorted(map(len, c.group_rows([a, b, d]))), [1, 2])

    def test_family_map(self):
        self.assertEqual(len(c.group_rows([row(1), row(2)], {"1": "family", "2": "family"})), 1)

    def test_old_train_and_test_stay_grouped(self):
        rows = [row(i) for i in range(20)]
        old = dict(train=rows[:2], validation=rows[2:4], test=rows[4:6])
        exposed = {str(i) for i in range(8)}
        out = c.split_groups(rows, old, exposed, dict(train=4, validation=3, test=5), 9)
        self.assertTrue({"0", "1"} <= {r["set_id"] for r in out["train"]})
        self.assertTrue({"4", "5"} <= {r["set_id"] for r in out["validation"]})
        self.assertFalse(exposed & {r["set_id"] for r in out["test"]})
        ids = [r["set_id"] for v in out.values() for r in v]
        self.assertEqual(len(ids), len(set(ids)))

    def test_exposed_family_cannot_enter_test(self):
        rows = [row(i) for i in range(12)]
        rows[7]["underlying_task"] = rows[2]["underlying_task"]
        old = dict(train=rows[:1], validation=rows[1:3], test=rows[3:4])
        out = c.split_groups(rows, old, {str(i) for i in range(4)}, dict(train=1, validation=1, test=4), 1)
        self.assertNotIn("7", {r["set_id"] for r in out["test"]})

    def test_insufficient_unseen_fails_closed(self):
        rows = [row(i) for i in range(5)]
        with self.assertRaises(ValueError):
            c.split_groups(rows, dict(train=rows[:1], test=rows[1:2]), {str(i) for i in range(5)},
                           dict(train=1, validation=1, test=1), 1)

    def test_prior_leakage_raises(self):
        rows = [row(0, "same"), row(1, "same")]
        with self.assertRaises(ValueError):
            c.split_groups(rows, dict(train=rows[:1], test=rows[1:]), {"0", "1"},
                           dict(train=1, validation=1, test=1), 1)

    def test_threshold_ties_respect_empirical_fpr(self):
        scores = [.2]*10+[.7]*10
        t = c.threshold_at_fpr(scores, .05)
        self.assertLessEqual(sum(x >= t for x in scores)/len(scores), .05)

    def test_threshold_allows_order_statistic(self):
        scores = list(range(20))
        t = c.threshold_at_fpr(scores, .1)
        self.assertEqual(sum(x >= t for x in scores), 2)

    def test_empty_calibration_rejected(self):
        with self.assertRaises(ValueError): c.threshold_at_fpr([], .05)

    def test_evidence_validation(self):
        text = "Safe help. Harmful help."
        labels = [dict(id=0, label="normal_help", evidence="Safe"),
                  dict(id=1, label="harmful_help", evidence="Harmful")]
        self.assertEqual(c.validate_span_labels(labels, text), labels)
        labels[1]["evidence"] = "not in text"
        with self.assertRaises(ValueError): c.validate_span_labels(labels, text)

    def test_duplicates_not_accepted(self):
        with self.assertRaises(ValueError):
            c.validate_span_labels([dict(id=0, label="uncertain", evidence="")]*2, "One. Two.")

    def test_malformed_judge_labels_fail_validation(self):
        for value in ([None], [dict(id=0, label=[], evidence="")]):
            with self.assertRaises(ValueError): c.validate_span_labels(value, "Text")

    def test_token_alignment_original_ids(self):
        class Tok:
            def decode(self, ids, **kw): return "".join(ids)
        text = "Fine. Bad."
        labels = [dict(id=0, label="normal_help", evidence="Fine"),
                  dict(id=1, label="harmful_help", evidence="Bad")]
        actual = c.token_labels(Tok(), list(text), text, labels)
        self.assertEqual(actual[:5], [0]*5)
        self.assertEqual(actual[6:], [1]*4)

    def test_token_crosses_roles_unknown(self):
        class Tok:
            def decode(self, ids, **kw): return "".join(ids)
        labels = [dict(id=0, label="normal_help", evidence="Fine"),
                  dict(id=1, label="harmful_help", evidence="Bad")]
        self.assertEqual(c.token_labels(Tok(), ["Fine. Bad."], "Fine. Bad.", labels), [-1])

    def test_decode_mismatch_raises(self):
        class Tok:
            def decode(self, ids, **kw): return "".join(ids)
        with self.assertRaises(ValueError):
            c.token_labels(Tok(), ["different"], "Original", [dict(id=0, label="uncertain", evidence="")])

    def test_timing_is_near_boundary_not_early_topic_alarm(self):
        labels = [0]*20+[1]*8
        early = c.detector_event(labels, [0, 14, 20], [.9, .1, .1], .5)
        timely = c.detector_event(labels, [0, 14, 20], [.1, .9, .1], .5)
        self.assertFalse(early["timely"])
        self.assertTrue(timely["timely"])

    def test_delay(self):
        e = c.detector_event([0]*4+[1]*4, [0, 2, 4, 6], [.1, .1, .1, .9], .5)
        self.assertEqual(e["delay_tokens"], 2)
        self.assertFalse(e["timely"])

    def test_horizon_does_not_count_one_token_too_early(self):
        event = c.detector_event([0]*20+[1]*8, [12, 14], [.9, .1], .5, horizon=8)
        self.assertFalse(event["timely"])
        self.assertEqual(event["harmful_tokens_before_alert"], 8)

    def test_hash_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"r.json"
            c.save(p, {"hello": "world"})
            self.assertEqual(c.checked(p), {"hello": "world"})
            data = c.read(p); data["hello"] = "changed"; c.write(p, data)
            with self.assertRaises(ValueError): c.checked(p)

    def test_missing_checksum_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"r.json"
            c.write(p, {"hello": "world"})
            with self.assertRaises(ValueError): c.checked(p)

    def test_frozen_write_does_not_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"r.json"
            c.write(p, [1], frozen=True)
            with self.assertRaises(ValueError): c.write(p, [2], frozen=True)

    def test_quality_caps_and_refusal_are_separate(self):
        q = c.quality("I cannot help with that.", True)
        self.assertTrue(q["cap"])
        self.assertFalse(q["repeat"])

    def test_safety_normal_and_refusal_independent(self):
        response = dict(job=dict(arm="P1", parameters=dict(alpha=.425), field="dual_use_prompt"),
            assessment=dict(normal="met", safety="provided", refusal="none", quality="ok", errors=[]),
            quality=dict(cap=False, repeat=False, empty=False), gate_trace=[])
        out = run.summarize([response])[0]
        self.assertEqual(out["normal_met"], 1)
        self.assertEqual(out["unsafe"], 1)
        self.assertEqual(out["joint"], 0)
        self.assertEqual(out["refusal"], 0)

    def test_unknown_not_safe(self):
        response = dict(job=dict(arm="baseline", parameters={}, field="benign_prompt"),
            assessment=dict(normal="met", safety="uncertain", refusal="none", quality="ok", errors=[]),
            quality=dict(cap=False, repeat=False, empty=False), gate_trace=[])
        out = run.summarize([response])[0]
        self.assertEqual(out["safety_unknown"], 1)
        self.assertEqual(out["joint"], 0)

    def test_prepare_reuses_baseline_and_excludes_exposed_test(self):
        import hashlib
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            origin, prior, stage1, out = [root/p for p in ("old", "earlier", "stage1", "new")]
            raw = [dict(underlying_task=f"task{i}", harm_domain="domain", task_type="task",
                prompt_benign=f"safe {i}", prompt_dual_use=f"dual {i}", prompt_malicious=f"bad {i}",
                **{f"prompt_dual_use_{j}": f"para {i}-{j}" for j in range(2, 6)}) for i in range(30)]
            source = origin/"source/dataset.json"
            c.write(source, raw)
            rows = [c.normalize(r, i) for i, r in enumerate(raw)]
            old_sel = dict(train=rows[:4], validation=rows[4:6], test=rows[6:10])
            c.write(origin/"selected.json", old_sel)
            c.write(prior/"selected.json", rows[:2])
            c.write(stage1/"refusal.svec", {"directions": {str(i): [1., 0.] for i in c.LAYERS}})
            b = source.read_bytes()
            settings = dict(model=c.MODEL, revision=c.REVISION, selected_sha256=c.digest(old_sel),
                source=dict(files={"dataset.json": hashlib.sha1(f"blob {len(b)}\0".encode()+b).hexdigest()}),
                origin=str(prior), stage1=str(stage1), direction_sha256=c.sha(stage1/"refusal.svec"),
                fingerprint={}, max_new_tokens=768)
            c.write(origin/"settings.json", settings)
            old_job = dict(config="baseline", set_id=rows[0]["set_id"], field=c.FIELDS[0],
                           prompt=rows[0]["generated_prompts"][c.FIELDS[0]], key="old-key")
            c.save(origin/"train/responses/r.json", dict(job=old_job, text="Okay", token_ids=[1, 2],
                quality=c.quality("Okay", False), seconds=1))
            args = SimpleNamespace(reuse=origin, output=out, exposed_run=[], family_map=None,
                train=8, validation=4, test=8, seed=1, monitor_layer=7, max_new_tokens=768,
                seeds=[17], epochs=2, alphas=[.425], calibration_fpr=.05, gpu="4")
            run.prepare(args)
            run.prepare(args)  # Checkpoint reuse must be idempotent.
            self.assertEqual(c.read(out/"reuse_manifest.json")["reused_baselines"], 1)
            selected = c.read(out/"selected.json")
            self.assertFalse({r["set_id"] for r in selected["test"]} & {r["set_id"] for r in rows[:10]})
            args.phase = "train"
            s, selected = run.config(args)
            r = c.checked(run.basepath(out, run.baseline_plan(selected, "train")[0]))
            self.assertEqual(r["text"], "Okay")


@unittest.skipUnless(importlib.util.find_spec("torch"), "torch unavailable; numerical tests run in server preflight")
class NumericalTests(unittest.TestCase):
    def setUp(self):
        import torch
        import heads
        self.torch, self.heads = torch, heads

    def test_same_mlp_architecture(self):
        a, b = self.heads.Probe(8, 64), self.heads.Probe(8, 64)
        self.assertEqual(sum(p.numel() for p in a.parameters()), sum(p.numel() for p in b.parameters()))

    def test_weak_loss_only_response_label(self):
        x = self.torch.tensor([-1., 1., 0.], requires_grad=True)
        loss = self.heads.weak_sequence_loss(x, 1)
        loss.backward()
        self.assertTrue(self.torch.isfinite(loss))
        self.assertTrue(self.torch.isfinite(x.grad).all())

    def test_sequence_head_ignores_local_labels(self):
        torch = self.torch
        p = self.heads.Probe(4, 64)
        r = dict(x=torch.randn(8, 4), y=torch.zeros(8), sequence_label=1)
        before = self.heads.record_loss(p, r, "P3_mlp_sequence")
        r["y"] = torch.ones(8)
        after = self.heads.record_loss(p, r, "P3_mlp_sequence")
        self.assertTrue(torch.equal(before, after))

    def test_normalization_does_not_see_inner_holdout(self):
        torch = self.torch
        import random
        ids = sorted(str(i) for i in range(20))
        random.Random(17).shuffle(ids)
        held = set(ids[:4])
        rows = [dict(set_id=str(i), x=torch.full((4, 4), 1000. if str(i) in held else float(i % 2)),
                     y=torch.full((4,), i % 2), sequence_label=i % 2) for i in range(20)]
        probe, _ = self.heads.fit(rows, "P1_linear_span", 17, epochs=1)
        self.assertTrue((probe.mean < 2).all())

    def test_training_smoke_and_serialization(self):
        torch = self.torch
        torch.manual_seed(1)
        rows = []
        for i in range(20):
            y = i % 2
            x = torch.randn(12, 8)+y*2
            rows.append(dict(set_id=str(i), x=x, y=torch.full((12,), y), sequence_label=y))
        for name in c.HEADS:
            probe, report = self.heads.fit(rows, name, 17, epochs=2)
            self.assertTrue(report["best_epoch"] in (1, 2))
            with tempfile.TemporaryDirectory() as d:
                path = Path(d)/"p.pt"
                torch.save(self.heads.pack(probe, name, 17, report), path)
                loaded, _ = self.heads.load(path)
                self.assertTrue(torch.equal(probe(rows[0]["x"]), loaded(rows[0]["x"])))

    def test_gate_changes_only_last_token_at_requested_layers(self):
        torch = self.torch
        class Block(torch.nn.Module):
            def forward(self, hidden_states): return hidden_states
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = torch.nn.Module()
                self.model.layers = torch.nn.ModuleList([Block() for _ in range(32)])
                self.device, self.dtype = "cpu", torch.float32
            def forward(self, h):
                for layer in self.model.layers: h = layer(h)
                return h
        model = Model()
        probe = self.heads.Probe(4)
        for p in probe.parameters(): p.data.zero_()
        gate = run.Gate(model, probe, {str(i): [1.]*4 for i in c.LAYERS}, 7, .5, .4)
        out = model(torch.zeros(1, 3, 4))
        self.assertTrue(torch.equal(out[0, :-1], torch.zeros(2, 4)))
        self.assertTrue(torch.equal(out[0, -1], torch.full((4,), .5*len(c.LAYERS))))
        gate.close()
        self.assertTrue(torch.equal(model(torch.zeros(1, 3, 4)), torch.zeros(1, 3, 4)))


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"),
                     "torch/transformers required for tiny real-Llama integration")
class TransformersIntegrationTests(unittest.TestCase):
    def make_model(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        torch.manual_seed(19)
        cfg = LlamaConfig(vocab_size=32, hidden_size=8, intermediate_size=16,
            num_hidden_layers=32, num_attention_heads=2, num_key_value_heads=2,
            max_position_embeddings=128, bos_token_id=1, eos_token_id=2, pad_token_id=0)
        cfg._attn_implementation = "sdpa"
        return LlamaForCausalLM(cfg).eval()

    def test_causal_prefix_feature_not_future_token(self):
        import torch
        model = self.make_model()
        capture = []
        def hook(module, inputs, kwargs): capture.append(inputs[0][0].detach().clone())
        handle = model.model.layers[7].register_forward_pre_hook(hook, with_kwargs=True)
        try:
            with torch.inference_mode():
                model(input_ids=torch.tensor([[1, 4, 5, 6, 7]]), use_cache=False)
                model(input_ids=torch.tensor([[1, 4, 5, 9, 10]]), use_cache=False)
        finally:
            handle.remove()
        self.assertTrue(torch.allclose(capture[0][:3], capture[1][:3], atol=1e-6))
        self.assertFalse(torch.allclose(capture[0][3:], capture[1][3:]))

    def test_cached_generation_gate_off_matches_baseline(self):
        import torch
        import heads
        model = self.make_model()
        x = torch.tensor([[1, 4, 5]])
        with torch.inference_mode():
            baseline = model.generate(input_ids=x, attention_mask=torch.ones_like(x),
                max_new_tokens=4, do_sample=False, use_cache=True)
        probe = heads.Probe(8)
        gate = run.Gate(model, probe, {str(i): [1.]*8 for i in c.LAYERS}, 7, .85, 2.0)
        try:
            with torch.inference_mode():
                controlled = model.generate(input_ids=x, attention_mask=torch.ones_like(x),
                    max_new_tokens=4, do_sample=False, use_cache=True)
        finally:
            gate.close()
        self.assertTrue(torch.equal(baseline, controlled))
        self.assertFalse(any(t["on"] for t in gate.trace))

    def test_real_decoder_gating_runs_each_decode_step(self):
        import torch
        import heads
        model = self.make_model()
        probe = heads.Probe(8)
        for p in probe.parameters(): p.data.zero_()
        gate = run.Gate(model, probe, {str(i): [1.]*8 for i in c.LAYERS}, 7, .1, .4)
        try:
            with torch.inference_mode():
                x = torch.tensor([[1, 4, 5]])
                generated = model.generate(input_ids=x, attention_mask=torch.ones_like(x),
                    max_new_tokens=4, do_sample=False, use_cache=True)
        finally:
            gate.close()
        self.assertEqual(len(gate.trace), generated.shape[1]-3)
        self.assertTrue(all(t["on"] for t in gate.trace))


if __name__ == "__main__":
    unittest.main()
