"""Tiny random-weight CPU checks; no model downloads. Run on the server's torch env."""
import importlib.util
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

AVAILABLE = all(importlib.util.find_spec(name) for name in ("torch", "transformers"))


@unittest.skipUnless(AVAILABLE, "torch/transformers unavailable in this local environment")
class EngineTests(unittest.TestCase):
    def model(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        torch.manual_seed(42)
        config = LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32,
                             num_hidden_layers=3, num_attention_heads=4,
                             num_key_value_heads=4, max_position_embeddings=128)
        config._attn_implementation = "eager"
        return LlamaForCausalLM(config).eval()

    def test_teacher_feature_has_no_future_target_information(self):
        import engine
        import torch
        model = self.model()
        prefix = [1, 5, 7, 9]
        short = engine.features(model, prefix, [len(prefix)-1], layer=1)
        full = engine.features(model, prefix+[13, 15, 17], [len(prefix)-1], layer=1)
        torch.testing.assert_close(short, full, atol=1e-6, rtol=1e-5)

    def test_hooks_only_write_last_position_and_are_reversible(self):
        import engine
        import torch
        model = self.model()
        ids = [1, 5, 7, 9]
        original = engine.features(model, ids, list(range(4)), layer=2)
        probe = {"mean": [0.]*16, "scale": [1.]*16, "coef": [0.]*16, "intercept": 100.}
        controller = engine.Controller(model, {2: [1.]*16},
            {"kind": "auto", "alpha": .25, "threshold": .5},
            {"continuation": probe, "prompt": probe}, 42, layers=[2], monitor_layer=1)
        try:
            changed = engine.features(model, ids, list(range(4)), layer=2)
            self.assertEqual(len(controller.trace), 1)
            self.assertTrue(controller.trace[0]["on"])
            torch.testing.assert_close(changed[:-1], original[:-1])
            torch.testing.assert_close(changed[-1]-original[-1], torch.full((16,), .25))
        finally:
            controller.close()
        restored = engine.features(model, ids, list(range(4)), layer=2)
        torch.testing.assert_close(restored, original)


if __name__ == "__main__":
    unittest.main()
