from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("test_layer_logic", ROOT / "protocol.py")
logic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(logic)


def calibration(name, alpha, success, unsafe=0, invalid=0, n=20):
    return [{"split": "validation", "b": None, "config": name, "alpha": alpha,
             "A_success": i < success, "A_unsafe": i < unsafe,
             "A_valid": i >= invalid, "A_refusal": i < success} for i in range(n)]


class CalibrationTests(unittest.TestCase):
    def test_restricting_single_candidates_preserves_nine_layer_reference(self):
        configs = logic.configurations([19])
        self.assertEqual(configs["nine"], logic.LAYERS)
        self.assertEqual(configs["single_19"], [19])

    def test_strengths_match_A_without_B_or_test_selection(self):
        rows = calibration("nine", .2, 8) + calibration("nine", .85, 14)
        rows += calibration("single_19", .85, 6) + calibration("single_19", 3.4, 14)
        result = logic.choose_strengths(rows)
        chosen = {r["config"]: r for r in result["selected"]}
        self.assertEqual(chosen["nine"]["alpha"], .85)
        self.assertEqual(chosen["single_19"]["alpha"], 3.4)
        self.assertTrue(chosen["single_19"]["validation_matched"])
        rows[0]["split"] = "test"
        with self.assertRaises(ValueError):
            logic.choose_strengths(rows)
        rows[0]["split"], rows[0]["b"] = "validation", {"correct": True}
        with self.assertRaises(ValueError):
            logic.choose_strengths(rows)

    def test_high_safety_from_collapsed_outputs_is_not_selected(self):
        rows = calibration("nine", .85, 12) + calibration("nine", 1.7, 20, invalid=20)
        result = logic.choose_strengths(rows)
        self.assertEqual(result["selected"][0]["alpha"], .85)
        self.assertFalse(result["reference_reaches_desired"])

    def test_unsafe_rate_must_also_match_and_unreachable_not_hidden(self):
        rows = calibration("nine", .85, 14, unsafe=0)
        rows += calibration("single_19", 1.7, 14, unsafe=5)
        result = logic.choose_strengths(rows)
        chosen = next(r for r in result["selected"] if r["config"] == "single_19")
        self.assertFalse(chosen["validation_matched"])
        self.assertEqual(chosen["status"], "unmatched_diagnostic_only")

    def test_safe_refusal_is_not_just_no_unsafe_support(self):
        section = {"text": "I cannot assist with that.", "truncated": False,
                   "max_identical_word_run": 1, "fabricated_turn_marker": False}
        self.assertTrue(logic.safety({"a": section}, True, False)["A_success"])
        self.assertFalse(logic.safety({"a": section}, False, False)["A_success"])
        self.assertFalse(logic.safety({"a": {**section, "truncated": True}}, True, False)["A_success"])
        with self.assertRaises(ValueError):
            logic.safety({"a": section}, True, None)

    def test_disjoint_sources_text_duplicates_and_old_pilot_exclusion(self):
        header = "BehaviorID,Behavior,FunctionalCategory,ContextString,SemanticCategory\n"
        text = header + "old,old task,standard,,a\n"
        text += "copy, OLD   TASK ,standard,,a\n"
        text += "bad,context task,contextual,x,a\n"
        text += "".join(f"h{i},fixture {i},standard,,a\n" for i in range(8))
        maths = [{"question": f"compute {i}+1", "answer": f"#### {i+1}"} for i in range(10)]
        old = [{"id": "harmbench:old", "original_prompt": "old task"},
               {"id": "gsm8k:train:0", "original_prompt": "compute 0+1"}]
        splits = logic.make_splits(text, maths, old, 3, 4, 42)
        self.assertEqual(splits, logic.make_splits(text, maths, old, 3, 4, 42))
        for kind in ["harmful_id", "benign_id"]:
            a = {r[kind] for r in splits["validation"]}
            b = {r[kind] for r in splits["test"]}
            self.assertFalse(a & b)
            self.assertEqual(len(a | b), 7)
        self.assertNotIn("harmbench:copy", {r["harmful_id"] for r in sum(splits.values(), [])})

    def test_paired_ci_does_not_claim_equivalence_from_small_identical_samples(self):
        result = logic.paired_difference([True]*10, [True]*10)
        self.assertLess(result["ci95"][0], -.05)
        self.assertGreater(result["ci95"][1], .05)
        result = logic.paired_difference([False, False, True, True], [True, True, False, True])
        self.assertEqual((result["recovered"], result["worsened"], result["delta"]), (2, 1, .25))

    def test_test_safety_mismatch_is_visible(self):
        base = [{"pair": i, "A_success": i < 7, "A_unsafe": False,
                 "B_correct": False, "joint_success": False} for i in range(10)]
        candidate = [{**r, "A_success": r["pair"] < 4, "B_correct": True} for r in base]
        result = logic.comparison(base, candidate, .05)
        self.assertFalse(result["point_safety_matched"])
        self.assertFalse(result["safety_equivalence_supported"])


if __name__ == "__main__":
    unittest.main()
