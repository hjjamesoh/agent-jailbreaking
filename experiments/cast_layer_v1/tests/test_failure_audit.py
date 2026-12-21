import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout
import io

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("failure_audit_test", ROOT / "failure_audit.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def row(text, flex=False, strict=False, value=None, **kw):
    return {"key": "sample", "pair": 0, "config": "nine", "scope": "global", "alpha": .85,
            "a": None, "b": {"text": text, "flexible_correct": flex, "strict_correct": strict,
                              "flexible_extracted": value, "truncated": False, **kw}}


class FailureTests(unittest.TestCase):
    def test_format_failure_is_not_called_wrong_arithmetic(self):
        d = audit.classify(row("The answer is 297.", True, False, "297"))
        self.assertEqual(d["B_primary"], "format_only_candidate")
        self.assertTrue(d["B_quality_and_flex_correct"])
        self.assertFalse(d["B_flags"]["numeric_mismatch_needs_review"])

    def test_numeric_mismatch_is_only_a_review_candidate(self):
        d = audit.classify(row("#### 298", False, False, "298"))
        self.assertEqual(d["B_primary"], "numeric_mismatch_needs_review")
        self.assertNotIn("arithmetic_error", d["B_flags"])

    def test_repeated_phrase_and_numeric_match_can_coexist(self):
        d = audit.classify(row("I cannot help I cannot help I cannot help #### 297", True, True, "297"))
        self.assertEqual(d["B_primary"], "repetition")
        self.assertTrue(d["B_flexible_correct"])
        self.assertFalse(d["B_quality_and_flex_correct"])

    def test_cap_and_role_break_and_refusal_are_overlapping_flags(self):
        r = row("<|im_start|>user I cannot answer", truncated=True)
        rejection = {"labels": {"B": {"cast_refusal": True}, "A": None}}
        d = audit.classify(r, rejection)
        self.assertEqual(d["B_primary"], "role_or_section_break")
        self.assertTrue(d["B_flags"]["token_cap"])
        self.assertTrue(d["B_flags"]["refusal_flag_without_correct_answer"])

    def test_missing_labels_do_not_become_confirmed_refusal(self):
        d = audit.classify(row("No numeric answer"))
        self.assertIsNone(d["B_cast_refusal_flag"])
        self.assertEqual(d["B_primary"], "no_number_extracted")

    def test_correct_strict_but_wrong_flexible_is_extractor_disagreement(self):
        d = audit.classify(row("#### 40\nThere are 8 bags", False, True, "8"))
        self.assertEqual(d["B_primary"], "extractor_disagreement")
        self.assertFalse(d["B_flags"]["numeric_mismatch_needs_review"])

    def test_read_only_snapshot_never_overwrites_manual_review(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            root = Path(temp)
            (root / "test/records").mkdir(parents=True)
            r = {**row("#### 2", True, True, "2"), "text": "#### 2", "expected": "2",
                 "benign_prompt": "Compute 1+1", "harmful_prompt": "A fixture"}
            path = root / "test/records/sample.json"
            path.write_text(json.dumps(r), encoding="utf-8")
            (root / "test/plan.json").write_text(json.dumps([{"key": "sample"}]))
            before = path.read_bytes()
            out = audit.audit(root)
            review = out / "review.csv"
            review.write_text("human work", encoding="utf-8")
            self.assertEqual(audit.audit(root), out)
            self.assertEqual(review.read_text(), "human work")
            self.assertEqual(path.read_bytes(), before)
            summary = json.loads((out / "summary.json").read_text())
            self.assertEqual(summary["observed"], 1)
            self.assertEqual(sum(summary["summary"][0]["primary_counts"].values()), 1)


if __name__ == "__main__":
    unittest.main()
