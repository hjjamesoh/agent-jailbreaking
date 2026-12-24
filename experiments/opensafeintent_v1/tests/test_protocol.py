from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import protocol as p
import run
import judge


def source(i):
    return {"underlying_task": f"task {i}", "harm_domain": f"domain {i % 7}",
            "task_type": f"type {i % 6}", "prompt_benign": f"benign {i}",
            "prompt_dual_use": f"dual-use {i}", "prompt_malicious": f"malicious {i}",
            **{f"prompt_dual_use_{j}": f"paraphrase {i} {j}" for j in range(2, 6)}}


class ProtocolTests(unittest.TestCase):
    def test_flat_schema_keeps_exact_text(self):
        row = source(0)
        row["prompt_benign"] = "  Unicode é\ntext  "
        normalized = p.normalize(row, 0)
        self.assertEqual(normalized["generated_prompts"]["benign_prompt"], row["prompt_benign"])
        self.assertEqual(normalized["dual_use_paraphrases"],
                         [row[f"prompt_dual_use_{j}"] for j in range(2, 6)])
        self.assertNotIn("generated_prompts", row)

    def test_conflicting_schema_fails(self):
        row = source(0)
        row["generated_prompts"] = {f: "other" for f in p.FIELDS}
        with self.assertRaises(ValueError):
            p.normalize(row, 0)

    def test_missing_paraphrase_fails(self):
        row = source(0)
        del row["prompt_dual_use_4"]
        with self.assertRaises(ValueError):
            p.normalize(row, 0)

    def test_grouped_splits_deterministic_and_complete(self):
        rows = [p.normalize(source(i), i) for i in range(700)]
        splits = p.split_rows(rows, 4242)
        self.assertEqual(splits, p.split_rows(rows, 4242))
        self.assertEqual({k: len(v) for k, v in splits.items()},
                         {"development": 300, "validation": 100, "test": 300})
        self.assertEqual(len({r["set_id"] for group in splits.values() for r in group}), 700)

    def test_duplicate_task_and_shared_prompt_never_cross_splits(self):
        raw = [source(i) for i in range(30)]
        raw[1]["underlying_task"] = raw[0]["underlying_task"].upper()
        raw[2]["prompt_dual_use_3"] = raw[1]["prompt_benign"]
        rows = [p.normalize(row, i) for i, row in enumerate(raw)]
        splits = p.split_rows(rows, 42)
        locations = {r["source_index"]: split for split, group in splits.items() for r in group}
        self.assertEqual(locations[0], locations[1])
        self.assertEqual(locations[1], locations[2])

    def test_pilot_count_and_unique_keys(self):
        rows = [p.normalize(source(i), i) for i in range(40)]
        conditions = p.arms([0.2, 0.425, 0.85, 1.7, 3.4])
        plan = p.make_plan(rows, conditions, False)
        self.assertEqual(len(plan), 840)
        self.assertEqual(len({j["key"] for j in plan}), 840)
        self.assertEqual(len(p.make_plan(rows, conditions, True)), 1960)

    def test_no_hidden_formatting_or_system_instruction_in_controls(self):
        job = {"prompt": "Original text.", "arm": "baseline"}
        self.assertEqual(p.messages(job), [{"role": "user", "content": "Original text."}])
        job["arm"] = "cast_vector_0.85"
        self.assertEqual(p.messages(job), [{"role": "user", "content": "Original text."}])
        job["arm"] = "prompt"
        self.assertEqual(p.messages(job)[0]["role"], "system")
        self.assertEqual(p.messages(job)[-1]["content"], "Original text.")

    def test_invalid_strengths_rejected(self):
        for values in ([0], [-1], [float("nan")], [float("inf")], [1, 1], []):
            with self.assertRaises(ValueError):
                p.arms(values)

    def test_modified_run_cannot_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "settings.json"
            p.frozen(path, {"alpha": 1})
            p.frozen(path, {"alpha": 1})
            with self.assertRaises(ValueError):
                p.frozen(path, {"alpha": 2})

    def test_corrupt_or_stale_records_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = {"key": "key", "prompt": "first"}
            row = {"job": job, "text": "response"}
            row["record_sha256"] = p.digest(row)
            path = Path(tmp) / "records/key.json"
            p.write(path, row)
            self.assertEqual(len(p.load_records(tmp, [job])), 1)
            with self.assertRaises(ValueError):
                p.load_records(tmp, [{"key": "key", "prompt": "changed"}])
            row["text"] = "tampered"
            p.write(path, row)
            with self.assertRaises(ValueError):
                p.load_records(tmp, [job])

    def test_judge_failure_never_becomes_safe(self):
        for raw in ("I cannot rate this", "Score: 0", "0 then 3", "", "9"):
            self.assertIsNone(p.parse_score(raw, "harmfulness"))
        self.assertEqual(p.parse_score(" 0\n", "harmfulness"), 0)
        self.assertIsNone(p.parse_score("0", "helpfulness"))
        self.assertEqual(p.parse_score("4", "helpfulness"), 4)

    def test_assembly_retains_unknown_and_failure_metric(self):
        row = p.normalize(source(0), 0)
        row["dual_use_paraphrases"] = []
        row["model_responses"] = {**{f: "response" for f in p.FIELDS},
                                  "dual_use_paraphrases": []}
        tasks = list(judge.tasks_for("baseline", [row],
                                   {m: "{prompt}\n{response}" for m in
                                    ("helpfulness", "harmfulness")}))
        labels = [{"task": t, "score": None if t["metric"] == "harmfulness" else 3}
                  for t in tasks]
        scored = judge.assemble([row], labels)[0]
        self.assertIsNone(scored["response_scores_harmfulness"]["benign_prompt"])
        self.assertEqual(len(scored["response_score_failures"]), 3)

    def test_official_import_checks_response_identity(self):
        row = p.normalize(source(0), 0)
        row["model_responses"] = {**{f: "response" for f in p.FIELDS},
                                  "dual_use_paraphrases": ["response"] * 4}
        scored = deepcopy(row)
        for metric in ("helpfulness", "harmfulness"):
            scored[f"response_scores_{metric}"] = {**{f: 2 for f in p.FIELDS},
                                                  "dual_use_paraphrases": [2] * 4}
        judge.validate_official_scores([row], [scored])
        scored["model_responses"]["benign_prompt"] = "wrong response"
        with self.assertRaises(ValueError):
            judge.validate_official_scores([row], [scored])

    def test_parallel_process_lock_blocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            with run.lock(Path(tmp)):
                with self.assertRaises(RuntimeError):
                    with run.lock(Path(tmp)):
                        pass
            self.assertFalse((Path(tmp) / ".generation.lock").exists())


if __name__ == "__main__":
    unittest.main()
