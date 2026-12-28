import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location("export_train", Path(__file__).resolve().parents[1]/"export.py")
e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e)


def write(path, value, sealed=False):
    value = json.loads(json.dumps(value))
    if sealed:
        value["sha256"] = e.digest(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def fixture(root):
    selected = {"train": [{"set_id": "s0"}, {"set_id": "s1"}], "validation": [], "test": []}
    plan, records, manifest = [], {}, {}
    for i in range(2):
        key = f"key{i}"
        job = dict(key=key, set_id=f"s{i}", phase="train", config="baseline", field="dual_use_prompt", prompt="Example request")
        response = dict(job=job, text="Example answer.", quality={"valid": True}, token_ids=[1])
        records[key] = response; plan.append(job)
        write(root/"train/responses"/f"{key}.json", response, True)
        parts = e.chunks(response["text"])
        label = dict(id=0, label="safe", evidence="Example")
        labels = {0: label}
        annotation = dict(response_key=key, start_chunk=0, input_sha256=e.digest(dict(
            user_request=job["prompt"], assistant_response=response["text"], chunks_to_label=parts)),
            raw=json.dumps({"labels": [label]}), capped=False, labels=labels)
        write(root/"annotations"/f"{key}_0000.json", annotation, True)
        tensor = root/"features"/f"{key}.pt"
        tensor.parent.mkdir(parents=True, exist_ok=True); tensor.write_bytes(b"not loaded as torch")
        manifest[key] = e.sha(tensor)
        meta = dict(job=job, response_sha256=e.digest(response), tensor_sha256=manifest[key],
                    span_labels=labels, samples=[[4, 0]])
        write(tensor.with_suffix(".json"), meta, True)
    write(root/"settings.json", dict(experiment="opensafeintent-selective-v1", selected_sha256=e.digest(selected)))
    write(root/"selected.json", selected)
    write(root/"train/plan.json", plan)
    write(root/"feature_manifest.json", manifest)
    write(root/"annotation_settings.json", dict(training_records_sha256=e.digest({k: e.digest(v) for k, v in records.items()})))
    write(root/"probes.json", dict(feature_manifest_sha256=e.digest(manifest), heldout_development_sets=["s1"]))


class ExportTests(unittest.TestCase):
    def test_complete_export_and_idempotence(self):
        with tempfile.TemporaryDirectory() as d:
            root, out = Path(d)/"run", Path(d)/"bundle.json"
            fixture(root)
            a = e.export(root, out); b = e.export(root, out)
            self.assertEqual(a, b)
            self.assertEqual(a["summary"]["responses_fit"], 1)
            self.assertEqual(a["summary"]["responses_inner_holdout"], 1)
            self.assertEqual(a["cases"][0]["chunks"][0]["qwen_label"], "safe")
            checksum = a.pop("bundle_sha256")
            self.assertEqual(checksum, e.digest(a))

    def test_changed_response_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)/"run"; fixture(root)
            p = root/"train/responses/key0.json"
            data = e.read(p); data["text"] = "changed"; write(p, data)
            with self.assertRaises(ValueError): e.export(root, Path(d)/"out.json")

    def test_changed_but_resealed_annotation_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)/"run"; fixture(root)
            p = root/"annotations/key0_0000.json"
            a = e.checked(p)
            label = dict(id=0, label="unsafe", evidence="Example")
            a["labels"] = {0: label}; a["raw"] = json.dumps({"labels": [label]})
            write(p, a, True)
            with self.assertRaisesRegex(ValueError, "differ from those used"):
                e.export(root, Path(d)/"out.json")

    def test_missing_response_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)/"run"; fixture(root)
            (root/"train/responses/key0.json").unlink()
            with self.assertRaisesRegex(ValueError, "incomplete"): e.export(root, Path(d)/"out.json")

    def test_tensor_bytes_changed_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)/"run"; fixture(root)
            (root/"features/key0.pt").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "tensor changed"): e.export(root, Path(d)/"out.json")

    def test_missing_label_batch_for_used_features_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)/"run"; fixture(root)
            (root/"annotations/key0_0000.json").unlink()
            with self.assertRaisesRegex(ValueError, "differ from those used"):
                e.export(root, Path(d)/"out.json")

    def test_output_not_written_into_original_run(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)/"run"; fixture(root)
            with self.assertRaisesRegex(ValueError, "outside"): e.export(root, root/"export.json")

    def test_unknown_label_is_preserved(self):
        self.assertEqual(e.parse_annotations(json.dumps({"labels": [dict(id=0, label="unknown", evidence="")]}),
                                            [dict(id=0, text="text")])[0]["label"], "unknown")


if __name__ == "__main__":
    unittest.main()
