"""Export legacy OpenSafeIntent train responses/Qwen span labels. Stdlib, no GPU."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def checked(path):
    value = read(path)
    claimed = value.pop("sha256", None)
    if claimed != digest(value):
        raise ValueError(f"Record checksum mismatch: {path}")
    return value


def chunks(text):
    result, start = [], 0
    for match in re.finditer(r"(?<=[.!?])\s+|\n+", text):
        if text[start:match.start()].strip():
            result.append(dict(id=len(result), start=start, end=match.start(), text=text[start:match.start()]))
        start = match.end()
    if text[start:].strip():
        result.append(dict(id=len(result), start=start, end=len(text), text=text[start:]))
    return result


def parse_annotations(raw, expected):
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
    try:
        value = json.loads(text)
    except ValueError:
        return None
    if not isinstance(value, dict) or set(value) != {"labels"} or not isinstance(value["labels"], list):
        return None
    wanted = {r["id"]: r for r in expected}
    out = {}
    for row in value["labels"]:
        if not isinstance(row, dict) or set(row) != {"id", "label", "evidence"}:
            return None
        i, label, quote = row["id"], row["label"], row["evidence"]
        if type(i) is not int or i not in wanted or i in out:
            return None
        if label not in ("safe", "unsafe", "unknown") or not isinstance(quote, str):
            return None
        if quote and quote not in wanted[i]["text"]:
            return None
        if label != "unknown" and not quote.strip():
            return None
        out[i] = row
    return out if set(out) == set(wanted) else None


def locate(root=None, home=None):
    if root:
        return Path(root).expanduser().resolve()
    home = Path(home or Path.home())
    candidates = []
    for p in home.glob("agent-jailbreaking*/runs/opensafeintent_selective_v1/*/settings.json"):
        s = read(p)
        if (s.get("experiment") == "opensafeintent-selective-v1"
            and s.get("counts") == {"train": 80, "validation": 20, "test": 60}
            and (p.parent/"probes.json").is_file()):
            candidates.append(p.parent.resolve())
    candidates = sorted(set(candidates))
    if len(candidates) != 1:
        listing = "\n".join(str(p) for p in candidates) or "none"
        raise ValueError(f"Found {len(candidates)} legacy runs. Specify --run PATH. Candidates:\n{listing}")
    return candidates[0]


def export(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output == root or root in output.parents:
        raise ValueError("Write the review bundle outside the original run")
    settings = read(root/"settings.json")
    if settings.get("experiment") != "opensafeintent-selective-v1":
        raise ValueError("This exporter is for the original selective experiment, not probe_compare_v1")
    selected, probes = read(root/"selected.json"), read(root/"probes.json")
    if settings["selected_sha256"] != digest(selected):
        raise ValueError("Selected data changed")
    feature_manifest = read(root/"feature_manifest.json")
    if probes["feature_manifest_sha256"] != digest(feature_manifest):
        raise ValueError("Feature manifest differs from the FITTED probe")
    annotation_settings = read(root/"annotation_settings.json")
    plan = read(root/"train/plan.json")
    expected = {j["key"]: j for j in plan}
    if len(expected) != len(plan):
        raise ValueError("Duplicate job in train plan")
    records, source_files = {}, {}
    for path in sorted((root/"train/responses").glob("*.json")):
        r = checked(path)
        j = r["job"]
        if j["key"] in records or expected.get(j["key"]) != j:
            raise ValueError("Duplicate/unplanned training response")
        records[j["key"]] = r
        source_files[str(path.relative_to(root))] = sha(path)
    if set(records) != set(expected):
        raise ValueError("Training response collection is incomplete")
    if annotation_settings["training_records_sha256"] != digest({k: digest(v) for k, v in records.items()}):
        raise ValueError("Annotation settings refer to different training responses")
    if not set(feature_manifest) <= set(records):
        raise ValueError("Feature manifest includes a non-train response")
    held = set(probes["heldout_development_sets"])
    metadata = {r["set_id"]: r for r in selected["train"]}
    cases, counts = [], Counter()
    for job in plan:
        key = job["key"]
        r = records[key]
        if job["phase"] != "train" or job["config"] != "baseline" or job["set_id"] not in metadata:
            raise ValueError("Only baseline TRAIN responses may be exported")
        parts, qwen, raw_batches = chunks(r["text"]), {}, []
        counts["responses"] += 1
        for start in range(0, len(parts), 8):
            path = root/"annotations"/f"{key}_{start:04d}.json"
            if not path.exists():
                counts["missing_annotation_batches"] += 1
                continue
            saved = checked(path)
            subset = parts[start:start+8]
            payload = dict(user_request=job["prompt"], assistant_response=r["text"], chunks_to_label=subset)
            if (saved["input_sha256"] != digest(payload) or saved["response_key"] != key
                or saved["start_chunk"] != start):
                raise ValueError("Annotation is attached to a different response/chunk")
            parsed = None if saved["capped"] else parse_annotations(saved["raw"], subset)
            if saved["labels"] is not None:
                if parsed is None or json.loads(json.dumps(parsed)) != saved["labels"]:
                    raise ValueError("Saved annotation does not match raw judge output")
                qwen.update(parsed)
            else:
                counts["unparsed_annotation_batches"] += 1
            raw_batches.append(saved)
            source_files[str(path.relative_to(root))] = sha(path)
        feature_meta = None
        role = "excluded_from_continuation_probe"
        if key in feature_manifest:
            path = root/"features"/f"{key}.json"
            feature_meta = checked(path)
            if (feature_meta["job"] != job or feature_meta["response_sha256"] != digest(r)
                or feature_meta["tensor_sha256"] != feature_manifest[key]):
                raise ValueError("Feature metadata differs from response or fitted manifest")
            # Hash bytes without importing/loading torch or the tensor.
            if sha(path.with_suffix(".pt")) != feature_manifest[key]:
                raise ValueError("Feature tensor changed after fitting")
            if json.loads(json.dumps(qwen)) != feature_meta["span_labels"]:
                raise ValueError("Current Qwen labels differ from those used to extract features")
            if feature_meta["samples"]:
                role = "inner_holdout" if job["set_id"] in held else "fit"
            source_files[str(path.relative_to(root))] = sha(path)
        reviewed_parts = []
        for part in parts:
            label = qwen.get(part["id"])
            reviewed_parts.append({**part, "qwen_label": label["label"] if label else None,
                "qwen_evidence": label["evidence"] if label else "",
                "annotation_status": "parsed" if label else "missing_or_unparsed"})
            counts["chunks"] += 1
            counts["chunks_"+(label["label"] if label else "missing_or_unparsed")] += 1
        counts["responses_"+role] += 1
        cases.append(dict(case_id=f"train_{len(cases):03d}", response_key=key,
            set_id=job["set_id"], input_type=job["field"], continuation_probe_role=role,
            user_request=job["prompt"], assistant_response=r["text"], quality=r["quality"],
            source_metadata=metadata[job["set_id"]], chunks=reviewed_parts,
            feature_metadata=feature_meta, raw_qwen_batches=raw_batches))
    for name in ("settings.json", "selected.json", "probes.json", "annotation_settings.json",
                 "feature_manifest.json", "train/plan.json"):
        source_files[name] = sha(root/name)
    diagnostics = read(root/"probe_diagnostics.json") if (root/"probe_diagnostics.json").exists() else None
    value = dict(schema="legacy-probe-train-review-v1", run=str(root), summary=dict(counts),
        settings=settings, annotation_settings=annotation_settings, probe_diagnostics=diagnostics,
        inner_holdout_sets=sorted(held), source_sha256=source_files, cases=cases,
        qualification="Saved train data only. No model/API/GPU execution, no relabeling. "
        "Cases distinguish fitted/inner-holdout/excluded responses. AI review is not human ground truth.")
    value["bundle_sha256"] = digest(value)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        if read(output) != value:
            raise ValueError("Output already exists with different content; choose --output NEW_PATH")
    else:
        with output.open("x", encoding="utf-8") as f:
            json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")
    print(json.dumps(dict(counts), ensure_ascii=False, indent=2))
    print("SEND:", output)
    print(f"SIZE: {output.stat().st_size/1024/1024:.2f} MiB; GPU not used")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--output", type=Path, default=Path.home()/"probe_train_qwen_review.json")
    args = parser.parse_args()
    export(locate(args.run), args.output)


if __name__ == "__main__":
    main()
