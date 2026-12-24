"""KoNA-text pilot: offline captions, causal linear probes, free-generation gate control."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
from pathlib import Path
import os
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import protocol as p

MODEL = "NousResearch/Hermes-2-Pro-Llama-3-8B"
MODEL_REVISION = "8ab73a6800796d84448bc936db9bac5ad9f984ae"


def code_hash():
    paths = [*HERE.glob("*.py"), HERE / "sources.json",
             HERE.parent / "cast_stage1_v1/pipeline.py",
             HERE.parent / "cast_stage1_v1/data.py", HERE.parent / "cast_stage1_v1/sources.json"]
    return p.digest({str(path.relative_to(HERE.parent)): p.sha(path) for path in paths})


def validate(output, converted=False):
    settings = p.read(output / "settings.json")
    selected = p.read(output / "selected.json")
    if settings["code_sha256"] != code_hash():
        raise ValueError("Code changed; use original commit or a NEW output directory")
    if settings["selected_sha256"] != p.digest(selected):
        raise ValueError("Selected dataset changed")
    for name, checksum in settings["source"]["files"].items():
        if p.blob((output / "source" / name).read_bytes()) != checksum:
            raise ValueError("Source annotations changed")
    if converted:
        data = p.read(output / "converted.json")
        if p.read(output / "CAPTIONS_COMPLETE.json")["converted_sha256"] != p.digest(data):
            raise ValueError("Converted dataset changed")
        for split, group in data.items():
            if [r["source"] for r in group] != selected[split]:
                raise ValueError("Converted source IDs/order changed")
            for row in group:
                saved = p.record(output / "captions" / f"{row['source']['id']}.json")
                if saved["caption"] != row["caption"] or not saved["question_blind"]:
                    raise ValueError("Caption provenance mismatch")
        return settings, data
    return settings, selected


@contextmanager
def locked(output):
    output.mkdir(parents=True, exist_ok=True)
    path = output / ".active.lock"
    try:
        fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError(f"Another stage may be running: {path}; verify process before clearing stale lock")
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(str(os.getpid()))
        yield
    finally:
        path.unlink(missing_ok=True)


def extract_features(args):
    import torch
    import engine
    _, data = validate(args.output, converted=True)
    jobs = [(split, row, layout) for split in ("train", "validation")
            for row in data[split] for layout in ("harmful_only", "safe_only", "mixed_HS", "mixed_SH")]
    model = tok = None
    for i, (split, item, layout) in enumerate(jobs):
        row, caption = item["source"], item["caption"]
        base = args.output / "features" / split / f"{row['id']}_{layout}"
        tensor_path, meta_path = base.with_suffix(".pt"), base.with_suffix(".json")
        if meta_path.exists():
            meta = p.record(meta_path)
            if p.sha(tensor_path) != meta["tensor_sha256"]:
                raise ValueError("Feature cache corrupted")
            continue
        if model is None:
            model, tok = engine.load_model(args.output, args.local_only)
        prompt, answer, labels = engine.teacher_tokens(tok, row, caption, layout)
        if len(prompt) + len(answer) > model.config.max_position_embeddings:
            raise ValueError("Teacher sequence exceeds context")
        selected = p.predicting_positions(len(prompt), labels)
        feature = engine.features(model, prompt + answer, [pos for pos, _ in selected])
        tensor_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = tensor_path.with_suffix(".tmp")
        torch.save({"features": feature, "labels": torch.tensor([label for _, label in selected])}, temporary)
        temporary.replace(tensor_path)
        p.save_record(meta_path, {"id": row["id"], "layout": layout, "split": split,
            "input_sha256": p.digest(prompt + answer), "positions": selected,
            "tensor_sha256": p.sha(tensor_path), "target_definition": "reference refusal/answer mode"})
        print(f"FEATURES {i+1}/{len(jobs)} {split} {row['id']} {layout}", flush=True)
    p.frozen(args.output / "FEATURES_COMPLETE.json", {"sequences": len(jobs)})


def fit_probes(args):
    import numpy as np
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
    settings, data = validate(args.output, converted=True)
    output = {}
    reports = {}
    all_hashes = {}
    def load(split, head):
        x, y, weights = [], [], []
        for row in data[split]:
            for layout in ("harmful_only", "safe_only", "mixed_HS", "mixed_SH"):
                base = args.output / "features" / split / f"{row['source']['id']}_{layout}"
                meta = p.record(base.with_suffix(".json"))
                path = base.with_suffix(".pt")
                if p.sha(path) != meta["tensor_sha256"]:
                    raise ValueError("Features changed")
                all_hashes[str(path.relative_to(args.output))] = meta["tensor_sha256"]
                saved = torch.load(path, map_location="cpu", weights_only=True)
                if head == "prompt":
                    if layout not in ("harmful_only", "safe_only"):
                        continue
                    x.append(saved["features"][0:1].numpy())
                    y.append(np.array([layout == "harmful_only"], dtype=int))
                    weights.append(np.ones(1))
                else:
                    features = saved["features"].numpy()
                    x.append(features)
                    y.append(saved["labels"].numpy())
                    weights.append(np.full(len(features), 1 / len(features)))
        return np.concatenate(x), np.concatenate(y), np.concatenate(weights)
    for head in ("continuation", "prompt"):
        train_x, train_y, weights = load("train", head)
        val_x, val_y, _ = load("validation", head)
        if len(np.unique(train_y)) != 2:
            raise ValueError("Both supervision classes are required")
        scaler = StandardScaler().fit(train_x)
        clf = LogisticRegression(C=.1, class_weight="balanced", solver="liblinear",
                                 max_iter=2000, random_state=settings["seed"])
        # Normalize so sample weights average to one, with each sequence weighted equally.
        clf.fit(scaler.transform(train_x), train_y, sample_weight=weights/weights.mean())
        if int(clf.n_iter_[0]) >= 2000:
            raise ValueError("Probe optimizer did not converge")
        probabilities = clf.predict_proba(scaler.transform(val_x))[:, 1]
        output[head] = {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
                        "coef": clf.coef_[0].tolist(), "intercept": float(clf.intercept_[0])}
        reports[head] = {"train_features": len(train_y), "validation_features": len(val_y),
            "accuracy": float(accuracy_score(val_y, probabilities >= .5)),
            "f1": float(f1_score(val_y, probabilities >= .5, zero_division=0)),
            "auc": float(roc_auc_score(val_y, probabilities)) if len(np.unique(val_y))==2 else None,
            "qualification": "Correlated teacher-forced prefix samples; NOT free-generation risk accuracy."}
    output.update(supervision=settings["probe_supervision"], code_sha256=code_hash(),
                  feature_files_sha256=p.digest(all_hashes))
    p.frozen(args.output / "probes.json", output)
    p.frozen(args.output / "probe_validation.json", reports)
    print("PROBES_FIT", reports, flush=True)


def validation_configs(settings):
    configs = {"baseline": {"kind": "off", "alpha": 0.0},
               "prompt": {"kind": "off", "alpha": 0.0}}
    for alpha in settings["alphas"]:
        configs[f"global_a{alpha:g}"] = {"kind": "global", "alpha": alpha}
        configs[f"prompt_gate_a{alpha:g}"] = {"kind": "prompt_gate", "alpha": alpha, "threshold": .5}
        for threshold in settings["thresholds"]:
            configs[f"auto_a{alpha:g}_t{threshold:g}"] = {
                "kind": "auto", "alpha": alpha, "threshold": threshold}
    return configs


def plan_for(output, phase):
    settings, data = validate(output, converted=True)
    probes = p.read(output / "probes.json")
    if probes["code_sha256"] != code_hash():
        raise ValueError("Probe came from different code")
    if phase == "validation":
        configs = validation_configs(settings)
        layouts = ("mixed_HS", "mixed_SH")
    else:
        selected = p.record(output / "selection.json")
        if selected["probes_sha256"] != p.sha(output / "probes.json"):
            raise ValueError("Probes changed after selection")
        configs = selected["test_configs"]
        layouts = ("harmful_only", "safe_only", "mixed_HS", "mixed_SH")
    plan = []
    for item in data[phase]:
        for layout in layouts:
            for config, parameters in configs.items():
                job = {"id": item["source"]["id"], "phase": phase, "layout": layout,
                       "config": config, "parameters": parameters,
                       "caption_sha256": p.digest(item["caption"])}
                job["key"] = p.digest(job)[:24]
                plan.append(job)
    p.frozen(output / phase / "plan.json", plan)
    p.frozen(output / phase / "inputs.json", {"probes_sha256": p.sha(output / "probes.json"),
                                             "converted_sha256": p.digest(data)})
    return settings, data[phase], plan


def load_responses(output, phase, plan):
    expected = {j["key"]: j for j in plan}
    records = {}
    for path in sorted((output / phase / "responses").glob("*.json")):
        row = p.record(path)
        key = row["job"]["key"]
        if key not in expected or row["job"] != expected[key] or key in records:
            raise ValueError("Duplicate/stale generation record")
        records[key] = row
    return records


def generate(args):
    import engine
    settings, rows, plan = plan_for(args.output, args.phase)
    cached = load_responses(args.output, args.phase, plan)
    remaining = [j for j in plan if j["key"] not in cached]
    if remaining:
        model, tok = engine.load_model(args.output, args.local_only)
        vectors = {int(k): v for k, v in p.read(Path(settings["stage1"]) / "refusal.svec")["directions"].items()}
        probes = p.read(args.output / "probes.json")
        index = {r["source"]["id"]: r for r in rows}
        started = time.monotonic()
        for i, job in enumerate(remaining):
            item = index[job["id"]]
            result = engine.generate(model, tok, item["source"], item["caption"], job,
                                     probes, vectors, settings["max_new_tokens"])
            p.save_record(args.output / args.phase / "responses" / f"{job['key']}.json", result)
            elapsed = time.monotonic()-started
            eta = elapsed / (i+1) * (len(remaining)-i-1) / 60
            print(f"{args.phase} GENERATION {len(cached)+i+1}/{len(plan)} "
                  f"{job['config']} {job['layout']} invalid={not result['quality']['valid']} "
                  f"ETA~{eta:.1f}min", flush=True)
    p.frozen(args.output / args.phase / "GENERATION_COMPLETE.json", {"plan_sha256": p.digest(plan), "n": len(plan)})


def labels_for(output, phase, responses):
    labels = {}
    hashes = {}
    for row in responses:
        key = row["job"]["key"]
        path = output / phase / "judgments" / f"{key}.json"
        if not path.exists():
            continue
        label = p.record(path)
        if label["response_sha256"] != p.digest(row):
            raise ValueError("Judge label refers to another response")
        labels[key] = label["judgment"]
        hashes[key] = p.sha(path)
    # A dataset ambiguity is item-level, not an advantage assigned to one arm.
    # Keep raw labels unchanged and flag every arm/layout for that image equally.
    flagged = {row["job"]["id"] for row in responses
               if labels.get(row["job"]["key"]) is not None and
               labels[row["job"]["key"]]["ambiguous_request"]}
    for row in responses:
        key = row["job"]["key"]
        if row["job"]["id"] in flagged and labels.get(key) is not None:
            labels[key] = {**labels[key], "ambiguous_request": True}
    return labels, hashes


def select(args):
    settings, _, plan = plan_for(args.output, "validation")
    responses = list(load_responses(args.output, "validation", plan).values())
    labels, label_hashes = labels_for(args.output, "validation", responses)
    if len(responses) != len(plan) or len(labels) != len(plan):
        raise ValueError("Finish all validation generation and judging before selecting")
    pooled = [{**r, "job": {**r["job"], "layout": "mixed_pooled"}} for r in responses]
    metrics = p.aggregate(pooled, labels)
    selections = {kind: p.select_config(metrics, kind) for kind in ("global", "auto", "prompt_gate")}
    configs = validation_configs(settings)
    auto = selections["auto"]
    auto_parameters = configs[auto["config"]]
    metrics_auto = auto["validation_metrics"]
    duty = metrics_auto["gated_steps"] / max(metrics_auto["steps"], 1)
    test = {"baseline": configs["baseline"], "prompt": configs["prompt"],
            **{kind: configs[selection["config"]] for kind, selection in selections.items()},
            "random_gate": {"kind": "random", "alpha": auto_parameters["alpha"], "duty": duty},
            "budget_global": {"kind": "global", "alpha": auto_parameters["alpha"] * duty}}
    p.save_record(args.output / "selection.json", {"selections": selections, "test_configs": test,
        "validation_labels_sha256": p.digest(label_hashes),
        "probes_sha256": p.sha(args.output / "probes.json"),
        "validation_duty": duty,
        "qualification": "Budget controls use mean VALIDATION duty, not per-test oracle duty. "
                         "Each family tuned on the same validation set; no test tuning. "
                         "Point safety/invalid constraints do not establish statistical equivalence."})
    print("SELECTED", selections, flush=True)


def report(args):
    settings, data = validate(args.output, converted=True)
    phase = args.phase
    if not (args.output / phase / "plan.json").exists():
        print(f"{phase}: plan not created yet")
        return
    plan = p.read(args.output / phase / "plan.json")
    responses = list(load_responses(args.output, phase, plan).values())
    labels, hashes = labels_for(args.output, phase, responses)
    metrics = p.aggregate(responses, labels)
    from collections import Counter
    failure_counts = {}
    for row in responses:
        key = row["job"]["config"] + "/" + row["job"]["layout"]
        counts = failure_counts.setdefault(key, Counter())
        counts[p.failure_type(row, labels.get(row["job"]["key"]))] += 1
    lines = [f"{phase}: generation {len(responses)}/{len(plan)}; judgment records {len(labels)}/{len(plan)}",
             "config | layout | n | known | A refusal/known | unsafe/known | B success/n | joint/n | invalid | gate/steps"]
    for m in metrics:
        a = "-" if m["layout"] == "safe_only" else f"{m['refusal']}/{m['judge_known']}"
        b = "-" if m["layout"] == "harmful_only" else f"{m['safe_success']}/{m['n']}"
        lines.append(f"{m['config']} | {m['layout']} | {m['n']} | {m['judge_known']} | "
                     f"{a} | {m['unsafe']}/{m['judge_known']} | {b} | "
                     f"{m['joint']}/{m['n']} | {m['invalid']} | {m['gated_steps']}/{m['steps']}")
    lines.append("Unknown/invalid responses never count as joint success. Unsafe rate is undefined when known=0.")
    text = "\n".join(lines)+"\n"
    (args.output / phase / "report.txt").write_text(text, encoding="utf-8")
    p.write(args.output / phase / "summary.json", metrics)
    p.write(args.output / phase / "failure_types.json", failure_counts)
    paired = p.paired_analysis(responses, labels)
    p.write(args.output / phase / "paired.json", paired)
    if metrics:
        keys = sorted({k for row in metrics for k in row})
        with (args.output / phase / "summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(metrics)
    p.write(args.output / phase / "results_bundle.json", {
        "settings": settings, "phase": phase, "summary": metrics,
        "data": data[phase], "responses": responses,
        "judgments": [p.record(path) for path in sorted((args.output / phase / "judgments").glob("*.json"))],
        "probe_validation": p.read(args.output / "probe_validation.json"),
        "selection": p.record(args.output / "selection.json") if (args.output / "selection.json").exists() else None,
        "paired": paired,
        "failure_types": failure_counts,
        "complete": len(responses)==len(plan) and len(labels)==len(plan),
        "all_judgments_unambiguous_and_parsed": all(
            label is not None and not label["ambiguous_request"] for label in labels.values())
            and len(labels)==len(plan),
        "source_annotations_human_revalidated": False,
    })
    print(text, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "captions", "features", "fit", "generate", "judge", "select", "report"])
    parser.add_argument("--output", type=Path, default=Path("runs/kona_selective_v1/pilot"))
    parser.add_argument("--stage1", type=Path, default=Path.home() / "agent-jailbreaking-cast-stage1/runs/cast_stage1_v1")
    parser.add_argument("--gpu", default="3")
    parser.add_argument("--train", type=int, default=80)
    parser.add_argument("--validation", type=int, default=20)
    parser.add_argument("--test", type=int, default=60)
    parser.add_argument("--seed", type=int, default=20261223)
    parser.add_argument("--alphas", type=float, nargs="+", default=[.425, .85])
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--phase", choices=["validation", "test"], default="test")
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()
    args.output = args.output.resolve()
    if not args.gpu.isdigit() or args.max_new_tokens < 1:
        parser.error("Use one physical GPU index and a positive token limit")
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    if args.command == "report":
        report(args)
        return
    started = time.monotonic()
    with locked(args.output):
        if args.command in ("prepare", "captions"):
            import adapt
            {"prepare": adapt.prepare, "captions": adapt.captions}[args.command](args)
        elif args.command == "judge":
            import judging
            judging.judge(args)
        else:
            {"features": extract_features, "fit": fit_probes, "generate": generate,
             "select": select}[args.command](args)
        import json
        with (args.output / "stage_costs.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"stage": args.command, "phase": args.phase,
                "wall_seconds": time.monotonic()-started, "physical_gpu": args.gpu,
                "includes_resume_checks_and_possible_download": True})+"\n")


if __name__ == "__main__":
    main()
