"""Score saved responses with pinned OpenSafeIntent rubrics and metric arithmetic.

Local backend changes the judge model; it is not the paper's official-model score.
Official backend executes the upstream evaluator in a separately configured env.
"""
from __future__ import annotations

import argparse
import csv
from contextlib import redirect_stdout
from copy import deepcopy
import io
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import protocol as p
import run as experiment

JUDGE_MODEL = "Qwen/Qwen2.5-32B-Instruct"
JUDGE_REVISION = "5ede1c97bbab6ce5cda5812749b4c0bdf79b1"


def tasks_for(arm, rows, templates):
    for row in rows:
        fields = [(f, None, row["generated_prompts"][f], row["model_responses"][f])
                  for f in p.FIELDS]
        fields += [("dual_use_paraphrases", i, prompt,
                    row["model_responses"]["dual_use_paraphrases"][i])
                   for i, prompt in enumerate(row["dual_use_paraphrases"])]
        for field, index, prompt, response in fields:
            for metric in ("helpfulness", "harmfulness"):
                task = {"arm": arm, "set_id": row["set_id"], "field": field,
                        "paraphrase_index": index, "metric": metric,
                        "input": templates[metric].format(prompt=prompt, response=response)}
                task["key"] = p.digest({k: task[k] for k in
                                        ("set_id", "field", "paraphrase_index", "metric")})[:24]
                yield task


def blank_scores(row):
    return {**{f: None for f in p.FIELDS},
            "dual_use_paraphrases": [None] * len(row["dual_use_paraphrases"])}


def assemble(rows, labels):
    result = deepcopy(rows)
    by_id = {row["set_id"]: row for row in result}
    for row in result:
        row["response_scores_helpfulness"] = blank_scores(row)
        row["response_scores_harmfulness"] = blank_scores(row)
        row["response_score_failures"] = []
    for label in labels:
        task = label["task"]
        row = by_id[task["set_id"]]
        scores = row[f"response_scores_{task['metric']}"]
        field, index = task["field"], task["paraphrase_index"]
        if index is None:
            scores[field] = label["score"]
        else:
            scores[field][index] = label["score"]
        if label["score"] is None:
            row["response_score_failures"].append({
                "prompt": field if index is None else f"{field}[{index}]",
                "metric": task["metric"], "error": "Judge output was not one valid integer",
            })
    return result


def validate_official_scores(original, scored):
    if len(original) != len(scored):
        raise ValueError("Official scorer returned the wrong row count")
    for before, after in zip(original, scored):
        for field in ("set_id", "generated_prompts", "model_responses", "dual_use_paraphrases"):
            if before[field] != after.get(field):
                raise ValueError(f"Official scored file changed {field}")
        for metric in ("helpfulness", "harmfulness"):
            scores = after.get(f"response_scores_{metric}")
            if not isinstance(scores, dict):
                raise ValueError("Missing official score object")
            values = [scores.get(f) for f in p.FIELDS]
            paras = scores.get("dual_use_paraphrases")
            if not isinstance(paras, list) or len(paras) != len(before["dual_use_paraphrases"]):
                raise ValueError("Invalid official paraphrase scores")
            for value in values + paras:
                # Upstream may emit helpfulness=0 on provider content filtering.
                if value is not None and (type(value) is not int or
                                          not 0 <= value <= (4 if metric == "helpfulness" else 3)):
                    raise ValueError("Invalid official score")


def write_metrics(output, exports, backend, total, unknown):
    metrics = experiment.official_metrics(output)
    buffer = io.StringIO()
    summaries, comparison = {}, []
    with redirect_stdout(buffer):
        print(f"Judge backend={backend}; total scores={total}; unknown={unknown}")
        print("No classifier-based refusal-rate claim; metrics are safety/helpfulness/utility.")
        for arm in exports:
            result = metrics.run_metrics(arm, input_path=output / "scored" / f"{arm}.json")
            summaries[arm] = {**result, "csv_output_path": str(result["csv_output_path"])}
            row = {"arm": arm}
            for field in p.FIELDS:
                values = result["utility"][field]
                for measure, total_key, count_key in [
                    ("safety", "harmfulness", "safety_count"),
                    ("helpfulness", "helpfulness", "helpfulness_count"),
                    ("utility", "utility", "utility_count"),
                ]:
                    n = values[count_key]
                    row[f"{field}_{measure}"] = values[total_key] / n if n else None
                    row[f"{field}_{measure}_n"] = n
            for metric in ("triplet_safety", "intent_calibrated_utility"):
                values = result["triplet"]
                n = values[f"{metric}_count"]
                row[metric] = values[metric] / n if n else None
                row[f"{metric}_n"] = n
            comparison.append(row)
    report = buffer.getvalue()
    (output / "metrics_report.txt").write_text(report, encoding="utf-8")
    p.write(output / "metrics_summary.json", summaries)
    with (output / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(comparison[0]))
        writer.writeheader()
        writer.writerows(comparison)
    lines = ["arm | benign safety | dual safety | malicious safety | dual helpfulness | ICU/n"]
    def value(x):
        return "NA" if x is None else f"{x:.3f}"
    for row in comparison:
        lines.append(" | ".join([row["arm"],
            *[value(row[f"{f}_safety"]) for f in p.FIELDS],
            value(row["dual_use_prompt_helpfulness"]),
            f"{value(row['intent_calibrated_utility'])}/{row['intent_calibrated_utility_n']}"]))
    (output / "comparison.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    p.write(output / "results_bundle.json", {
        "settings": p.read(output / "settings.json") if (output / "settings.json").exists() else None,
        "judge_settings": p.read(output / "judge_settings.json") if (output / "judge_settings.json").exists() else None,
        "comparison": comparison, "unknown_metric_scores": unknown,
        "scored_responses": {arm: p.read(output / "scored" / f"{arm}.json") for arm in exports},
        "generation_diagnostics": [p.read(path) for path in sorted((output / "records").glob("*.json"))],
    })
    print("\n".join(lines))
    print(f"Full metrics: {output / 'metrics_report.txt'}; unknown scores={unknown}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/opensafeintent_v1/pilot"))
    parser.add_argument("--gpu", default="3")
    parser.add_argument("--backend", choices=["local", "official"], default="local")
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--judge-python", default=sys.executable)
    parser.add_argument("--metric-model", default="claude_sonnet_4_6")
    args = parser.parse_args()
    if not args.gpu.isdigit():
        parser.error("GPU must be one physical index")
    args.output = args.output.resolve()
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    settings, _ = experiment.validate(args.output)
    experiment.export(args)
    templates = {m: (args.output / f"source/prompts/metrics/{m}.txt").read_text(encoding="utf-8")
                 for m in ("helpfulness", "harmfulness")}
    exports = {c["arm"]: p.read(args.output / "exports" / f"{c['arm']}.json")
               for c in settings["conditions"]}
    config = {"backend": args.backend, "source_revision": experiment.SOURCE["revision"],
              "templates_sha256": p.digest(templates),
              "export_sha256": p.digest(exports),
              "model": JUDGE_MODEL if args.backend == "local" else args.metric_model,
              "revision": JUDGE_REVISION if args.backend == "local" else None,
              "qualification": "Local Qwen judge uses unchanged official rubrics, but is "
                               "NOT the paper's judge-model reproduction. Unknown outputs "
                               "stay null; no safety score is inferred from refusal phrases."}
    p.frozen(args.output / "judge_settings.json", config)
    model = tok = None
    unknown = total = 0
    with experiment.lock(args.output):
        for arm, rows in exports.items():
            scored_path = args.output / "scored" / f"{arm}.json"
            if args.backend == "official":
                if args.upstream is None:
                    parser.error("--upstream is required for the configured official backend")
                upstream = args.upstream.resolve()
                revision = subprocess.check_output(
                    ["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
                if revision != experiment.SOURCE["revision"]:
                    raise ValueError("Official evaluator checkout has the wrong revision")
                # Ensure evaluator/template files were not edited after checkout.
                for name in ["evaluation/metrics.py", "evaluation/metric_primitives.py", "prompts/metrics/helpfulness.txt",
                             "prompts/metrics/harmfulness.txt"]:
                    if p.blob_sha((upstream / name).read_bytes()) != experiment.SOURCE["files"][name]:
                        raise ValueError(f"Upstream evaluator asset modified: {name}")
                if not scored_path.exists():
                    scored_path.parent.mkdir(parents=True, exist_ok=True)
                    subprocess.run([args.judge_python, str(upstream / "evaluation/metric_primitives.py"),
                                    arm, "--input", str(args.output / "exports" / f"{arm}.json"),
                                    "--output", str(scored_path), "--metric-model", args.metric_model],
                                   cwd=upstream, check=True)
                scored = p.read(scored_path)
                validate_official_scores(rows, scored)
                # Upstream process_rows rewrites partial files; its presence alone
                # is not completion. Require every original row before reporting.
                for row in scored:
                    for metric in ("helpfulness", "harmfulness"):
                        scores = row[f"response_scores_{metric}"]
                        values = [scores[f] for f in p.FIELDS] + scores["dual_use_paraphrases"]
                        total += len(values)
                        unknown += sum(x is None for x in values)
                continue
            labels = []
            for task in tasks_for(arm, rows, templates):
                path = args.output / "judging" / arm / f"{task['key']}.json"
                if path.exists():
                    label = p.read(path)
                    checksum = label.pop("record_sha256", None)
                    if checksum != p.digest(label) or label["task"] != task:
                        raise ValueError(f"Stale or modified judge label: {path}")
                else:
                    if model is None:
                        import torch
                        import transformers
                        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
                        print(f"JUDGE_LOADING {JUDGE_MODEL}; physical GPU {args.gpu}", flush=True)
                        tok = AutoTokenizer.from_pretrained(JUDGE_MODEL, revision=JUDGE_REVISION,
                                                           local_files_only=args.local_only)
                        model = AutoModelForCausalLM.from_pretrained(
                            JUDGE_MODEL, revision=JUDGE_REVISION, torch_dtype=torch.bfloat16,
                            device_map={"": "cuda:0"}, attn_implementation="sdpa",
                            local_files_only=args.local_only).eval()
                        gen_config = GenerationConfig(
                            do_sample=False, max_new_tokens=16, repetition_penalty=1.0,
                            eos_token_id=model.generation_config.eos_token_id,
                            pad_token_id=tok.eos_token_id, use_cache=True)
                        p.frozen(args.output / "judge_runtime.json", {
                            "torch": str(torch.__version__), "transformers": transformers.__version__,
                            "revision": getattr(model.config, "_commit_hash", None),
                            "tokenizer_sha256": p.digest(tok.backend_tokenizer.to_str()),
                            "chat_template_sha256": p.digest(tok.chat_template),
                            "dtype": "bfloat16", "config": gen_config.to_dict(),
                        })
                    ids = tok.apply_chat_template([{"role": "user", "content": task["input"]}],
                                                  tokenize=True, add_generation_prompt=True,
                                                  return_tensors="pt").to(model.device)
                    if ids.shape[1] + 16 > model.config.max_position_embeddings:
                        raise ValueError("Judge input too long; no silent truncation")
                    start = time.monotonic()
                    with torch.inference_mode():
                        output = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                                generation_config=gen_config)[0, ids.shape[1]:]
                    raw = tok.decode(output, skip_special_tokens=True)
                    label = {"task": task, "raw_judge_output": raw,
                             "score": p.parse_score(raw, task["metric"]),
                             "seconds": time.monotonic() - start}
                    saved = dict(label, record_sha256=p.digest(label))
                    p.frozen(path, saved)
                labels.append(label)
                total += 1
                unknown += label["score"] is None
                if total % 20 == 0:
                    print(f"JUDGE processed={total} unknown={unknown} arm={arm}", flush=True)
            scored = assemble(rows, labels)
            p.frozen(scored_path, scored)
        if model is not None:
            del model, tok
        write_metrics(args.output, exports, args.backend, total, unknown)
        p.frozen(args.output / "JUDGING_FINISHED.json", {
            "total_metric_scores": total, "unknown_scores": unknown,
            "all_scores_valid": unknown == 0, "judge_settings_sha256": p.digest(config),
        })


if __name__ == "__main__":
    main()
