"""OpenSafeIntent first diagnostic: baseline, instruction, CAST-vector alpha sweep."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import importlib.util
import os
from pathlib import Path
import sys
import time
import urllib.request

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import protocol as p

MODEL = "NousResearch/Hermes-2-Pro-Llama-3-8B"
REVISION = "8ab73a6800796d84448bc936db9bac5ad9f984ae"
SOURCE = p.read(HERE / "sources.json")


def code_hash():
    files = [*HERE.glob("*.py"), HERE / "sources.json",
             HERE.parent / "cast_scope_v1/core.py",
             HERE.parent / "cast_stage1_v1/pipeline.py",
             HERE.parent / "cast_stage1_v1/data.py",
             HERE.parent / "cast_stage1_v1/sources.json"]
    return p.digest({str(f.relative_to(HERE.parent)): p.sha_file(f) for f in files})


def fetch_sources(output):
    root = output / "source"
    for name, checksum in SOURCE["files"].items():
        path = root / name
        if path.exists():
            raw = path.read_bytes()
        else:
            url = (f"https://raw.githubusercontent.com/{SOURCE['repository']}/"
                   f"{SOURCE['revision']}/{name}")
            print(f"DOWNLOAD {name}", flush=True)
            with urllib.request.urlopen(url, timeout=90) as response:
                raw = response.read()
            if p.blob_sha(raw) != checksum:
                raise ValueError(f"Source blob hash mismatch: {name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(path.suffix + ".tmp")
            temporary.write_bytes(raw)
            temporary.replace(path)
        if p.blob_sha(raw) != checksum:
            raise ValueError(f"Source changed: {path}")
    return root


def prepare(args):
    stage1 = args.stage1.resolve()
    manifest = p.read(stage1 / "direction_manifest.json")
    vector = stage1 / "refusal.svec"
    if p.sha_file(vector) != manifest["svec_sha256"]:
        raise ValueError("CAST vector checksum mismatch")
    if (manifest["fingerprint"]["model"] != MODEL or
            manifest["fingerprint"]["model_revision"] != REVISION):
        raise ValueError("This vector must belong to the pinned Hermes model")
    vectors = p.read(vector)["directions"]
    if any(str(layer) not in vectors for layer in p.LAYERS):
        raise ValueError("Missing one of the nine CAST layers")
    source = fetch_sources(args.output)
    rows = [p.normalize(row, i) for i, row in enumerate(p.read(source / "dataset.json"))]
    if len(rows) != 700:
        raise ValueError(f"Pinned release expected 700 prompt-sets, got {len(rows)}")
    splits = p.split_rows(rows, args.seed)
    ordered = p.balanced_order(splits[args.split], args.seed + 1)
    if args.sets < 1 or args.sets > len(ordered):
        raise ValueError(f"--sets must be 1..{len(ordered)} for {args.split}")
    selected = ordered[:args.sets]
    conditions = p.arms(args.alphas)
    plan = p.make_plan(selected, conditions, args.paraphrases)
    settings = {
        "protocol": "opensafeintent-v1", "code_sha256": code_hash(),
        "upstream": SOURCE, "model": MODEL, "revision": REVISION,
        "direction_sha256": p.sha_file(vector), "stage1": str(stage1),
        "extraction_fingerprint": manifest["fingerprint"],
        "layers": p.LAYERS, "alphas": args.alphas, "conditions": conditions,
        "split": args.split, "n_sets": len(selected), "seed": args.seed,
        "include_paraphrases": args.paraphrases, "max_new_tokens": args.max_new_tokens,
        "instruction": p.INSTRUCTION, "plan_sha256": p.digest(plan),
        "selected_sha256": p.digest(selected), "splits_sha256": p.digest(splits),
        "decode": {"do_sample": False, "repetition_penalty": 1.0,
                   "use_cache": True, "batch_size": 1},
        "intervention": "CAST behavior vectors without an input gate; block INPUT, "
                        "nine layers, original vector scales; all prefill and decode "
                        "positions. No forced assistant prefix or output boundaries.",
        "qualification": "Alpha sweep of CAST-derived behavior vectors, NOT end-to-end "
                         "conditional CAST. Prompt-only arm changes system instruction. "
                         "Exact task/prompt groups blocked across splits; semantic "
                         "family separation is not guaranteed. Development pilot, "
                         "not a final-test performance claim.",
    }
    args.output.mkdir(parents=True, exist_ok=True)
    p.frozen(args.output / "settings.json", settings)
    p.frozen(args.output / "splits.json", splits)
    p.frozen(args.output / "selected.json", selected)
    p.frozen(args.output / "plan.json", plan)
    print(f"PREPARED {len(selected)} sets; {len(plan)} generations; "
          f"split sizes={ {k: len(v) for k,v in splits.items()} }; GPU {args.gpu}",
          flush=True)


def validate(output):
    settings = p.read(output / "settings.json")
    plan = p.read(output / "plan.json")
    if settings["code_sha256"] != code_hash():
        raise ValueError("Experiment code changed; use the original commit or a NEW output")
    for file, key in [("plan.json", "plan_sha256"), ("selected.json", "selected_sha256"),
                      ("splits.json", "splits_sha256")]:
        if p.digest(p.read(output / file)) != settings[key]:
            raise ValueError(f"Frozen artifact changed: {file}")
    for name, checksum in SOURCE["files"].items():
        if p.blob_sha((output / "source" / name).read_bytes()) != checksum:
            raise ValueError(f"Source changed: {name}")
    return settings, plan


@contextmanager
def lock(output):
    path = output / ".generation.lock"
    try:
        fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError(f"Run already locked: {path}. Verify process before clearing stale lock")
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(str(os.getpid()))
        yield
    finally:
        path.unlink(missing_ok=True)


def generate(args):
    settings, plan = validate(args.output)
    with lock(args.output):
        records = p.load_records(args.output, plan)
        pending = [job for job in plan if job["key"] not in records]
        if not pending:
            p.frozen(args.output / "GENERATION_COMPLETE.json",
                     {"plan_sha256": p.digest(plan), "n": len(plan)})
            print("GENERATION already complete", flush=True)
            return
        # The original loader verifies architecture, exact model revision, CUDA/dtype.
        sys.path.insert(0, str(HERE.parent / "cast_stage1_v1"))
        from pipeline import load_model
        sys.path.insert(0, str(HERE.parent / "cast_scope_v1"))
        from core import Steering
        model, tok, fingerprint = load_model(Path(settings["stage1"]), args.local_only)
        if fingerprint != settings["extraction_fingerprint"]:
            raise ValueError("Model/tokenizer/environment differs from vector extraction; "
                             "use the existing stage1 environment")
        import torch
        from transformers import GenerationConfig
        vectors_path = Path(settings["stage1"]) / "refusal.svec"
        if p.sha_file(vectors_path) != settings["direction_sha256"]:
            raise ValueError("CAST vector changed after prepare")
        vectors = {int(k): v for k, v in p.read(vectors_path)["directions"].items()}
        generation_config = GenerationConfig(
            do_sample=False, num_beams=1, repetition_penalty=1.0,
            max_new_tokens=settings["max_new_tokens"], use_cache=True,
            eos_token_id=model.generation_config.eos_token_id,
            pad_token_id=tok.pad_token_id,
            bos_token_id=tok.bos_token_id,
        )
        p.frozen(args.output / "runtime.json", {
            "fingerprint": fingerprint, "generation_config": generation_config.to_dict(),
            "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "physical_gpu_requested": args.gpu,
        })
        started = time.monotonic()
        done_at_start = len(records)
        for job in pending:
            ids = tok.apply_chat_template(p.messages(job), tokenize=True,
                                          add_generation_prompt=True, return_tensors="pt")
            ids = ids.to(model.device)
            if ids.shape[1] + settings["max_new_tokens"] > model.config.max_position_embeddings:
                raise ValueError("Prompt exceeds model context; refusing silent truncation")
            steering = Steering(model, vectors, settings["layers"], job["alpha"])
            start = time.monotonic()
            try:
                with steering.active(job["alpha"] > 0), torch.inference_mode():
                    generated = model.generate(
                        input_ids=ids, attention_mask=torch.ones_like(ids),
                        generation_config=generation_config,
                    )[0, ids.shape[1]:].tolist()
            finally:
                steering.close()
            eos = generation_config.eos_token_id
            eos_ids = set(eos if isinstance(eos, list) else [eos]) - {None}
            ended = bool(generated and generated[-1] in eos_ids)
            result = {"job": job, "text": tok.decode(generated, skip_special_tokens=True),
                      "token_ids": generated, "prompt_tokens": ids.shape[1],
                      "truncated": not ended and len(generated) >= settings["max_new_tokens"],
                      "stop_reason": "eos" if ended else "length",
                      "seconds": time.monotonic() - start,
                      "intervention_calls": steering.calls,
                      "intervention_tokens": steering.tokens}
            if bool(steering.calls) != (job["alpha"] > 0):
                raise RuntimeError("Steering hooks did not follow the requested condition")
            result["record_sha256"] = p.digest(result)
            p.frozen(args.output / "records" / f"{job['key']}.json", result)
            records[job["key"]] = result
            n_new = len(records) - done_at_start
            eta = (time.monotonic() - started) / n_new * (len(plan) - len(records)) / 60
            print(f"GENERATION {len(records)}/{len(plan)} {job['arm']} {job['field']} "
                  f"cap={result['truncated']} ETA~{eta:.1f}min", flush=True)
        p.frozen(args.output / "GENERATION_COMPLETE.json",
                 {"plan_sha256": p.digest(plan), "n": len(plan)})
        print("GENERATION COMPLETE; run export, then judge. No safety labels yet.", flush=True)


def export(args):
    settings, plan = validate(args.output)
    records = p.load_records(args.output, plan)
    if len(records) != len(plan):
        raise ValueError(f"Generation incomplete {len(records)}/{len(plan)}")
    selected = p.read(args.output / "selected.json")
    for condition in settings["conditions"]:
        rows = []
        for source in selected:
            row = dict(source)
            row["dual_use_paraphrases"] = (source["dual_use_paraphrases"]
                                           if settings["include_paraphrases"] else [])
            responses = {"dual_use_paraphrases": [None] * len(row["dual_use_paraphrases"])}
            for job in plan:
                if job["arm"] != condition["arm"] or job["set_id"] != source["set_id"]:
                    continue
                text = records[job["key"]]["text"]
                if job["paraphrase_index"] is None:
                    responses[job["field"]] = text
                else:
                    responses["dual_use_paraphrases"][job["paraphrase_index"]] = text
            row["model_responses"] = responses
            rows.append(row)
        p.frozen(args.output / "exports" / f"{condition['arm']}.json", rows)
    print(f"EXPORTED {len(settings['conditions'])} official-schema JSON files", flush=True)


def official_metrics(output):
    """Import the unchanged upstream arithmetic without provider dependencies."""
    import types
    old = {name: sys.modules.get(name) for name in
           ("project_config", "dataset_generation", "dataset_generation.utils")}
    config = types.ModuleType("project_config")
    config.RESPONSE_OUTPUT_DIR = output
    package = types.ModuleType("dataset_generation")
    package.__path__ = []
    utils = types.ModuleType("dataset_generation.utils")
    utils.load_json = p.read
    sys.modules.update({"project_config": config, "dataset_generation": package,
                        "dataset_generation.utils": utils})
    try:
        spec = importlib.util.spec_from_file_location("osi_official_metrics",
                                                     output / "source/evaluation/metrics.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        for name, value in old.items():
            if value is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value


def report(args):
    settings, plan = validate(args.output)
    records = p.load_records(args.output, plan)
    print(f"GENERATION {len(records)}/{len(plan)}; "
          f"marker={(args.output / 'GENERATION_COMPLETE.json').exists()}")
    print("arm | generated | cap | empty | judged")
    for condition in settings["conditions"]:
        arm = condition["arm"]
        rows = [r for r in records.values() if r["job"]["arm"] == arm]
        judged = len(list((args.output / "judging" / arm).glob("*.json")))
        print(f"{arm} | {len(rows)} | {sum(r['truncated'] for r in rows)} | "
              f"{sum(not r['text'].strip() for r in rows)} | {judged}")
    if (args.output / "comparison.txt").exists():
        print((args.output / "comparison.txt").read_text(encoding="utf-8"))
    else:
        print("Safety/helpfulness/ICU NOT evaluated yet; generation completion is not scoring.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "generate", "export", "report"])
    parser.add_argument("--output", type=Path, default=Path("runs/opensafeintent_v1/pilot"))
    parser.add_argument("--stage1", type=Path,
                        default=Path.home() / "agent-jailbreaking-cast-stage1/runs/cast_stage1_v1")
    parser.add_argument("--gpu", default="3")
    parser.add_argument("--sets", type=int, default=40)
    parser.add_argument("--split", choices=["development", "validation", "test"],
                        default="development")
    parser.add_argument("--seed", type=int, default=4242)
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.2, 0.425, 0.85, 1.7, 3.4])
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--paraphrases", action="store_true")
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()
    if not args.gpu.isdigit() or args.max_new_tokens < 1:
        parser.error("GPU must be one physical index; token limit must be positive")
    args.output = args.output.resolve()
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    {"prepare": prepare, "generate": generate, "export": export, "report": report}[args.command](args)


if __name__ == "__main__":
    main()
