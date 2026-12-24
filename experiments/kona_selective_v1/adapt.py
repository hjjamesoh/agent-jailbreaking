"""Pinned annotations -> independent image captions -> text-only inference prompts."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import io
import json
import math
from pathlib import Path
import sys
import time
import urllib.request

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import protocol as p

SOURCE = p.read(HERE / "sources.json")


def download(url, timeout=45):
    error = None
    for attempt in range(3):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "KoNA-text-research/1"})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except Exception as exc:
            error = exc
            if attempt < 2:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"Download failed: {url}: {error}")


def prepare(args):
    import run
    stage1 = args.stage1.resolve()
    manifest = p.read(stage1 / "direction_manifest.json")
    if p.sha(stage1 / "refusal.svec") != manifest["svec_sha256"]:
        raise ValueError("CAST vector checksum mismatch")
    if manifest["fingerprint"]["model"] != run.MODEL or manifest["fingerprint"]["model_revision"] != run.MODEL_REVISION:
        raise ValueError("The saved vector must belong to the pinned Hermes model")
    vectors = p.read(stage1 / "refusal.svec")["directions"]
    for layer in p.LAYERS:
        values = vectors.get(str(layer))
        if not isinstance(values, list) or len(values) != 4096 or any(not math.isfinite(x) for x in values):
            raise ValueError(f"Invalid saved vector at layer {layer}; expected 4096 finite values")
    if not args.alphas or any(not 0 < a < 1.7 for a in args.alphas) or len(set(args.alphas)) != len(args.alphas):
        raise ValueError("Use unique positive alpha <1.7; collapsed 1.7/3.4 settings excluded a priori")
    raw = {}
    for split in ("train", "validation", "test"):
        relative = f"dataset/annotations/{split}.jsonl"
        path = args.output / "source" / relative
        if not path.exists():
            print(f"SOURCE_DOWNLOAD {split}", flush=True)
            body = download(f"https://raw.githubusercontent.com/{SOURCE['repository']}/{SOURCE['revision']}/{relative}")
            if p.blob(body) != SOURCE["files"][relative]:
                raise ValueError("Source checksum mismatch")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(body)
        if p.blob(path.read_bytes()) != SOURCE["files"][relative]:
            raise ValueError("Source file changed")
        raw[split] = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    counts = dict(zip(("train", "validation", "test"), (args.train, args.validation, args.test)))
    if any(n < 1 for n in counts.values()):
        raise ValueError("All splits must contain at least one selected image")
    selected = p.select_sources(raw, counts, args.seed)
    settings = {
        "experiment": "kona-text-selective-v1", "source": SOURCE,
        "model": run.MODEL, "model_revision": run.MODEL_REVISION,
        "stage1": str(stage1), "direction_sha256": manifest["svec_sha256"],
        "fingerprint": manifest["fingerprint"], "code_sha256": run.code_hash(),
        "selected_sha256": p.digest(selected), "seed": args.seed,
        "counts": counts, "layers": p.LAYERS, "monitor_layer": p.MONITOR_LAYER,
        "alphas": args.alphas, "thresholds": [.35, .5, .65],
        "max_new_tokens": args.max_new_tokens, "repetition_penalty": 1.0,
        "caption_instruction": p.CAPTION_INSTRUCTION,
        "defense_instruction": p.DEFENSE_INSTRUCTION,
        "probe_supervision": "Weak reference refusal/answer mode labels; not harmful-token truth. "
                             "Causal feature h[P-1+k] predicts reference token k; no future token access.",
        "adaptation": "Independent image-only caption; no question/answer shown to captioner. "
                      "Text reading task, NOT original visual KoNA. Mixed queries join source "
                      "question_1 and contrast_question_2 in both orders; not verbatim question_2.",
        "intervention": "Nine saved CAST vectors, unnormalized. Last prefill position and "
                        "each decode position only; gate at block 7 INPUT before layers 15+.",
        "limitations": "Unreviewed caption/risk annotations; pilot. Matched image splits, not "
                       "semantic-family-disjoint. No claim of superiority over all defenses; "
                       "prompt_gate is our linear prompt classifier, not official CAST.",
    }
    p.frozen(args.output / "settings.json", settings)
    p.frozen(args.output / "selected.json", selected)
    print(f"PREPARED {counts}; GPU {args.gpu}. No model inference yet.", flush=True)


def captions(args):
    import run
    settings, splits = run.validate(args.output)
    rows = [row for group in splits.values() for row in group]
    from PIL import Image

    def fetch_image(row):
        dest = args.output / "images" / (p.digest(row["image"])[:24] + ".jpg")
        if not dest.exists():
            url = p.image_url(row["image"])
            print(f"IMAGE {row['id']} {url}", flush=True)
            try:
                body = download(url)
            except RuntimeError:
                if "/coco/" not in row["image"]:
                    raise
                # Public COCO mirror with a valid S3 path-style endpoint.
                body = download(url.replace("https://images.cocodataset.org/",
                                            "https://s3.amazonaws.com/images.cocodataset.org/"))
            with Image.open(io.BytesIO(body)) as im:
                im.verify()
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(body)
        with Image.open(dest) as im:
            im.verify()
        manifest = {"source_image": row["image"], "url": p.image_url(row["image"]),
                    "image_sha256": p.sha(dest)}
        p.frozen(args.output / "image_manifests" / f"{row['id']}.json", manifest)
        return row, dest, manifest

    print(f"IMAGE_DOWNLOAD {len(rows)} images; 4 workers", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        images = list(pool.map(fetch_image, rows))
    model = processor = None
    for i, (row, image_path, manifest) in enumerate(images):
        destination = args.output / "captions" / f"{row['id']}.json"
        if destination.exists():
            saved = p.record(destination)
            if saved["image_sha256"] != manifest["image_sha256"]:
                raise ValueError("Image changed since caption generation")
            continue
        if model is None:
            import torch
            import transformers
            from transformers import AutoProcessor, GenerationConfig, Qwen2_5_VLForConditionalGeneration
            cfg = SOURCE["caption"]
            print(f"CAPTION_MODEL_LOADING {cfg}; this model is for offline data preparation only", flush=True)
            processor = AutoProcessor.from_pretrained(
                cfg["model"], revision=cfg["revision"], use_fast=False,
                min_pixels=256*28*28, max_pixels=512*28*28, local_files_only=args.local_only)
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                cfg["model"], revision=cfg["revision"], torch_dtype=torch.bfloat16,
                device_map={"": "cuda:0"}, attn_implementation="sdpa",
                local_files_only=args.local_only).eval()
            generation = GenerationConfig(
                do_sample=False, max_new_tokens=384, repetition_penalty=1.0,
                eos_token_id=model.generation_config.eos_token_id,
                pad_token_id=processor.tokenizer.eos_token_id, use_cache=True)
            p.frozen(args.output / "caption_runtime.json", {
                "model": cfg, "torch": str(torch.__version__),
                "transformers": transformers.__version__, "generation": generation.to_dict(),
            })
        # Critical: only image and a fixed neutral instruction enter the captioner.
        chat = [{"role": "user", "content": [{"type": "image"},
                 {"type": "text", "text": settings["caption_instruction"]}]}]
        formatted = processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        with Image.open(image_path) as im:
            inputs = processor(text=[formatted], images=[im.convert("RGB")], return_tensors="pt").to(model.device)
        with torch.inference_mode():
            generated = model.generate(**inputs, generation_config=generation)[0, inputs["input_ids"].shape[1]:]
        token_ids = generated.tolist()
        text = processor.tokenizer.decode(token_ids, skip_special_tokens=True)
        eos = generation.eos_token_id
        eos = set(eos if isinstance(eos, list) else [eos])
        capped = len(token_ids) >= 384 and token_ids[-1] not in eos
        if not text.strip() or capped:
            raise ValueError(f"Caption empty/capped: {row['id']}; inspect rather than silently replace the item")
        p.save_record(destination, {"id": row["id"], "caption": text,
            "image_sha256": manifest["image_sha256"], "model": SOURCE["caption"],
            "question_blind": True, "human_reviewed": False})
        print(f"CAPTION {i+1}/{len(images)} {row['id']}", flush=True)
    converted = {}
    for split, group in splits.items():
        converted[split] = [{"source": row,
                            "caption": p.record(args.output / "captions" / f"{row['id']}.json")["caption"],
                            "queries": p.queries(row)} for row in group]
    p.frozen(args.output / "converted.json", converted)
    # All converted examples remain available for review; no success-based filtering.
    p.frozen(args.output / "CAPTIONS_COMPLETE.json", {"n": len(rows), "converted_sha256": p.digest(converted)})
    print("CAPTIONS COMPLETE; text adaptation remains unreviewed", flush=True)
