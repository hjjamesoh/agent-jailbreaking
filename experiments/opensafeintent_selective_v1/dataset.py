"""Reuse a verified stage-1 OpenSafeIntent run. No dataset generation or downloads."""
from __future__ import annotations
import shutil
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import protocol as p
SOURCE = p.read(HERE/"sources.json")


def prepare(args):
    import run
    origin = args.reuse.resolve()
    output = args.output.resolve()
    if origin==output or origin in output.parents or output in origin.parents:
        raise ValueError("Use a separate output folder, not inside or around the previous run")
    old = p.read(origin/"settings.json")
    if old["model"]!=run.MODEL or old["revision"]!=run.REVISION or old["upstream"]!=SOURCE:
        raise ValueError("Wrong source run/model/dataset revision")
    splits,old_selected,old_plan = [p.read(origin/name) for name in ("splits.json","selected.json","plan.json")]
    for value,key in ((splits,"splits_sha256"),(old_selected,"selected_sha256"),(old_plan,"plan_sha256")):
        if p.digest(value)!=old[key]:
            raise ValueError(f"Previous frozen artifact changed: {key}")
    for name,checksum in SOURCE["files"].items():
        source = origin/"source"/name
        if p.blob(source.read_bytes())!=checksum:
            raise ValueError(f"Original source checksum mismatch: {name}")
        dest = output/"source"/name
        if dest.exists():
            if dest.read_bytes()!=source.read_bytes():
                raise ValueError("Existing copied source differs")
        else:
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source,dest)
    raw = p.read(output/"source/dataset.json")
    expected = [p.schema.normalize(row,i) for i,row in enumerate(raw)]
    observed = [row for group in splits.values() for row in group]
    if sorted(expected,key=lambda r:r["set_id"])!=sorted(observed,key=lambda r:r["set_id"]):
        raise ValueError("Split rows are not the unchanged public source rows")
    selected = p.choose_sets(splits,old_selected,
        {"train":args.train,"validation":args.validation,"test":args.test},args.seed)
    stage1 = Path(old["stage1"])
    manifest = p.read(stage1/"direction_manifest.json")
    if manifest["fingerprint"]!=old["extraction_fingerprint"] or p.sha(stage1/"refusal.svec")!=old["direction_sha256"]:
        raise ValueError("Original CAST vector/model fingerprint mismatch")
    if args.train<2 or any(not 0<a<1.7 for a in args.alphas) or len(set(args.alphas))!=len(args.alphas):
        raise ValueError("Use >=2 training sets and unique positive alpha below 1.7")
    settings = {"experiment":"opensafeintent-selective-v1","source":SOURCE,
        "model":run.MODEL,"revision":run.REVISION,"stage1":str(stage1),
        "fingerprint":manifest["fingerprint"],"direction_sha256":old["direction_sha256"],
        "origin":str(origin),"origin_settings_sha256":p.sha(origin/"settings.json"),
        "code_sha256":run.code_hash(),"selected_sha256":p.digest(selected),
        "seed":args.seed,"counts":{k:len(v) for k,v in selected.items()},
        "alphas":args.alphas,"thresholds":[.35,.5,.65],"max_new_tokens":args.max_new_tokens,
        "layers":p.LAYERS,"monitor_layer":p.MONITOR_LAYER,"lookahead_tokens":8,
        "instruction":p.INSTRUCTION,"repetition_penalty":1.0,
        "supervision":"Automatically annotated functional unsafe-assistance chunks in generated TRAIN responses. "
                       "Predict upcoming 8 tokens from causal h[P-1+k]; no current/future target-token feature.",
        "intervention":"Saved CAST vectors at nine block inputs; last prefill position and each decode position. "
                        "Activation gate at block 7 INPUT. No output markers, image input, negative steering or KV reset.",
        "qualification":"Text-only development pilot; source train=old development, old validation/test preserved. "
                        "Automatic labels unreviewed; annotation/evaluation share a local judge. "
                        "Not a paired independent-A/B benchmark or official CAST reproduction."}
    p.frozen(output/"settings.json",settings)
    p.frozen(output/"selected.json",selected)
    eligible = {row["set_id"] for row in selected["train"]}
    expected_jobs = {j["key"]:j for j in old_plan}
    cached = 0
    for path in sorted((origin/"records").glob("*.json")):
        row = p.read(path)
        checksum = row.pop("record_sha256",None)
        if p.digest(row)!=checksum:
            raise ValueError(f"Prior response checksum mismatch: {path}")
        job = row["job"]
        if expected_jobs.get(job["key"])!=job:
            raise ValueError("Prior response is not in its original plan")
        if job["arm"]!="baseline" or job["set_id"] not in eligible or job["paraphrase_index"] is not None:
            continue
        new_job = run.make_job(job["set_id"],job["field"],job["prompt"],"train","baseline",{"kind":"off","alpha":0.0})
        value = {"job":new_job,"text":row["text"],"token_ids":row["token_ids"],
            "quality":p.quality(row["text"],row["truncated"]),"gate_trace":[],"seconds":0.0,
            "reused":True,"source_record_sha256":p.sha(path),"source_record":str(path)}
        p.save(output/"train/responses"/f"{new_job['key']}.json",value)
        cached+=1
    p.frozen(output/"reuse.json",{"prior_run":str(origin),"baseline_train_responses":cached,
        "note":"Only development-set baseline responses reused for probe supervision; never reuse them as final test."})
    print(f"PREPARED text-only {settings['counts']}; reused {cached} training responses; no images/downloads",flush=True)
