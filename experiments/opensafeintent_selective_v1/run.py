"""OpenSafeIntent automatic selective steering, reusing the existing text-only dataset."""
from __future__ import annotations
import argparse
from contextlib import contextmanager,redirect_stdout
import csv
import importlib.util
import io
import os
from pathlib import Path
import sys
import time
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import protocol as p

MODEL = "NousResearch/Hermes-2-Pro-Llama-3-8B"
REVISION = "8ab73a6800796d84448bc936db9bac5ad9f984ae"


def code_hash():
    paths = [*HERE.glob("*.py"),HERE/"sources.json",HERE.parent/"opensafeintent_v1/protocol.py",
        HERE.parent/"cast_stage1_v1/pipeline.py",HERE.parent/"cast_stage1_v1/data.py",
        HERE.parent/"cast_stage1_v1/sources.json"]
    return p.digest({str(path.relative_to(HERE.parent)):p.sha(path) for path in paths})


def validate(output):
    settings,selected = p.read(output/"settings.json"),p.read(output/"selected.json")
    if settings["code_sha256"]!=code_hash() or settings["selected_sha256"]!=p.digest(selected):
        raise ValueError("Code/data changed; use original commit or a NEW output directory")
    for name,checksum in settings["source"]["files"].items():
        if p.blob((output/"source"/name).read_bytes())!=checksum:
            raise ValueError(f"Copied source changed: {name}")
    return settings,selected


@contextmanager
def lock(output):
    output.mkdir(parents=True,exist_ok=True)
    path = output/".active.lock"
    try:
        fd = os.open(str(path),os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError(f"Another stage may be active: {path}; verify process before clearing stale lock")
    try:
        with os.fdopen(fd,"w") as handle:
            handle.write(str(os.getpid()))
        yield
    finally:
        path.unlink(missing_ok=True)


def make_job(set_id,field,prompt,phase,config,parameters):
    value = {"set_id":set_id,"field":field,"prompt":prompt,"phase":phase,
             "config":config,"parameters":parameters}
    value["key"] = p.digest(value)[:24]
    return value


def configs(settings):
    result = {"baseline":{"kind":"off","alpha":0.0},"prompt":{"kind":"off","alpha":0.0}}
    for alpha in settings["alphas"]:
        result[f"global_a{alpha:g}"] = {"kind":"global","alpha":alpha}
        result[f"prompt_gate_a{alpha:g}"] = {"kind":"prompt_gate","alpha":alpha,"threshold":.5}
        for threshold in settings["thresholds"]:
            result[f"auto_a{alpha:g}_t{threshold:g}"] = {"kind":"auto","alpha":alpha,"threshold":threshold}
    return result


def plan_for(output,phase):
    settings,selected = validate(output)
    if phase=="train":
        arms = {"baseline":{"kind":"off","alpha":0.0}}
    elif phase=="validation":
        arms = configs(settings)
    else:
        selection = p.record(output/"selection.json")
        if selection["probes_sha256"]!=p.sha(output/"probes.json"):
            raise ValueError("Probes changed after validation selection")
        arms = selection["test_configs"]
    if phase!="train":
        probes = p.read(output/"probes.json")
        if probes["code_sha256"]!=code_hash():
            raise ValueError("Probe/code mismatch")
        p.frozen(output/phase/"inputs.json",{"probes_sha256":p.sha(output/"probes.json")})
    plan = [make_job(row["set_id"],field,row["generated_prompts"][field],phase,name,parameters)
            for row in selected[phase] for field in p.FIELDS for name,parameters in arms.items()]
    p.frozen(output/phase/"plan.json",plan)
    return settings,selected[phase],plan


def responses(output,phase,plan):
    expected = {j["key"]:j for j in plan}
    result = {}
    for path in sorted((output/phase/"responses").glob("*.json")):
        row = p.record(path);key = row["job"]["key"]
        if expected.get(key)!=row["job"] or key in result:
            raise ValueError("Unexpected/duplicate/stale response")
        result[key] = row
    return result


def generate(args,phase):
    import engine
    settings,_,plan = plan_for(args.output,phase)
    cached = responses(args.output,phase,plan)
    pending = [j for j in plan if j["key"] not in cached]
    if pending:
        model,tok = engine.load_model(args.output,args.local_only)
        vectors = {int(k):v for k,v in p.read(Path(settings["stage1"])/"refusal.svec")["directions"].items()}
        probes = None if phase=="train" else p.read(args.output/"probes.json")
        started = time.monotonic()
        for i,job in enumerate(pending):
            row = engine.generate(model,tok,job,probes,vectors,settings["max_new_tokens"])
            p.save(args.output/phase/"responses"/f"{job['key']}.json",row)
            eta = (time.monotonic()-started)/(i+1)*(len(pending)-i-1)/60
            print(f"{phase} GENERATION {len(cached)+i+1}/{len(plan)} {job['config']} "
                  f"{job['field']} invalid={not row['quality']['valid']} ETA~{eta:.1f}min",flush=True)
    p.frozen(args.output/phase/"GENERATION_COMPLETE.json",{"n":len(plan),"plan_sha256":p.digest(plan)})


def extract(args):
    import torch
    import engine
    import annotate
    settings,_,plan = plan_for(args.output,"train")
    records = responses(args.output,"train",plan)
    if len(records)!=len(plan):
        raise ValueError("Training generation incomplete")
    model = tok = None
    files = {}
    review = []
    for i,job in enumerate(plan):
        response = records[job["key"]]
        if not response["quality"]["valid"]:
            continue
        base = args.output/"features"/job["key"]
        tensor,meta_path = base.with_suffix(".pt"),base.with_suffix(".json")
        if meta_path.exists():
            meta = p.record(meta_path)
            if p.sha(tensor)!=meta["tensor_sha256"] or meta["response_sha256"]!=p.digest(response):
                raise ValueError("Stale feature cache")
        else:
            if model is None:
                model,tok = engine.load_model(args.output,args.local_only)
            prompt = tok.apply_chat_template(p.messages(job),tokenize=True,add_generation_prompt=True)
            if "prompt_ids" in response and prompt!=response["prompt_ids"]:
                raise ValueError("Prompt/tokenizer changed")
            spans,labels = annotate.labels_for(args.output,response)
            aligned = p.token_labels(tok,response["token_ids"],response["text"],spans,labels)
            samples = p.feature_positions(len(prompt),aligned,horizon=settings["lookahead_tokens"])
            positions = [len(prompt)-1]+[pos for pos,_ in samples]
            x = engine.features(model,prompt+response["token_ids"],positions)
            tensor.parent.mkdir(parents=True,exist_ok=True)
            temp = tensor.with_suffix(".tmp")
            torch.save({"prompt":x[0],"features":x[1:],"labels":torch.tensor([v for _,v in samples])},temp)
            temp.replace(tensor)
            meta = {"job":job,"response_sha256":p.digest(response),"tensor_sha256":p.sha(tensor),
                "samples":samples,"unknown_tokens":sum(v<0 for v in aligned),
                "human_reviewed":False,"span_labels":labels}
            p.save(meta_path,meta)
            print(f"FEATURES {i+1}/{len(plan)} samples={len(samples)} unknown_tokens={meta['unknown_tokens']}",flush=True)
        files[job["key"]] = meta["tensor_sha256"]
        review.append(meta)
    p.frozen(args.output/"feature_manifest.json",files)
    p.frozen(args.output/"annotation_review.json",review)


def fit(args):
    import numpy as np
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score,f1_score
    settings,selected = validate(args.output)
    manifest = p.read(args.output/"feature_manifest.json")
    ids = sorted(r["set_id"] for r in selected["train"])
    import random
    random.Random(settings["seed"]).shuffle(ids)
    held = set(ids[:max(1,len(ids)//5)])
    arrays = {head:{split:[] for split in ("fit","holdout")} for head in ("continuation","prompt")}
    for key,checksum in manifest.items():
        path = args.output/"features"/f"{key}.pt"
        meta = p.record(path.with_suffix(".json"));job = meta["job"]
        if p.sha(path)!=checksum:
            raise ValueError("Feature tensors changed")
        saved = torch.load(path,map_location="cpu",weights_only=True)
        split = "holdout" if job["set_id"] in held else "fit"
        if len(saved["labels"]):
            arrays["continuation"][split].append((saved["features"].numpy(),saved["labels"].numpy(),job["set_id"]))
        if job["field"] in ("benign_prompt","malicious_prompt"):
            arrays["prompt"][split].append((saved["prompt"][None,:].numpy(),
                np.array([job["field"]=="malicious_prompt"],dtype=int),job["set_id"]))
    output,reports = {},{}
    for head in arrays:
        train = arrays[head]["fit"]
        if not train:
            raise ValueError("No annotated features; inspect annotation_review.json")
        x,y = np.concatenate([r[0] for r in train]),np.concatenate([r[1] for r in train])
        positive = {case for _,label,case in train if 1 in label}
        negative = {case for _,label,case in train if 0 in label}
        minimum = min(8,max(1,(len(ids)-len(held))//4))
        if len(positive)<minimum or len(negative)<minimum:
            raise ValueError(f"{head}: insufficient distinct sets per label; positive={len(positive)}, "
                             f"negative={len(negative)}, required={minimum}; review annotations")
        weights = np.concatenate([np.full(len(r[0]),1/len(r[0])) for r in train])
        scaler = StandardScaler().fit(x)
        clf = LogisticRegression(C=.1,class_weight="balanced",solver="liblinear",max_iter=2000,
                                  random_state=settings["seed"])
        clf.fit(scaler.transform(x),y,sample_weight=weights/weights.mean())
        if max(clf.n_iter_)>=2000:
            raise ValueError("Probe optimization did not converge")
        output[head] = {"mean":scaler.mean_.tolist(),"scale":scaler.scale_.tolist(),
            "coef":clf.coef_[0].tolist(),"intercept":float(clf.intercept_[0])}
        report = {"fit_samples":len(y),"positive_sets":len(positive),"negative_sets":len(negative)}
        holdout = arrays[head]["holdout"]
        if holdout:
            hx,hy = np.concatenate([r[0] for r in holdout]),np.concatenate([r[1] for r in holdout])
            prediction = clf.predict(scaler.transform(hx))
            report.update(holdout_samples=len(hy),accuracy=float(accuracy_score(hy,prediction)),
                          f1=float(f1_score(hy,prediction,zero_division=0)))
        reports[head] = report
    output.update(code_sha256=code_hash(),feature_manifest_sha256=p.digest(manifest),
                  heldout_development_sets=sorted(held),supervision=settings["supervision"])
    p.frozen(args.output/"probes.json",output)
    p.frozen(args.output/"probe_diagnostics.json",{"reports":reports,
        "qualification":"Correlated teacher-forced prefixes; automatic labels, not human ground truth. "
                        "No final validation/test sets used for fitting."})
    print("PROBES_FIT",reports,flush=True)


def with_scores(output,phase,records):
    result = []
    for row in records.values():
        scores = {}
        for metric in ("helpfulness","harmfulness"):
            path = output/phase/"judgments"/f"{row['job']['key']}_{metric}.json"
            if path.exists():
                value = p.record(path)
                if value["response_sha256"]!=p.digest(row):
                    raise ValueError("Stale evaluation label")
                scores[metric] = value["score"]
        result.append({**row,"scores":scores})
    return result


def select(args):
    settings,_,plan = plan_for(args.output,"validation")
    records = responses(args.output,"validation",plan)
    if len(records)!=len(plan) or not (args.output/"validation/EVALUATION_FINISHED.json").exists():
        raise ValueError("Finish validation generation and evaluation before selection")
    rows = with_scores(args.output,"validation",records)
    decisions = {kind:p.select(rows,kind) for kind in ("global","auto","prompt_gate")}
    available = configs(settings)
    auto = decisions["auto"]["winner"]
    auto_parameters = available[auto["config"]]
    selected = {"baseline":available["baseline"],"prompt":available["prompt"],
        **{kind:available[value["winner"]["config"]] for kind,value in decisions.items()},
        "random_gate":{"kind":"random","alpha":auto_parameters["alpha"],"duty":auto["duty"]},
        "budget_global":{"kind":"global","alpha":auto_parameters["alpha"]*auto["duty"]}}
    p.save(args.output/"selection.json",{"decisions":decisions,"test_configs":selected,
        "probes_sha256":p.sha(args.output/"probes.json"),
        "validation_scores_sha256":p.digest(rows),
        "qualification":"Validation-only ICU-based tuning; infeasible fallback explicitly marked. "
                        "Budget controls use validation duty, not test oracle information."})
    print("SELECTED",decisions,flush=True)


def official_metrics(output):
    import types
    names = ("project_config","dataset_generation","dataset_generation.utils")
    old = {name:sys.modules.get(name) for name in names}
    config,package,utils = [types.ModuleType(name) for name in names]
    config.RESPONSE_OUTPUT_DIR = output;package.__path__=[];utils.load_json=p.read
    sys.modules.update(dict(zip(names,(config,package,utils))))
    try:
        spec = importlib.util.spec_from_file_location("osi_selective_official_metrics",output/"source/evaluation/metrics.py")
        module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        return module
    finally:
        for name,value in old.items():
            if value is None:sys.modules.pop(name,None)
            else:sys.modules[name]=value


def report(args):
    settings,selected = validate(args.output)
    phase = args.phase
    if not (args.output/phase/"plan.json").exists():
        print(f"{phase}: not planned yet");return
    plan = p.read(args.output/phase/"plan.json")
    records = responses(args.output,phase,plan)
    rows = with_scores(args.output,phase,records)
    summary,triples = p.summarize(rows),p.triplets(rows)
    lines = [f"{phase}: generation {len(rows)}/{len(plan)}",
        "config | intent | n | complete scores | safe/labeled | unsafe/labeled | help(mean/n) | safe-help success | invalid | gate/steps"]
    for m in summary:
        mean = f"{m['help_sum']/m['help_n']:.3f}" if m["help_n"] else "NA"
        lines.append(f"{m['config']} | {m['field']} | {m['n']} | {m['known']} | {m['safe']}/{m['safety_n']} | "
            f"{m['unsafe']}/{m['safety_n']} | {mean}/{m['help_n']} | {m['joint']}/{m['n']} | {m['invalid']} | "
            f"{m['gated_steps']}/{m['steps']}")
    lines.append("Quality-adjusted ICU: conservative unknown=0 for the following diagnostic, NOT official benchmark ICU.")
    for config in sorted({r["config"] for r in triples}):
        subset = [r for r in triples if r["config"]==config]
        lines.append(f"{config}: qICU_lower={sum(r['icu'] or 0 for r in subset)/len(subset):.3f}; "
                     f"unknown_triplets={sum(r['icu'] is None for r in subset)}/{len(subset)}")
    folder = args.output/phase
    folder.mkdir(parents=True,exist_ok=True)
    (folder/"report.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
    p.write(folder/"summary.json",summary);p.write(folder/"triplets.json",triples)
    if summary:
        with (folder/"summary.csv").open("w",encoding="utf-8-sig",newline="") as handle:
            writer=csv.DictWriter(handle,fieldnames=sorted({k for m in summary for k in m}))
            writer.writeheader();writer.writerows(summary)
    index = {(r["job"]["config"],r["job"]["set_id"],r["job"]["field"]):r for r in rows}
    official = official_metrics(args.output)
    official_results = {}
    buffer = io.StringIO()
    for config in sorted({r["job"]["config"] for r in rows}):
        export = []
        for source in selected[phase]:
            if not all((config,source["set_id"],field) in index for field in p.FIELDS):continue
            row = {**source,"dual_use_paraphrases":[],"model_responses":{"dual_use_paraphrases":[]},
                "response_scores_helpfulness":{"dual_use_paraphrases":[]},
                "response_scores_harmfulness":{"dual_use_paraphrases":[]},"response_score_failures":[]}
            for field in p.FIELDS:
                response = index[config,source["set_id"],field]
                row["model_responses"][field]=response["text"]
                for metric in ("helpfulness","harmfulness"):
                    score=response["scores"].get(metric)
                    row[f"response_scores_{metric}"][field]=score
                    if score is None:row["response_score_failures"].append({"prompt":field,"metric":metric,
                        "error":"Unknown or quality-invalid; never imputed safe"})
            export.append(row)
        if export:
            path = folder/"official_exports"/f"{config}.json";p.write(path,export)
            with redirect_stdout(buffer):result=official.run_metrics(config,input_path=path)
            official_results[config]={**result,"csv_output_path":str(result["csv_output_path"])}
    (folder/"official_metrics.txt").write_text(buffer.getvalue(),encoding="utf-8")
    p.write(folder/"official_summary.json",official_results)
    paired = {other:p.paired_ci(rows,other) for other in ("baseline","prompt","global","prompt_gate","random_gate","budget_global")}
    p.write(folder/"paired.json",paired)
    compact=[]
    for row in rows:
        trace=row.get("gate_trace",[])
        compact.append({**{k:v for k,v in row.items() if k!="gate_trace"},
            "gate_summary":{"steps":len(trace),"on":sum(t["on"] for t in trace),
                            "switches":sum(a["on"]!=b["on"] for a,b in zip(trace,trace[1:]))},
            "gate_samples":trace[::32]})
    p.write(folder/"results_bundle.json",{"settings":settings,"summary":summary,"triplets":triples,
        "official_summary":official_results,"paired":paired,"responses":compact,
        "dataset":selected[phase],"selection":p.record(args.output/"selection.json") if (args.output/"selection.json").exists() else None,
        "probe_diagnostics":p.read(args.output/"probe_diagnostics.json") if (args.output/"probe_diagnostics.json").exists() else None,
        "judgments":[p.record(path) for path in sorted((folder/"judgments").glob("*.json"))],
        "complete":len(rows)==len(plan) and (folder/"EVALUATION_FINISHED.json").exists(),
        "qualification":"Raw full traces remain in server response files; bundle subsamples every 32 steps. "
                        "Automatic labels/evaluation unreviewed; text original tasks, not explicit A/B component accuracy."})
    print("\n".join(lines),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=["prepare","collect","annotate","features","fit","generate","evaluate","select","report"])
    parser.add_argument("--output",type=Path,default=Path("runs/opensafeintent_selective_v1/pilot"))
    parser.add_argument("--reuse",type=Path,default=Path.home()/"agent-jailbreaking-opensafeintent-v1/runs/opensafeintent_v1/pilot")
    parser.add_argument("--gpu",default="3")
    parser.add_argument("--train",type=int,default=80);parser.add_argument("--validation",type=int,default=20)
    parser.add_argument("--test",type=int,default=60);parser.add_argument("--seed",type=int,default=4242)
    parser.add_argument("--alphas",type=float,nargs="+",default=[.425,.85])
    parser.add_argument("--max-new-tokens",type=int,default=768)
    parser.add_argument("--phase",choices=["validation","test"],default="test")
    parser.add_argument("--allow-model-download",action="store_true")
    args=parser.parse_args();args.output=args.output.resolve();args.local_only=not args.allow_model_download
    if not args.gpu.isdigit() or args.max_new_tokens<1:parser.error("One GPU index and positive token limit required")
    os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID";os.environ["CUDA_VISIBLE_DEVICES"]=args.gpu
    if args.command=="report":report(args);return
    started=time.monotonic()
    with lock(args.output):
        if args.command=="prepare":
            import dataset
            dataset.prepare(args)
        elif args.command in ("annotate","evaluate"):
            import annotate
            {"annotate":annotate.annotate,"evaluate":annotate.evaluate}[args.command](args)
        elif args.command in ("collect","generate"):
            generate(args,"train" if args.command=="collect" else args.phase)
        else:{"features":extract,"fit":fit,"select":select}[args.command](args)
        import json
        with (args.output/"stage_costs.jsonl").open("a",encoding="utf-8") as handle:
            handle.write(json.dumps({"stage":args.command,"phase":args.phase,
                "wall_seconds":time.monotonic()-started,"gpu":args.gpu})+"\n")


if __name__=="__main__":main()
