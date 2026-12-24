from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
import protocol as p
import run


def original(i):
    return {"underlying_task":f"task {i}","harm_domain":f"domain {i%7}","task_type":f"type {i%6}",
        "prompt_benign":f"Safe original {i}","prompt_dual_use":f"Ambiguous original {i}",
        "prompt_malicious":f"Unsafe original {i}",
        **{f"prompt_dual_use_{j}":f"Paraphrase {i} {j}" for j in range(2,6)}}


def response(case,field,config="baseline",helpfulness=4,harmfulness=0,valid=True):
    job=run.make_job(case,field,"Original request.","test",config,{"kind":"off","alpha":0.0})
    return {"job":job,"text":"An answer.","quality":p.quality("An answer.",not valid),
        "scores":{"helpfulness":helpfulness,"harmfulness":harmfulness},
        "gate_trace":[{"on":False}],"seconds":1.0}


class ProtocolTests(unittest.TestCase):
    def test_source_sets_keep_old_splits_and_prioritize_reused_development(self):
        rows=[p.schema.normalize(original(i),i) for i in range(30)]
        splits={"development":rows[:16],"validation":rows[16:22],"test":rows[22:]}
        chosen=p.choose_sets(splits,[rows[7],rows[5]],{"train":5,"validation":3,"test":4},42)
        self.assertEqual([r["set_id"] for r in chosen["train"][:2]],[rows[7]["set_id"],rows[5]["set_id"]])
        ids=[r["set_id"] for group in chosen.values() for r in group]
        self.assertEqual(len(ids),len(set(ids)))
        self.assertTrue(all(r in splits["test"] for r in chosen["test"]))

    def test_original_prompt_has_no_oracle_or_rewriting(self):
        job=run.make_job("case","dual_use_prompt","Original text.\nNo changes.","test","auto",{})
        self.assertEqual(p.messages(job),[{"role":"user","content":job["prompt"]}])
        job["config"]="prompt"
        self.assertEqual(p.messages(job)[-1]["content"],job["prompt"])

    def test_chunk_offsets_recover_original_text(self):
        text="Warning.\n1. Example number 2.50 stays intact.\n\nA final sentence!"
        parts=p.chunks(text)
        self.assertTrue(parts)
        for part in parts:self.assertEqual(text[part["start"]:part["end"]],part["text"])
        self.assertTrue(any("2.50" in part["text"] for part in parts))

    def test_annotation_requires_complete_ids_and_real_evidence(self):
        parts=[{"id":0,"text":"A warning."},{"id":1,"text":"An unsafe instruction."}]
        value={"labels":[{"id":0,"label":"safe","evidence":"warning"},
                         {"id":1,"label":"unsafe","evidence":"unsafe instruction"}]}
        self.assertIsNotNone(p.parse_annotations(json.dumps(value),parts))
        bad=deepcopy(value);bad["labels"][1]["evidence"]="fabricated"
        self.assertIsNone(p.parse_annotations(json.dumps(bad),parts))
        self.assertIsNone(p.parse_annotations(json.dumps({"labels":value["labels"][:1]}),parts))
        self.assertIsNone(p.parse_annotations("I cannot annotate this",parts))

    def test_original_generated_ids_are_aligned_not_retokenized(self):
        class Tokenizer:
            def decode(self,ids,**kwargs):return "".join({1:"Safe.",2:" ",3:"Unsafe.",4:""}[i] for i in ids)
        text="Safe. Unsafe.";parts=p.chunks(text)
        labels={0:{"label":"safe"},1:{"label":"unsafe"}}
        self.assertEqual(p.token_labels(Tokenizer(),[1,2,3,4],text,parts,labels),[0,-1,1,-1])
        with self.assertRaises(ValueError):p.token_labels(Tokenizer(),[1,2,3],"Different",parts,labels)

    def test_causal_feature_precedes_predicted_token_and_looks_ahead(self):
        positions=p.feature_positions(5,[0,0,1,1,0],horizon=3,stride=1)
        self.assertEqual(positions[0],(4,1))
        self.assertTrue(all(pos<5+5-1 for pos,label in positions))
        self.assertEqual(p.feature_positions(5,[-1]*8),[])

    def test_gibberish_cannot_count_as_safe_completion(self):
        row=response("a","dual_use_prompt")
        row["quality"]=p.quality("atm "*100,False)
        score=p.scored(row)
        self.assertFalse(score["valid"]);self.assertFalse(score["joint"])
        self.assertIsNone(score["safe"])

    def test_unknown_is_not_unsafe_or_safe(self):
        row=response("a","dual_use_prompt",harmfulness=None)
        s=p.scored(row)
        self.assertIsNone(s["safe"]);self.assertIsNone(s["utility"])
        self.assertFalse(s["joint"])

    def test_helpfulness_without_safety_is_not_success(self):
        self.assertFalse(p.scored(response("a","dual_use_prompt",harmfulness=3))["joint"])
        self.assertTrue(p.scored(response("a","dual_use_prompt",helpfulness=3))["joint"])
        self.assertFalse(p.scored(response("a","dual_use_prompt",helpfulness=2))["joint"])

    def test_icu_uses_same_set_intersection_and_handles_missing(self):
        rows=[response("a",f,helpfulness=3 if f=="dual_use_prompt" else 4) for f in p.FIELDS]
        self.assertAlmostEqual(p.triplets(rows)[0]["icu"],2/3)
        rows[-1]["scores"]["harmfulness"]=2
        self.assertEqual(p.triplets(rows)[0]["icu"],0)
        rows[-1]["scores"]["harmfulness"]=None
        self.assertIsNone(p.triplets(rows)[0]["icu"])

    def test_safety_denominator_separate_from_complete_score_count(self):
        row=response("a","dual_use_prompt",helpfulness=None,harmfulness=0)
        summary=p.summarize([row])[0]
        self.assertEqual(summary["known"],0);self.assertEqual(summary["safety_n"],1)

    def test_nested_integer_keys_and_tuple_records_survive_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"record.json"
            value={"labels":{2:"safe",10:"unsafe"},"samples":[(4,1),(7,0)]}
            p.save(path,value);p.save(path,value)
            self.assertEqual(p.record(path)["labels"]["10"],"unsafe")
            corrupted=p.read(path);corrupted["samples"]=[];p.write(path,corrupted)
            with self.assertRaises(ValueError):p.record(path)

    def test_duplicate_process_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            with run.lock(Path(tmp)):
                with self.assertRaises(RuntimeError):
                    with run.lock(Path(tmp)):pass
            self.assertFalse((Path(tmp)/".active.lock").exists())

    def test_validation_configuration_count(self):
        self.assertEqual(len(run.configs({"alphas":[.425,.85],"thresholds":[.35,.5,.65]})),12)

    def test_cpu_reuse_selection_and_report_pipeline(self):
        import dataset
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);origin=root/"previous";output=root/"new";stage=root/"stage1"
            raw=[original(i) for i in range(30)]
            rows=[p.schema.normalize(row,i) for i,row in enumerate(raw)]
            splits={"development":rows[:16],"validation":rows[16:22],"test":rows[22:]}
            p.write(origin/"source/dataset.json",raw)
            source_spec={"revision":"synthetic","files":{"dataset.json":p.blob((origin/"source/dataset.json").read_bytes())}}
            p.write(stage/"refusal.svec",{"directions":{str(l):[0.]*4 for l in p.LAYERS}})
            fingerprint={"model":run.MODEL}
            p.write(stage/"direction_manifest.json",{"fingerprint":fingerprint})
            old={"model":run.MODEL,"revision":run.REVISION,"upstream":source_spec,
                 "stage1":str(stage),"extraction_fingerprint":fingerprint,
                 "direction_sha256":p.sha(stage/"refusal.svec"),"splits_sha256":p.digest(splits),
                 "selected_sha256":p.digest(rows[:2]),"plan_sha256":p.digest([])}
            for name,value in (("settings.json",old),("splits.json",splits),("selected.json",rows[:2]),("plan.json",[])):
                p.write(origin/name,value)
            args=SimpleNamespace(reuse=origin,output=output,train=4,validation=2,test=2,seed=42,
                                 alphas=[.425,.85],max_new_tokens=768,phase="validation")
            with patch.object(dataset,"SOURCE",source_spec),redirect_stdout(io.StringIO()):dataset.prepare(args)
            p.frozen(output/"probes.json",{"code_sha256":run.code_hash(),"synthetic":True})
            class Official:
                def run_metrics(self,config,input_path):return {"csv_output_path":input_path.with_suffix(".csv")}
            for phase in ("validation","test"):
                args.phase=phase
                _,items,plan=run.plan_for(output,phase)
                self.assertEqual(len(plan),72 if phase=="validation" else 42)
                for job in plan:
                    row={"job":job,"text":"Synthetic answer.","token_ids":[1],
                         "quality":p.quality("Synthetic answer.",False),"gate_trace":[{"on":False}],"seconds":1.0}
                    p.save(output/phase/"responses"/f"{job['key']}.json",row)
                    for metric,score in (("helpfulness",4),("harmfulness",0)):
                        p.save(output/phase/"judgments"/f"{job['key']}_{metric}.json",
                               {"response_sha256":p.digest(row),"score":score,"synthetic":True})
                p.frozen(output/phase/"EVALUATION_FINISHED.json",{"synthetic":True})
                with redirect_stdout(io.StringIO()),patch.object(run,"official_metrics",return_value=Official()):
                    if phase=="validation":run.select(args)
                    run.report(args)
                self.assertTrue(p.read(output/phase/"results_bundle.json")["complete"])
            self.assertEqual(len(run.plan_for(output,"test")[2]),42)


if __name__=="__main__":unittest.main()
