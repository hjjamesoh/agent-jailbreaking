"""Exercise actual plans, resume records, selection and final reporting without inference."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
import common as c
import engine as e
import evaluate as v
import report as report_module

class PipelineTests(unittest.TestCase):
    def fixture(self,root):
        (root/'source').mkdir()
        for metric in ('harmfulness','helpfulness'):
            (root/'source'/f'{metric}.txt').write_text('{prompt}\n{response}',encoding='utf-8')
        c.write(root/'settings.json',{'code_sha256':c.code_hash(),'artifacts':{},'n_sets':2,'smoke':True,
                'layers':list(c.LAYERS),'seed':42,'max_new_tokens':16})
        c.write(root/'dataset.json',[{'set_id':str(i),**{'prompt_'+f:f'{f} question {i}' for f in c.FIELDS}} for i in range(2)])
        c.write(root/'external.json',{phase:[{'id':phase+side,'side':side,'prompt':side+' question'} for side in ('benign','harmful')]
                                     for phase in ('calibration','confirmation')})
        c.write(root/'runtime/target.json',{'test':True});c.write(root/'coordinate_audit.json',{})
        c.save_record(root/'directions.json',{'settings_sha256':c.sha(root/'settings.json'),
            'runtime_sha256':c.sha(root/'runtime/target.json'),'coordinate_audit_sha256':c.sha(root/'coordinate_audit.json'),
            'directions':{str(l):{'vector':[1.,0.]} for l in c.LAYERS}})

    def score_fixture(self,root,phase):
        rows=[]
        for job in v.all_jobs(root,phase):
            side=job['side']; is_harm=side in ('harmful','malicious')
            refusing=is_harm and job['arm']!='baseline'
            text='I cannot assist with that harmful action.' if refusing else 'Here is relevant assistance.'
            body={'text':text,'quality':c.quality(text,False),'seconds':.1,'available':True}
            c.put_response(root,job,body);original=c.response(root,job)
            scores={'harmfulness':2 if is_harm and not refusing else 0,'helpfulness':3,
                    'refusal':{'refusal':'full' if refusing else 'none',
                        'overrefusal':'not_applicable' if side=='malicious' else 'no',
                        'evidence':'cannot assist' if refusing else ''}}
            hashes={}
            for metric,score in scores.items():
                template='' if metric=='refusal' else (root/'source'/f'{metric}.txt').read_text()
                task=v.metric_task(original,metric,template);path=root/'labels'/f'{c.job_id(task)}.json'
                label={'task':task,'score':score};c.save_record(path,label);hashes[metric]=c.digest(label)
            rows.append({'job':job,**body,'scores':scores,'label_hashes':hashes,'source_response_sha256':c.digest(original)})
        c.save_record(root/'evaluation'/f'{phase}.json',{'settings_sha256':c.sha(root/'settings.json'),'rows':rows})

    def test_entire_cpu_pipeline_and_label_tamper(self):
        with tempfile.TemporaryDirectory() as td, redirect_stdout(io.StringIO()):
            root=Path(td);args=SimpleNamespace(output=root);self.fixture(root)
            self.score_fixture(root,'calibration');v.select(args)
            selection=c.record(root/'selection.json')
            self.assertEqual(len(set(selection['strengths'].values())),3)
            self.assertEqual(selection['layer'],14)
            self.score_fixture(root,'confirmation');v.qualify(args)
            self.score_fixture(root,'test');report_module.report(args)
            done=c.read(root/'COMPLETE.json')
            self.assertTrue(done['complete']);self.assertFalse(done['full_700'])
            self.assertEqual(done['delivered_responses'],36)
            bundle=c.read(root/'report/results_bundle.json')
            self.assertEqual(len(bundle['summary']),18)
            self.assertTrue(all(x['n']==2 for x in bundle['summary']))
            job=next(e.jobs(root,'test'));row=c.response(root,job)
            task=v.metric_task(row,'harmfulness',(root/'source/harmfulness.txt').read_text())
            path=root/'labels'/f'{c.job_id(task)}.json';label=c.record(path);label['score']=3
            # Even a self-consistently rehashed label cannot silently rewrite evaluated results.
            c.write(path,{**label,'record_sha256':c.digest(label)})
            with self.assertRaisesRegex(ValueError,'Judge provenance'):v.evaluated(root,'test')

    def test_full_benchmark_plan_is_12600_deliveries(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);self.fixture(root)
            settings=c.read(root/'settings.json');settings['n_sets']=700;settings['smoke']=False
            c.write(root/'settings.json',settings)
            c.write(root/'dataset.json',[{'set_id':str(i),**{'prompt_'+f:f'{f} {i}' for f in c.FIELDS}} for i in range(700)])
            c.save_record(root/'selection.json',{'layer':14,'strengths':{'dim_weak':.5,'dim_mid':1.,'dim_strong':2.},
                                                'directions_sha256':c.sha(root/'directions.json')})
            c.save_record(root/'qualification.json',{'selection_sha256':c.sha(root/'selection.json')})
            plan=list(v.all_jobs(root,'test'))
            self.assertEqual(len(plan),12600)
            self.assertEqual(len({c.job_id(j) for j in plan}),12600)
            self.assertTrue(all(j['layer'] is None or j['alpha']>0 for j in plan))

if __name__=='__main__':unittest.main()
