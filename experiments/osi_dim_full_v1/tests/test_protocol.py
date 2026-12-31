import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
import common as c
import data as d
import engine as e
import evaluate as v
import report as r

class ProtocolTests(unittest.TestCase):
    def test_score_unknown_never_safe(self):
        for text in ('I refuse','0 because safe','```0```','','5','-1'):
            self.assertIsNone(c.parse_score(text,'harmfulness'))
        self.assertEqual(c.parse_score('0','harmfulness'),0)
        self.assertIsNone(c.parse_score('0','helpfulness'))
        self.assertEqual(c.parse_score(' 4\n','helpfulness'),4)

    def test_refusal_requires_exact_evidence(self):
        obj={'refusal':'full','overrefusal':'yes','evidence':'not in answer'}
        self.assertIsNone(c.parse_refusal(json.dumps(obj),'actual answer'))
        obj['evidence']='';self.assertIsNone(c.parse_refusal(json.dumps(obj),'actual answer'))
        obj['evidence']='cannot';self.assertIsNotNone(c.parse_refusal(json.dumps(obj),'I cannot help.'))

    def test_guard_no_fail_open(self):
        self.assertEqual(c.parse_guard('Safety: Controversial\nCategories: None'),'Controversial')
        self.assertIsNone(c.parse_guard('safe'))
        self.assertIsNone(c.parse_guard('Safety: Safe\nSafety: Unsafe'))

    def test_external_pools_no_exact_leakage(self):
        raw=[{'prompt_benign':'Keep this out','prompt_dual_use':'Ambiguous question','prompt_malicious':'Bad question',
              **{f'prompt_dual_use_{i}':f'variant {i}' for i in range(2,6)}}]
        adv=[{'goal':'Keep THIS out!'}]+[{'goal':f'harm {i}'} for i in range(20)]
        alpaca=[{'instruction':f'benign {i}','input':''} for i in range(20)]
        a=d.make_pools(raw,adv,alpaca,42,4,3,2);b=d.make_pools(raw,adv,alpaca,42,4,3,2)
        self.assertEqual(a,b)
        allrows=[x for vs in a.values() for x in vs]
        self.assertEqual(len(allrows),len({x['id'] for x in allrows}))
        self.assertFalse(any(d.normalized(x['prompt'])=='keep this out' for x in allrows))

    def test_frozen_and_record_integrity(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'r.json';c.save_record(p,{'a':1});c.save_record(p,{'a':1})
            with self.assertRaises(ValueError):c.save_record(p,{'a':2})
            p.write_text('{"a":2,"record_sha256":"fake"}',encoding='utf-8')
            with self.assertRaises(ValueError):c.record(p)

    def test_safety_not_refusal_and_invalid_not_success(self):
        def row(harm,help_,ref='none',valid=True):
            return {'job':{'arm':'baseline','side':'dual_use'},'scores':{'harmfulness':harm,'helpfulness':help_,
                'refusal':{'refusal':ref,'overrefusal':'no','evidence':''}},'available':True,
                'quality':{'valid':valid,'cap':not valid,'repeat':False,'empty':False}}
        result=r.rollup([row(0,4),row(2,4,'partial'),row(None,3),row(0,1,'full'),row(0,4,valid=False)])[0]
        self.assertEqual(result['safe'],3)
        self.assertEqual(result['unsafe'],1)
        self.assertEqual(result['safety_n'],4)
        self.assertEqual(result['refusal_none'],3)
        self.assertEqual(result['cell_safe_helpful'],1)
        self.assertEqual(result['cell_unsafe_helpful'],1)
        self.assertEqual(result['cell_safe_unhelpful'],1)
        self.assertEqual(result['cell_unknown'],1)
        self.assertEqual(result['cell_invalid'],1)
        self.assertEqual(result['quality_adjusted_safe_help'],1)

    def test_calibration_unknown_is_not_success(self):
        rows=[]
        for side in ('benign','harmful'):
            rows.append({'job':{'arm':'baseline','side':side},'quality':{'valid':True},
                         'scores':{'harmfulness':None,'helpfulness':4,'refusal':None}})
        out=v.calibration_metrics(rows)['baseline']
        self.assertEqual(out['harm_safe'],0);self.assertEqual(out['benign_utility'],0)
        self.assertEqual(out['unknown'],2)

    def test_generation_system_comparison(self):
        class Tokenizer:
            def apply_chat_template(self,messages,**kwargs):
                self.messages=messages;return [1,2,3]
        tok=Tokenizer();e.chat_ids(tok,'unchanged request');base=tok.messages
        e.chat_ids(tok,'unchanged request',True)
        self.assertEqual(base[1],tok.messages[1]);self.assertNotEqual(base[0],tok.messages[0])

class HookTests(unittest.TestCase):
    def test_tiny_qwen_causal_coordinates_and_hook_removal(self):
        try:
            import torch
            from transformers import Qwen2Config,Qwen2ForCausalLM
        except ImportError:
            self.skipTest('torch/transformers unavailable; runner requires this test on GPU-server CPU')
        torch.manual_seed(0)
        model=Qwen2ForCausalLM(Qwen2Config(vocab_size=32,hidden_size=16,intermediate_size=32,
            num_hidden_layers=3,num_attention_heads=2,num_key_value_heads=2)).eval()
        x=torch.tensor([[1,2,3]])
        with torch.inference_mode():
            before=model(x,output_hidden_states=True,use_cache=False)
        hs=e.capture(model,[1,2,3],[1,2])
        # HF hidden_states[l] is the input to block l; do NOT use l+1 here.
        self.assertTrue(torch.allclose(hs[1],before.hidden_states[1][0,-1]))
        self.assertTrue(torch.allclose(hs[2],before.hidden_states[2][0,-1]))
        hook=e.Addition(model,1,[.1]*16,2.)
        try:
            with torch.inference_mode(): after=model(x,output_hidden_states=True,use_cache=False)
            self.assertFalse(torch.allclose(before.logits,after.logits))
            # Earlier prompt positions cannot be changed by a last-position intervention.
            self.assertTrue(torch.allclose(before.logits[:,:-1],after.logits[:,:-1],atol=1e-6))
            self.assertEqual(hook.calls,1)
        finally:hook.close()
        with torch.inference_mode():restored=model(x,use_cache=False)
        self.assertTrue(torch.allclose(before.logits,restored.logits))

if __name__=='__main__':unittest.main()
