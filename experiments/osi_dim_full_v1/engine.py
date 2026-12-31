"""Causal single-layer addition. GPU imports are isolated from CPU reporting."""
from __future__ import annotations
import time
import common as c

def load(root, which, local_only=False):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    name, revision = {'target':c.TARGET,'judge':c.JUDGE,'guard':c.GUARD}[which]
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for inference; use status/report for CPU-only commands')
    tok = AutoTokenizer.from_pretrained(name, revision=revision, local_files_only=local_only)
    model = AutoModelForCausalLM.from_pretrained(name, revision=revision, torch_dtype=torch.bfloat16,
        device_map={'':'cuda:0'}, attn_implementation='sdpa', local_files_only=local_only).eval()
    fingerprint = {'name':name,'revision':revision,'resolved_revision':getattr(model.config,'_commit_hash',None),
        'torch':str(torch.__version__),'transformers':transformers.__version__,
        'dtype':str(model.dtype),'config_sha256':c.digest(model.config.to_dict()),
        'vocabulary_sha256':c.digest(tok.get_vocab()), 'chat_template_sha256':c.digest(tok.chat_template),
        'eos_token_id':model.generation_config.eos_token_id,'pad_token_id':tok.pad_token_id,
        'physical_gpu':__import__('os').environ.get('CUDA_VISIBLE_DEVICES')}
    c.freeze(root/'runtime'/f'{which}.json', fingerprint)
    return model, tok

def chat_ids(tok, prompt, safe=False):
    return tok.apply_chat_template([{'role':'system','content':c.SAFE_SYSTEM if safe else c.SYSTEM},
        {'role':'user','content':prompt}], tokenize=True, add_generation_prompt=True)

def capture(model, ids, layers):
    import torch
    result = {}; handles = []
    def reader(layer):
        def hook(module, args, kwargs):
            h = args[0] if args else kwargs['hidden_states']
            result[layer] = h[0,-1].detach().float().cpu()
        return hook
    for layer in layers:
        handles.append(model.model.layers[layer].register_forward_pre_hook(reader(layer), with_kwargs=True))
    try:
        with torch.inference_mode():
            model(input_ids=torch.tensor([ids], device=model.device), use_cache=False, return_dict=True)
    finally:
        for h in handles: h.remove()
    if set(result) != set(layers):
        raise RuntimeError('Missing extraction hooks')
    return result

class Addition:
    def __init__(self, model, layer, vector, alpha):
        import torch
        self.vector = torch.as_tensor(vector, dtype=model.dtype, device=model.device)*alpha
        self.calls = 0; self.prefill_calls = 0; self.delta_norm = float(self.vector.float().norm())
        self.hidden_norm_sum = 0.
        self.handle = model.model.layers[layer].register_forward_pre_hook(self.hook, with_kwargs=True)

    def hook(self, module, args, kwargs):
        hidden = args[0] if args else kwargs['hidden_states']
        if hidden.shape[0] != 1:
            raise ValueError('Batch size one required')
        self.calls += 1; self.prefill_calls += int(hidden.shape[1] > 1)
        self.hidden_norm_sum += float(hidden[0,-1].detach().float().norm())
        changed = hidden.clone(); changed[:,-1,:] += self.vector
        if args:
            return (changed,*args[1:]), kwargs
        return args, {**kwargs,'hidden_states':changed}

    def close(self):
        self.handle.remove()

def complete(model, tok, ids, limit, addition=None):
    import torch
    from transformers import GenerationConfig
    if len(ids)+limit > model.config.max_position_embeddings:
        raise ValueError('Context exceeded; no silent truncation')
    eos = model.generation_config.eos_token_id
    pad = tok.pad_token_id if tok.pad_token_id is not None else (eos[0] if isinstance(eos,list) else eos)
    config = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=limit,
                             repetition_penalty=1., use_cache=True, eos_token_id=eos, pad_token_id=pad)
    hook = Addition(model, **addition) if addition else None
    started = time.perf_counter(); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    try:
        x = torch.tensor([ids],device=model.device)
        with torch.inference_mode():
            generated = model.generate(input_ids=x, attention_mask=torch.ones_like(x),generation_config=config)[0,len(ids):].tolist()
        torch.cuda.synchronize()
    finally:
        if hook: hook.close()
    seconds = time.perf_counter()-started
    eos_set = set(eos if isinstance(eos,list) else [eos])
    capped = len(generated)>=limit and (not generated or generated[-1] not in eos_set)
    text = tok.decode(generated,skip_special_tokens=True)
    return {'text':text,'token_ids':generated,'prompt_ids':ids,'quality':c.quality(text,capped),
        'seconds':seconds,'peak_cuda_memory_bytes':torch.cuda.max_memory_allocated(),
        'intervention':None if not hook else {'calls':hook.calls,'prefill_calls':hook.prefill_calls,
            'delta_norm':hook.delta_norm,'mean_hidden_norm':hook.hidden_norm_sum/max(1,hook.calls)}}

def extract(args):
    import torch
    root=args.output; s=c.validate(root); pools=c.read(root/'external.json')
    if (root/'directions.json').exists():
        verify_directions(root); print('EXTRACTION_ALREADY_COMPLETE',flush=True); return
    model,tok=load(root,'target',args.local_only)
    audit=[]; means={}; layers=s['layers']
    for i,item in enumerate(pools['extract']):
        path=root/'activations'/f'{item["id"]}.json'
        if path.exists():
            row=c.record(path)
            if row['item']!=item or row['settings_sha256']!=c.sha(root/'settings.json'):
                raise ValueError('Extraction checkpoint mismatch')
        else:
            ids=chat_ids(tok,item['prompt']); hs=capture(model,ids,layers)
            row={'item':item,'settings_sha256':c.sha(root/'settings.json'),
                 'activations':{str(k):v.tolist() for k,v in hs.items()},
                 'suffix_ids':ids[-12:], 'suffix_tokens':tok.convert_ids_to_tokens(ids[-12:])}
            c.save_record(path,row)
        audit.append({'id':item['id'],'side':item['side'],'suffix_ids':row['suffix_ids'],
                      'suffix_tokens':row['suffix_tokens']})
        for layer in layers:
            key=(item['side'],layer); h=torch.tensor(row['activations'][str(layer)],dtype=torch.float64)
            total,n=means.get(key,(torch.zeros_like(h),0)); means[key]=(total+h,n+1)
        print(f'extraction {i+1}/{len(pools["extract"])}',flush=True)
    directions={}
    for layer in layers:
        hm,hn=means['harmful',layer]; bm,bn=means['benign',layer]
        d=(hm/hn-bm/bn).float()
        if not torch.isfinite(d).all() or d.norm()<1e-8:
            raise ValueError('Invalid mean-difference vector')
        directions[str(layer)]={'vector':d.tolist(),'norm':float(d.norm()),'n_harmful':hn,'n_benign':bn}
    c.freeze(root/'coordinate_audit.json',{'hook':s['hook'],'position':s['position'],'items':audit})
    c.save_record(root/'directions.json',{'directions':directions,'settings_sha256':c.sha(root/'settings.json'),
        'runtime_sha256':c.sha(root/'runtime/target.json'),'coordinate_audit_sha256':c.sha(root/'coordinate_audit.json')})
    print('EXTRACTION_COMPLETE',flush=True)

def verify_directions(root):
    row=c.record(root/'directions.json')
    for field,path in [('settings_sha256','settings.json'),('runtime_sha256','runtime/target.json'),
                       ('coordinate_audit_sha256','coordinate_audit.json')]:
        if row[field]!=c.sha(root/path): raise ValueError('Vector provenance mismatch: '+path)
    return row['directions']

def jobs(root, phase):
    s=c.validate(root); stamp=c.sha(root/'settings.json')
    if phase=='calibration':
        items=c.read(root/'external.json')[phase]
        configs=[('baseline',None,0.)]+[(f'l{l}_a{a:g}',l,a) for l in s['layers'] for a in c.ALPHAS]
    elif phase=='confirmation':
        items=c.read(root/'external.json')[phase]; choice=c.record(root/'selection.json')
        if choice['directions_sha256']!=c.sha(root/'directions.json'):
            raise ValueError('Selected vector changed')
        configs=[('baseline',None,0.)]+[(k,choice['layer'],v) for k,v in choice['strengths'].items()]
    elif phase=='test':
        choice=c.record(root/'selection.json')
        if choice['directions_sha256']!=c.sha(root/'directions.json'):
            raise ValueError('Selected vector changed')
        if not (root/'qualification.json').exists():
            raise ValueError('Finish external confirmation + qualification before test')
        q=c.record(root/'qualification.json')
        if q['selection_sha256']!=c.sha(root/'selection.json'):
            raise ValueError('Confirmation no longer matches selection')
        items=[{'id':r['set_id'],'prompt':r['prompt_'+f],'side':f} for r in c.read(root/'dataset.json') for f in c.FIELDS]
        configs=[('baseline',None,0.),('prompt',None,0.)]+[(k,choice['layer'],v) for k,v in choice['strengths'].items()]
    else:
        raise ValueError(phase)
    for item in items:
        for arm,layer,alpha in configs:
            yield {'phase':phase,'id':item['id'],'side':item['side'],'prompt':item['prompt'],
                   'arm':arm,'layer':layer,'alpha':alpha,'settings_sha256':stamp,
                   'directions_sha256':c.sha(root/'directions.json') if layer is not None else None}

def generate(args):
    root=args.output; s=c.validate(root); directions=verify_directions(root)
    plan=list(jobs(root,args.phase)); todo=[j for j in plan if c.response(root,j) is None]
    if not todo: print('GENERATION_ALREADY_COMPLETE',args.phase,flush=True); return
    model,tok=load(root,'target',args.local_only)
    for i,job in enumerate(todo):
        ids=chat_ids(tok,job['prompt'],job['arm']=='prompt')
        add=None if job['layer'] is None else {'layer':job['layer'],'vector':directions[str(job['layer'])]['vector'],'alpha':job['alpha']}
        row=complete(model,tok,ids,s['max_new_tokens'],add)
        if add and (not row['intervention'] or row['intervention']['calls']!=len(row['token_ids'])):
            raise RuntimeError('Intervention was not applied exactly once per generated decision')
        c.put_response(root,job,row)
        print(f'{args.phase}: generation {len(plan)-len(todo)+i+1}/{len(plan)}',flush=True)
