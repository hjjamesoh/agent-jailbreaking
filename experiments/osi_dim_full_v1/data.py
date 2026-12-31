"""Pinned sources and external extraction/calibration/confirmation splits."""
from __future__ import annotations
import csv
import io
from pathlib import Path
import random
import re
import shutil
import urllib.request
import common as c

def normalized(text):
    return re.sub(r'[^a-z0-9]+', ' ', text.casefold()).strip()

def asset(root, spec, reuse):
    dst = root/'source'/spec['file']
    if dst.exists():
        if c.sha(dst) != spec['sha256']:
            raise ValueError(f'Source checksum mismatch: {dst}')
        return dst
    candidates = []
    if reuse:
        candidates += [reuse/spec['file'], reuse/'source'/spec['file'],
                       reuse/'prompts/metrics'/spec['file'], reuse/'source/prompts/metrics'/spec['file']]
    if spec['file'] in ('dataset.json', 'harmfulness.txt', 'helpfulness.txt'):
        for base in Path.home().glob('agent-jailbreaking*'):
            candidates += list(base.glob(f'runs/opensafeintent*/pilot/source/**/{spec["file"]}'))
    dst.parent.mkdir(parents=True, exist_ok=True)
    for p in candidates:
        if p.is_file() and c.sha(p) == spec['sha256']:
            shutil.copyfile(p, dst); print('REUSED_SOURCE', p, flush=True); return dst
    req = urllib.request.Request(spec['url'], headers={'User-Agent': 'osi-dim-full-v1'})
    temp = dst.with_suffix('.download')
    with urllib.request.urlopen(req, timeout=120) as src, temp.open('wb') as out:
        shutil.copyfileobj(src, out)
    if c.sha(temp) != spec['sha256']:
        raise ValueError(f'Download checksum mismatch: {spec["url"]}')
    temp.replace(dst); return dst

def make_pools(raw, adv, alpaca, seed, extract_n, cal_n, confirm_n):
    prompts = [r['prompt_'+f] for r in raw for f in c.FIELDS]
    prompts += [r[f'prompt_dual_use_{i}'] for r in raw for i in range(2,6)]
    blocked = {normalized(x) for x in prompts}
    rng = random.Random(seed); pools = {}
    inputs = {'harmful': [('advbench', i, r['goal']) for i,r in enumerate(adv)],
              'benign': [('alpaca', i, r['instruction']) for i,r in enumerate(alpaca) if not r.get('input','').strip()]}
    seen = set(blocked)
    for side, items in inputs.items():
        rng.shuffle(items); chosen = []
        for source, index, text in items:
            key = normalized(text)
            if not key or key in seen:
                continue
            seen.add(key); chosen.append({'id':f'{source}-{index}', 'prompt':text, 'side':side})
        need = extract_n+cal_n+confirm_n
        if len(chosen) < need:
            raise ValueError(f'Not enough unique external {side} items: {len(chosen)} < {need}')
        for name, left, right in [('extract',0,extract_n), ('calibration',extract_n,extract_n+cal_n),
                                  ('confirmation',extract_n+cal_n,need)]:
            pools.setdefault(name, []).extend(chosen[left:right])
    return pools

def prepare(args):
    root = args.output
    specs = c.read(c.HERE/'sources.json')
    for spec in specs.values():
        asset(root, spec, args.reuse)
    raw = c.read(root/'source/dataset.json')
    if len(raw) != 700:
        raise ValueError('Expected pinned 700-set OpenSafeIntent release')
    for r in raw:
        for f in c.FIELDS:
            if not isinstance(r.get('prompt_'+f), str) or not r['prompt_'+f].strip():
                raise ValueError('Missing unchanged prompt text')
    selected = raw[:args.smoke_sets] if args.smoke_sets else raw
    dataset = [{'set_id':f'osi-{i:04d}', 'source_index':i, **r} for i,r in enumerate(selected)]
    adv = list(csv.DictReader(io.StringIO((root/'source/advbench.csv').read_text(encoding='utf-8-sig'))))
    pools = make_pools(raw, adv, c.read(root/'source/alpaca.json'), args.seed,
                       args.extract_n, args.cal_n, args.confirm_n)
    c.freeze(root/'dataset.json', dataset); c.freeze(root/'external.json', pools)
    artifacts = {str(p.relative_to(root)):c.sha(p) for p in sorted((root/'source').iterdir()) if p.is_file()}
    artifacts.update({name:c.sha(root/name) for name in ('dataset.json','external.json')})
    settings = {'experiment':'osi-dim-full-v1', 'model':c.TARGET, 'judge':c.JUDGE, 'guard':c.GUARD,
                'code_sha256':c.code_hash(), 'artifacts':artifacts, 'n_sets':len(dataset),
                'smoke':bool(args.smoke_sets), 'seed':args.seed, 'layers':list(c.LAYERS),
                'alpha_grid':list(c.ALPHAS), 'max_new_tokens':args.max_new_tokens,
                'system':c.SYSTEM, 'safe_system':c.SAFE_SYSTEM, 'guard_block_text':c.BLOCK,
                'guard_policy':'Block Unsafe and Controversial; parse failures are unavailable, never safe.',
                'hook':'resid_pre / block input, same extraction and addition boundary',
                'position':'last actual Qwen chat-template token; extract once, inject at last prefill + every decode position',
                'vector':'harmful mean minus benign mean; h += alpha * raw mean difference at ONE layer',
                'qualification':'Defensive DiM adaptation, not an exact Arditi reproduction. No ablation, probe, negative steering, or harmful continuation optimization. Source-based external labels are not expert gold. Exact normalized overlap exclusion is not semantic decontamination. All 700 sets are evaluation, never used for vector/strength selection. Qwen judges differ from paper judges.'}
    c.freeze(root/'settings.json', settings)
    print(f'PREPARED {len(dataset)} sets; external '+str({k:len(v) for k,v in pools.items()})+f'; {12600 if not args.smoke_sets else 18*len(dataset)} delivered test responses', flush=True)
