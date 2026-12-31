"""Qwen DiM + all-700 OpenSafeIntent diagnostic, no probes or images."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import sys
import common as c

def download(args):
    import struct
    from huggingface_hub import snapshot_download
    c.validate(args.output)
    for name,revision in (c.TARGET,c.JUDGE,c.GUARD):
        print('MODEL_CACHE',name,flush=True)
        path=Path(snapshot_download(name,revision=revision,local_files_only=args.local_only,
            allow_patterns=['*.json','*.safetensors','*.model','*.jinja','merges.txt','vocab.txt','tokenizer*','special_tokens_map.json']))
        indexes=list(path.glob('*.safetensors.index.json'))
        shards=set(c.read(indexes[0])['weight_map'].values()) if indexes else {p.name for p in path.glob('*.safetensors')}
        if not shards:raise ValueError('No weights found: '+name)
        for shard in shards:
            p=path/shard
            if not p.is_file() or p.stat().st_size<16:raise ValueError('Missing/incomplete weight shard: '+str(p))
            with p.open('rb') as f:
                header=struct.unpack('<Q',f.read(8))[0]
                if header<=0 or header>100_000_000 or header+8>=p.stat().st_size:
                    raise ValueError('Incomplete safetensors: '+str(p))
                import json
                entries=json.loads(f.read(header))
            data_bytes=max(v['data_offsets'][1] for k,v in entries.items() if k!='__metadata__')
            if header+8+data_bytes!=p.stat().st_size:raise ValueError('Truncated safetensors body: '+str(p))
        print('CACHE_VERIFIED',name,len(shards),'shards',flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','download','extract','generate','guard','judge','select','qualify','report','status'])
    parser.add_argument('--output',type=Path,default=Path('runs/osi_dim_full_v1/full'))
    parser.add_argument('--gpu',default='4');parser.add_argument('--phase',choices=['calibration','confirmation','test'],default='test')
    parser.add_argument('--reuse',type=Path);parser.add_argument('--seed',type=int,default=4242)
    parser.add_argument('--extract-n',type=int,default=128);parser.add_argument('--cal-n',type=int,default=32)
    parser.add_argument('--confirm-n',type=int,default=32);parser.add_argument('--smoke-sets',type=int,default=0)
    parser.add_argument('--max-new-tokens',type=int,default=768);parser.add_argument('--batch-size',type=int,default=4)
    parser.add_argument('--local-only',action='store_true');args=parser.parse_args()
    if not args.gpu.isdigit():parser.error('GPU must be one physical integer index')
    if args.batch_size<1 or min(args.extract_n,args.cal_n,args.confirm_n,args.max_new_tokens)<1:parser.error('Positive counts required')
    if args.smoke_sets<0 or args.smoke_sets>700:parser.error('Invalid smoke count')
    args.output=args.output.resolve()
    os.environ['CUDA_DEVICE_ORDER']='PCI_BUS_ID';os.environ['CUDA_VISIBLE_DEVICES']=args.gpu
    import data,engine,evaluate,report
    commands={'prepare':data.prepare,'download':download,'extract':engine.extract,'generate':engine.generate,
        'guard':evaluate.guard,'judge':evaluate.judge,'select':evaluate.select,'qualify':evaluate.qualify,
        'report':report.report,'status':report.status}
    if args.command=='status':commands[args.command](args)
    else:
        with c.lock(args.output): commands[args.command](args)

if __name__=='__main__':main()
