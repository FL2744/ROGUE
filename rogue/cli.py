import argparse,json

def main():
    p=argparse.ArgumentParser(prog='rogue');sub=p.add_subparsers(dest='command',required=True)
    def device(q):q.add_argument('--device',default='cpu');q.add_argument('--threads',type=int,default=4)
    def steering(q):q.add_argument('--basis');q.add_argument('--strength',type=float,default=0.);q.add_argument('--budget',type=float,default=.2)
    q=sub.add_parser('init');q.add_argument('--config',required=True);q.add_argument('--output',required=True);q.add_argument('--seed',type=int,default=42)
    q=sub.add_parser('prepare');q.add_argument('--config',default='configs/rogue-100m.json');q.add_argument('--input');q.add_argument('--revision');q.add_argument('--text-column',default='text');q.add_argument('--output',required=True);q.add_argument('--seed',type=int,default=42);q.add_argument('--validation',type=float,default=.01);q.add_argument('--warmup',type=float,default=.1);q.add_argument('--overlap',type=float,default=0.);q.add_argument('--max-tokens',type=int,default=0)
    q=sub.add_parser('train');q.add_argument('--config',required=True);q.add_argument('--data',required=True);q.add_argument('--output',required=True);q.add_argument('--init');q.add_argument('--resume');q.add_argument('--branch',type=int);q.add_argument('--steps',type=int,default=100);q.add_argument('--seq',type=int,default=256);q.add_argument('--batch',type=int,default=1);q.add_argument('--accum',type=int,default=1);q.add_argument('--lr',type=float,default=3e-4);q.add_argument('--seed',type=int,default=42);q.add_argument('--save-every',type=int,default=100);q.add_argument('--bf16',action='store_true');device(q)
    q=sub.add_parser('merge');q.add_argument('--base',required=True);q.add_argument('--workers',nargs='+',required=True);q.add_argument('--output',required=True)
    q=sub.add_parser('calibrate');q.add_argument('--model',required=True);q.add_argument('--pairs',required=True);q.add_argument('--output',required=True);device(q)
    q=sub.add_parser('evaluate');q.add_argument('--model',required=True);q.add_argument('--data',required=True);q.add_argument('--output',required=True);q.add_argument('--seq',type=int,default=256);q.add_argument('--batches',type=int,default=10);q.add_argument('--method',choices=['probability','logit'],default='probability');steering(q);device(q)
    q=sub.add_parser('generate');q.add_argument('--model',required=True);q.add_argument('--prompt',required=True);q.add_argument('--max-tokens',type=int,default=32);steering(q);device(q)
    q=sub.add_parser('infer-file');q.add_argument('--model',required=True);q.add_argument('--request',required=True);q.add_argument('--output',required=True);device(q)
    q=sub.add_parser('infer-peers');q.add_argument('--model',required=True);q.add_argument('--output',required=True);q.add_argument('--transport',choices=['binary','json'],default='binary');q.add_argument('--timeout',type=float,default=10.);q.add_argument('--parent-pid',type=int);device(q)
    q=sub.add_parser('serve');q.add_argument('--transport',choices=['binary','json'],default='binary');q.add_argument('--model',required=True);q.add_argument('--role',choices=['context','worker','decoder'],required=True);q.add_argument('--worker',type=int,default=0);q.add_argument('--workers',nargs='*',default=[]);q.add_argument('--decoder');q.add_argument('--host',default='127.0.0.1');q.add_argument('--port',type=int,required=True);q.add_argument('--ca',required=True);q.add_argument('--cert',required=True);q.add_argument('--key',required=True);q.add_argument('--allow-client',nargs='+',required=True);q.add_argument('--timeout',type=float,default=10.);q.add_argument('--require-hybrid',action='store_true');q.add_argument('--basis');device(q)
    q=sub.add_parser('request');q.add_argument('--transport',choices=['binary','json'],default='binary');q.add_argument('--url',required=True);q.add_argument('--version',required=True);q.add_argument('--ca',required=True);q.add_argument('--cert',required=True);q.add_argument('--key',required=True);q.add_argument('--prompt',required=True);q.add_argument('--max-tokens',type=int,default=32);q.add_argument('--workers',nargs='+',type=int);q.add_argument('--method',choices=['probability','logit','ranked'],default='probability');q.add_argument('--strength',type=float,default=0);q.add_argument('--budget',type=float,default=.2);q.add_argument('--output');q.add_argument('--require-hybrid',action='store_true')
    for name in ('ipfs-publish','ipfs-fetch'):
        q=sub.add_parser(name);q.add_argument('--ipfs-bin',default='ipfs');q.add_argument('--role',choices=['all','context','worker','decoder'],default='all');q.add_argument('--worker',type=int,default=0)
        if name=='ipfs-publish':q.add_argument('--model',required=True)
        else:
            q.add_argument('--cid',required=True);q.add_argument('--output',required=True);q.add_argument('--expected-version',required=True);q.add_argument('--max-file-bytes',type=int,default=8*1024**3)
    a=p.parse_args()
    if a.command=='init':
        import torch
        from pathlib import Path
        if Path(a.output).exists():raise ValueError('init output must be a new directory')
        from .model import Config,Rogue
        from .artifacts import export_model
        torch.manual_seed(a.seed);m=Rogue(Config.load(a.config));print(json.dumps(m.parameter_counts()));print(export_model(m,a.output))
    elif a.command=='prepare':
        from .data import prepare
        prepare(a)
    elif a.command=='train':
        if min(a.steps,a.seq,a.batch,a.accum,a.save_every)<1:p.error('positive steps, seq, batch, accum, save-every required')
        from .train import train
        train(a)
    elif a.command=='merge':
        from .train import merge
        merge(a)
    elif a.command=='calibrate':
        from .steering import calibrate
        calibrate(a)
    elif a.command in ('generate','evaluate'):
        from .evaluate import generate_local,evaluate
        (generate_local if a.command=='generate' else evaluate)(a)
    elif a.command=='infer-file':
        from .inference import run_request
        run_request(a)
    elif a.command=='infer-peers':
        from .peer_inference import run_peers
        run_peers(a)
    elif a.command=='serve':
        from .service import serve
        serve(a)
    elif a.command in ('ipfs-publish','ipfs-fetch'):
        from .ipfs import publish,fetch
        if a.command=='ipfs-publish':result=publish(a.model,a.role,a.worker,a.ipfs_bin)
        else:result=fetch(a.cid,a.output,a.expected_version,a.role,a.worker,a.ipfs_bin,a.max_file_bytes)
        print(json.dumps(result,indent=2))
    elif a.command=='request':
        from .transport import RPC,tls_context,envelope
        from pathlib import Path
        fields={'prompt':a.prompt,'max_tokens':a.max_tokens,'method':a.method,'strength':a.strength,'budget':a.budget}
        if a.workers is not None:fields['workers']=a.workers
        rpc=RPC(a.url,tls_context(a.ca,a.cert,a.key,hybrid=a.require_hybrid),timeout=600,mode=a.transport)
        try:r=rpc.call('/generate',envelope(a.version,**fields))
        finally:rpc.close()
        text=json.dumps(r,indent=2)
        if a.output:Path(a.output).write_text(text)
        print(text)

if __name__=='__main__':main()
