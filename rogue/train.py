import json,math,os,signal,time
from dataclasses import asdict
from pathlib import Path
from contextlib import nullcontext
import torch
from torch.nn import functional as F
from .model import Config,Rogue
from .data import TokenStream
from .artifacts import export_model,load_model,sha256

def train(args):
    torch.manual_seed(args.seed);torch.set_num_threads(args.threads)
    c=Config.load(args.config);device=torch.device(args.device)
    model=load_model(args.init,args.device) if args.init else Rogue(c).to(device)
    if model.config!=c:raise ValueError('init config mismatch')
    if args.branch is not None:
        if not args.init:raise ValueError('independent training requires --init warmup export')
        if not 0<=args.branch<c.branches:raise ValueError('branch index out of range')
        model.requires_grad_(False);model.workers[args.branch].requires_grad_(True)
    model.train();params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=args.lr,betas=(.9,.95),weight_decay=.1)
    stream=TokenStream(args.data,args.seq,args.batch,args.seed)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    identity={'config':asdict(c),'data_sha256':sha256(args.data),'branch':args.branch,'seq':args.seq,'batch':args.batch,'accum':args.accum,'seed':args.seed,'steps':args.steps,'lr':args.lr,'bf16':args.bf16,'init_version':json.loads((Path(args.init)/'manifest.json').read_text())['version'] if args.init else None}
    start=0
    if args.resume:
        state=torch.load(args.resume,map_location=device,weights_only=True)
        if state['identity']!=identity:raise ValueError('resume configuration/data mismatch')
        model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);start=state['step'];torch.set_rng_state(state['rng'].cpu())
        if device.type=='cuda' and state.get('cuda_rng') is not None:torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda_rng']])
    elif (out/'latest.pt').exists():raise ValueError('output already has a checkpoint; use --resume or a new output')
    stop=[False]
    def request_stop(*_):stop[0]=True
    for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGUSR1):signal.signal(sig,request_stop)
    def save(step):
        tmp=out/'latest.pt.tmp';torch.save({'format':1,'identity':identity,'model':model.state_dict(),'optimizer':opt.state_dict(),'step':step,'rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if device.type=='cuda' else None},tmp);os.replace(tmp,out/'latest.pt')
        (out/'progress.json').write_text(json.dumps({'step':step,'target_steps':args.steps,'tokens':step*args.seq*args.batch*args.accum,'branch':args.branch}))
    branches=list(range(c.branches)) if args.branch is None else [args.branch]
    began=time.monotonic()
    with open(out/'metrics.jsonl','a') as log:
        for step in range(start,args.steps):
            t=time.monotonic();opt.zero_grad(set_to_none=True);loss_value=0.
            for micro in range(args.accum):
                x,y=stream.get(step*args.accum+micro);x=x.to(device);y=y.to(device)
                amp=torch.autocast('cuda',dtype=torch.bfloat16) if args.bf16 and device.type=='cuda' else nullcontext()
                with amp:
                    with torch.no_grad() if args.branch is not None else nullcontext():h,_=model.context(x)
                    for j,i in enumerate(branches):
                        logits=model.decoder(model.workers[i](h));loss=F.cross_entropy(logits.float().reshape(-1,c.vocab_size),y.flatten())/(len(branches)*args.accum)
                        loss_value+=float(loss.detach());loss.backward(retain_graph=args.branch is None and j<len(branches)-1)
                        del logits,loss
            torch.nn.utils.clip_grad_norm_(params,1.)
            lr=args.lr*min(1.,(step+1)/max(1,min(100,args.steps//10)))*(.1+.9*.5*(1+math.cos(math.pi*step/args.steps)))
            for group in opt.param_groups:group['lr']=lr
            opt.step()
            if device.type=='cuda':torch.cuda.synchronize()
            seconds=time.monotonic()-t;tokens=args.seq*args.batch*args.accum
            record={'step':step+1,'loss':loss_value,'lr':lr,'tokens':tokens,'tokens_per_second':tokens/seconds,'seconds':seconds,'branch':args.branch,'elapsed':time.monotonic()-began,'peak_gpu_bytes':torch.cuda.max_memory_allocated() if device.type=='cuda' else None}
            log.write(json.dumps(record)+'\n');log.flush();print(json.dumps(record),flush=True)
            if (step+1)%args.save_every==0 or stop[0] or step+1==args.steps:save(step+1)
            if stop[0]:break
    export_model(model,out/'export')

def merge(args):
    if Path(args.output).exists():raise ValueError('merge output must be a new directory')
    base=load_model(args.base);base_manifest=json.loads((Path(args.base)/'manifest.json').read_text());seen=set()
    for spec in args.workers:
        index,path=spec.split('=',1);i=int(index)
        if i in seen or not 0<=i<base.config.branches:raise ValueError('invalid or duplicate worker')
        worker=load_model(path)
        if worker.config!=base.config:raise ValueError('worker config mismatch')
        for name,module in [('context',base.context),('decoder',base.decoder)]:
            other=getattr(worker,name).state_dict()
            if any(not torch.equal(v,other[k]) for k,v in module.state_dict().items()):raise ValueError('shared components changed; cannot merge')
        base.workers[i].load_state_dict(worker.workers[i].state_dict());seen.add(i)
    print(export_model(base,args.output))
