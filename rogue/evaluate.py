import itertools,json,time
from pathlib import Path
import torch
from torch.nn import functional as F
from .artifacts import load_model,verify
from .data import TokenStream
from .model import aggregate
from .steering import Steering
from .tokenizer import load_tokenizer

@torch.inference_mode()
def evaluate(args):
    torch.set_num_threads(args.threads);m=load_model(args.model,args.device).eval();stream=TokenStream(args.data,args.seq,1)
    subsets=[list(x) for n in range(1,m.config.branches+1) for x in itertools.combinations(range(m.config.branches),n)]
    basis=Steering(args.basis,verify(args.model)['version'],m.config.width,m.config.branches) if args.basis else None
    if args.strength and not basis:raise ValueError('--strength requires --basis')
    results=[]
    for subset in subsets:
        total=0.;count=0;t=time.monotonic()
        for step in range(args.batches):
            x,y=stream.get(step);h,_=m.context(x.to(args.device));logits=[]
            for i in subset:
                z=m.workers[i](h)
                if basis:z,_=basis.apply(z,i,args.strength,args.budget)
                logits.append(m.decoder(z))
            lp=aggregate(logits,args.method);total+=float(F.nll_loss(lp.reshape(-1,m.config.vocab_size),y.to(args.device).flatten(),reduction='sum'));count+=y.numel()
        results.append({'workers':subset,'nll':total/count,'tokens':count,'seconds':time.monotonic()-t})
    report={'model_version':verify(args.model)['version'],'method':args.method,'strength':args.strength,'budget':args.budget,'basis_sha256':basis.digest if basis else None,'results':results}
    Path(args.output).parent.mkdir(parents=True,exist_ok=True);Path(args.output).write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

@torch.inference_mode()
def generate_local(args):
    m=load_model(args.model,args.device).eval();tok=load_tokenizer(m.config);ids=tok.encode(args.prompt,add_special_tokens=False);new=[];cache=None
    if not ids or len(ids)+args.max_tokens>m.config.max_seq:raise ValueError('prompt + generation exceeds context')
    basis=Steering(args.basis,verify(args.model)['version'],m.config.width,m.config.branches) if args.basis else None
    if args.strength and not basis:raise ValueError('--strength requires --basis')
    for _ in range(args.max_tokens):
        h,cache=m.context(torch.tensor([ids if cache is None else [ids[-1]]],device=args.device),cache);logits=[]
        for i,w in enumerate(m.workers):
            z=w(h[:,-1:]);z=basis.apply(z,i,args.strength,args.budget)[0] if basis else z;logits.append(m.decoder(z))
        token=int(aggregate(logits)[0,-1].argmax());new.append(token);ids.append(token)
        if token==tok.eos_token_id:break
    print(json.dumps({'text':tok.decode(new),'token_ids':new,'strength':args.strength,'basis_sha256':basis.digest if basis else None}))
