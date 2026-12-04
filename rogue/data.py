"""Streaming document-level routing into reproducible uint16 token files."""
import hashlib,json,os
from pathlib import Path
import numpy as np
from .model import Config
from .tokenizer import load_tokenizer
from .artifacts import sha256

def route(text,seed=42,validation=.01,warmup=.10,overlap=0.,branches=4):
    digest=hashlib.sha256((str(seed)+'\0'+text).encode()).digest()
    u=int.from_bytes(digest[:8],'big')/2**64
    if u<validation:return ['validation']
    u=(u-validation)/(1-validation)
    if u<warmup:return ['warmup']
    if int.from_bytes(digest[8:16],'big')/2**64 < overlap:return [f'branch-{i}' for i in range(branches)]
    return [f'branch-{int.from_bytes(digest[16:24],"big")%branches}']

def documents(args):
    if args.input:
        for path in sorted(Path(args.input).glob('*.jsonl')) if Path(args.input).is_dir() else [Path(args.input)]:
            with open(path) as f:
                for line in f:
                    obj=json.loads(line);yield obj[args.text_column]
    else:
        from datasets import load_dataset
        if not args.revision:raise ValueError('pin --revision to a dataset commit before preparing FineWeb')
        ds=load_dataset('HuggingFaceFW/fineweb',name='sample-10BT',split='train',streaming=True,revision=args.revision)
        for row in ds:yield row[args.text_column]

def prepare(args):
    if not (0<args.validation<1 and 0<args.warmup<1 and 0<=args.overlap<=1):raise ValueError('invalid split fractions')
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False);c=Config.load(args.config)
    if c.vocab_size>65536:raise ValueError('uint16 preparation supports at most 65536 tokens')
    tok=load_tokenizer(c);names=['validation','warmup']+[f'branch-{i}' for i in range(c.branches)]
    handles={n:open(out/(n+'.bin'),'wb') for n in names};counts={n:0 for n in names};docs={n:0 for n in names};total=0
    try:
        for text in documents(args):
            if not isinstance(text,str) or not text.strip():continue
            ids=tok.encode(text,add_special_tokens=False)+[tok.eos_token_id]
            if min(ids)<0 or max(ids)>=c.vocab_size:raise ValueError('tokenizer/config mismatch')
            if args.max_tokens and total+len(ids)>args.max_tokens:break
            total+=len(ids)
            for name in route(text,args.seed,args.validation,args.warmup,args.overlap,c.branches):
                handles[name].write(np.asarray(ids,dtype='<u2').tobytes());counts[name]+=len(ids);docs[name]+=1
    finally:
        for f in handles.values():f.close()
    m={'format':1,'dtype':'<u2','seed':args.seed,'validation_fraction':args.validation,'warmup_fraction':args.warmup,'overlap_fraction':args.overlap,'source':args.input or 'HuggingFaceFW/fineweb:sample-10BT','source_revision':args.revision,'tokenizer':c.tokenizer,'tokenizer_revision':c.tokenizer_revision,'unique_source_tokens_processed':total,'tokens':counts,'documents':docs,'sha256':{n:sha256(out/(n+'.bin')) for n in names}}
    (out/'manifest.json').write_text(json.dumps(m,indent=2));print(json.dumps(m,indent=2))

class TokenStream:
    def __init__(self,path,seq,batch,seed=42):
        self.data=np.memmap(path,dtype='<u2',mode='r');self.seq=seq;self.batch=batch;self.blocks=(len(self.data)-1)//seq
        if self.blocks<batch:raise ValueError('token file too small for one batch')
        self.seed=seed
    def get(self,step):
        # Affine permutation per epoch: O(1) state, no giant index array.
        import math,torch
        a=2*self.seed+1
        while math.gcd(a,self.blocks)!=1:a+=2
        starts=[((a*(step*self.batch+i)+self.seed)%self.blocks)*self.seq for i in range(self.batch)]
        x=torch.from_numpy(np.stack([self.data[s:s+self.seq].astype(np.int64) for s in starts]));y=torch.from_numpy(np.stack([self.data[s+1:s+self.seq+1].astype(np.int64) for s in starts]))
        return x,y
