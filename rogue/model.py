"""Causal SDPA context, independently replaceable SwiGLU workers, shared head.

The backbone owns all sequence state. Workers are stateless positionwise residual
FFNs; no worker output feeds hidden state back into the backbone.
"""
from dataclasses import dataclass, asdict
import json
import torch
from torch import nn
from torch.nn import functional as F

@dataclass
class Config:
    vocab_size: int = 50257
    width: int = 512
    layers: int = 6
    heads: int = 8
    context_ffn: int = 1536
    worker_ffn: int = 2048
    worker_layers: int = 3
    branches: int = 4
    max_seq: int = 1024
    tokenizer: str = "openai-community/gpt2"
    tokenizer_revision: str = "607a30d783dfa663caf39e06633721c8d4cfcd7e"

    def __post_init__(self):
        for k in ('vocab_size','width','layers','heads','context_ffn','worker_ffn','worker_layers','branches','max_seq'):
            if getattr(self,k) < 1: raise ValueError(f'{k} must be positive')
        if self.width % self.heads: raise ValueError('width must be divisible by heads')

    @classmethod
    def load(cls, path):
        with open(path) as f: return cls(**json.load(f))
    def save(self,path):
        with open(path,'w') as f: json.dump(asdict(self),f,indent=2)

class SwiGLU(nn.Module):
    def __init__(self,d,h):
        super().__init__(); self.gate=nn.Linear(d,h,bias=False);self.up=nn.Linear(d,h,bias=False);self.down=nn.Linear(h,d,bias=False)
    def forward(self,x): return self.down(F.silu(self.gate(x))*self.up(x))

class Attention(nn.Module):
    def __init__(self,c):
        super().__init__();self.heads=c.heads; self.qkv=nn.Linear(c.width,3*c.width,bias=False);self.out=nn.Linear(c.width,c.width,bias=False)
    def forward(self,x,cache=None):
        b,t,d=x.shape
        q,k,v=self.qkv(x).view(b,t,3,self.heads,d//self.heads).permute(2,0,3,1,4).unbind(0)
        past=0 if cache is None else cache[0].shape[-2]
        if cache is not None: k=torch.cat((cache[0],k),dim=-2);v=torch.cat((cache[1],v),dim=-2)
        # Explicit offset mask is necessary for cached, non-square attention.
        if past:
            mask=torch.arange(k.shape[-2],device=x.device)[None,:] <= (past+torch.arange(t,device=x.device))[:,None]
            y=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,dropout_p=0.0)
        else: y=F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=0.0)
        return self.out(y.transpose(1,2).reshape(b,t,d)),(k,v)

class ContextBlock(nn.Module):
    def __init__(self,c):
        super().__init__();self.n1=nn.RMSNorm(c.width);self.attn=Attention(c);self.n2=nn.RMSNorm(c.width);self.ffn=SwiGLU(c.width,c.context_ffn)
    def forward(self,x,cache=None):
        a,kv=self.attn(self.n1(x),cache);x=x+a;return x+self.ffn(self.n2(x)),kv

class Context(nn.Module):
    def __init__(self,c):
        super().__init__();self.c=c;self.embedding=nn.Embedding(c.vocab_size,c.width);self.position=nn.Embedding(c.max_seq,c.width);self.blocks=nn.ModuleList([ContextBlock(c) for _ in range(c.layers)])
    def forward(self,ids,cache=None):
        offset=0 if cache is None else cache[0][0].shape[-2]
        if offset+ids.shape[1]>self.c.max_seq: raise ValueError('context window exhausted; start a new session')
        x=self.embedding(ids)+self.position(torch.arange(offset,offset+ids.shape[1],device=ids.device));new=[]
        for i,block in enumerate(self.blocks): x,kv=block(x,None if cache is None else cache[i]);new.append(kv)
        return x,new

class Worker(nn.Module):
    def __init__(self,c):
        super().__init__();self.layers=nn.ModuleList([nn.ModuleDict({'norm':nn.RMSNorm(c.width),'ffn':SwiGLU(c.width,c.worker_ffn)}) for _ in range(c.worker_layers)])
    def forward(self,x):
        for layer in self.layers: x=x+layer['ffn'](layer['norm'](x))
        return x

class Decoder(nn.Module):
    def __init__(self,c,weight=None):
        super().__init__();self.norm=nn.RMSNorm(c.width);self.head=nn.Linear(c.width,c.vocab_size,bias=False)
        if weight is not None:self.head.weight=weight
    def forward(self,x):return self.head(self.norm(x))

def aggregate(logits,method='probability'):
    if not logits: raise ValueError('no responding workers')
    if method=='probability':
        return torch.stack([x.float().log_softmax(-1) for x in logits]).logsumexp(0)-torch.log(torch.tensor(float(len(logits)),device=logits[0].device))
    if method=='logit':return torch.stack([x.float() for x in logits]).mean(0).log_softmax(-1)
    raise ValueError('unknown aggregation method')

def instant_runoff(logits,candidates=32):
    """Bounded candidate-set ablation, deterministic ties; not full-vocabulary RCV."""
    scores=torch.stack([x.float().reshape(-1) for x in logits]);pool=set(scores.topk(min(candidates,scores.shape[-1]),dim=-1).indices.flatten().tolist())
    rankings=[sorted(pool,key=lambda i:(-float(row[i]),i)) for row in scores]
    while len(pool)>1:
        votes={i:0 for i in pool}
        for ranking in rankings:votes[next(i for i in ranking if i in pool)]+=1
        winner=min(pool,key=lambda i:(-votes[i],i))
        if votes[winner]>len(rankings)/2:return winner
        pool.remove(max(pool,key=lambda i:(-votes[i],i)))
    return next(iter(pool))

class Rogue(nn.Module):
    def __init__(self,c):
        super().__init__();self.config=c;self.context=Context(c);self.workers=nn.ModuleList([Worker(c) for _ in range(c.branches)]);self.decoder=Decoder(c,self.context.embedding.weight)
        self.apply(self._init)
    @staticmethod
    def _init(m):
        if isinstance(m,(nn.Linear,nn.Embedding)):nn.init.normal_(m.weight,std=.02)
    def forward(self,ids,branches=None):
        h,_=self.context(ids);return [self.decoder(self.workers[i](h)) for i in (range(self.config.branches) if branches is None else branches)]
    def parameter_counts(self):
        return {'unique_total':sum(p.numel() for p in self.parameters()),'context':sum(p.numel() for p in self.context.parameters()),'each_worker':sum(p.numel() for p in self.workers[0].parameters()),'decoder_including_tied_embedding':sum(p.numel() for p in self.decoder.parameters())}
