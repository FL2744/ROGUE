"""Matched-pair CAA at worker outputs, before the shared decoder RMSNorm.

Inspired by AFFECTOR-ARC's mean differences and RMS displacement cap; this is a
fresh implementation at a different injection site, not its emotion atlas.
"""
import json,math
from pathlib import Path
import torch
from .artifacts import load_model,verify,sha256
from .tokenizer import load_tokenizer

@torch.inference_mode()
def calibrate(args):
    model=load_model(args.model,args.device).eval();tok=load_tokenizer(model.config);pairs=json.loads(Path(args.pairs).read_text())
    if not isinstance(pairs,list) or not pairs:raise ValueError('provide a nonempty list of {positive, negative} pairs')
    vectors=[]
    for i,w in enumerate(model.workers):
        differences=[]
        for pair in pairs:
            states=[]
            for label in ('positive','negative'):
                ids=tok.encode(pair[label],add_special_tokens=False)
                if not ids or len(ids)>model.config.max_seq:raise ValueError('calibration prompt empty or too long')
                h,_=model.context(torch.tensor([ids],device=args.device));states.append(w(h[:,-1:])[0,0].float())
            differences.append(states[0]-states[1])
        v=torch.stack(differences).mean(0);rms=v.square().mean().sqrt()
        if rms<1e-8:raise ValueError('zero contrastive direction')
        vectors.append((v/rms).cpu().tolist())
    out={'format':1,'site':'worker_output_pre_decoder_norm','model_version':verify(args.model)['version'],'width':model.config.width,'vectors':vectors,'pairs_sha256':sha256(args.pairs),'pair_count':len(pairs),'normalization':'unit_rms','pooling':'last_token'}
    Path(args.output).parent.mkdir(parents=True,exist_ok=True);Path(args.output).write_text(json.dumps(out,indent=2));print(args.output)

class Steering:
    def __init__(self,basis,version,width,branches):
        self.basis=json.loads(Path(basis).read_text());self.digest=sha256(basis)
        if self.basis.get('model_version')!=version or self.basis.get('site')!='worker_output_pre_decoder_norm':raise ValueError('steering basis incompatible with model/site')
        self.vectors=torch.tensor(self.basis['vectors'],dtype=torch.float32)
        if self.vectors.shape!=(branches,width) or not torch.isfinite(self.vectors).all():raise ValueError('invalid basis shape/values')
    def apply(self,h,worker,strength=0.,budget=.2):
        if not math.isfinite(strength) or not math.isfinite(budget) or not 0<=budget<=2 or abs(strength)>10:raise ValueError('invalid steering controls')
        if strength==0 or budget==0:return h,0.
        rms=h.float().square().mean(-1,keepdim=True).sqrt();v=self.vectors[worker].to(h.device)
        delta=v*rms*strength;drms=delta.square().mean(-1,keepdim=True).sqrt().clamp_min(1e-12)
        delta=delta*torch.clamp(budget*rms/drms,max=1)
        return h+delta.to(h.dtype),float(delta.square().mean().sqrt())
