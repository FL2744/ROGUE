"""Explicit component exports; network peers never deserialize pickle."""
import hashlib,json,os
from pathlib import Path
import torch
from safetensors.torch import save_file,load_file
from .model import Config,Rogue,Context,Worker,Decoder

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def export_model(model,path):
    path=Path(path);path.mkdir(parents=True,exist_ok=True);model.config.save(path/'config.json')
    modules={'context':model.context,'decoder':model.decoder,**{f'worker-{i}':w for i,w in enumerate(model.workers)}}
    for name,module in modules.items():save_file({k:v.detach().cpu().contiguous().clone() for k,v in module.state_dict().items()},str(path/f'{name}.safetensors'))
    hashes={p.name:sha256(p) for p in sorted(path.glob('*.safetensors'))};hashes['config.json']=sha256(path/'config.json')
    version=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    (path/'manifest.json').write_text(json.dumps({'format':1,'version':version,'files':hashes,'parameters':model.parameter_counts()},indent=2))
    return version

def verify(path, components=None):
    path=Path(path);m=json.loads((path/'manifest.json').read_text())
    for name,digest in m['files'].items():
        if components is not None and name not in components:continue
        if Path(name).name!=name or sha256(path/name)!=digest:raise ValueError(f'artifact hash mismatch: {name}')
    if hashlib.sha256(json.dumps(m['files'],sort_keys=True).encode()).hexdigest()!=m['version']:raise ValueError('manifest version mismatch')
    return m

def load_model(path,device='cpu'):
    path=Path(path);verify(path);m=Rogue(Config.load(path/'config.json'))
    m.context.load_state_dict(load_file(str(path/'context.safetensors')))
    # Tied weights must agree; loading a conflicting head would silently change context.
    d=load_file(str(path/'decoder.safetensors'))
    if not torch.equal(d['head.weight'],m.context.embedding.weight):raise ValueError('head/embedding mismatch')
    m.decoder.load_state_dict(d)
    for i,w in enumerate(m.workers):w.load_state_dict(load_file(str(path/f'worker-{i}.safetensors')))
    return m.to(device)

def load_component(path,role,index=0,device='cpu'):
    path=Path(path);name=f'worker-{index}' if role=='worker' else role
    manifest=verify(path,{'config.json',name+'.safetensors'});c=Config.load(path/'config.json')
    module={'context':Context,'worker':Worker,'decoder':Decoder}[role](c)
    name=f'worker-{index}' if role=='worker' else role
    module.load_state_dict(load_file(str(path/f'{name}.safetensors')))
    return module.to(device).eval(),c,manifest['version']
