import json
import pytest
import torch
from rogue.model import Config,Rogue,aggregate,instant_runoff
from rogue.artifacts import export_model,load_model,verify
from rogue.data import route
from rogue.steering import Steering

def config():return Config(vocab_size=32,width=16,layers=2,heads=4,context_ffn=32,worker_ffn=32,worker_layers=1,max_seq=32)

def test_cache_and_causality():
    torch.manual_seed(1);m=Rogue(config()).eval();x=torch.randint(0,32,(1,8));full,_=m.context(x)
    cache=None;parts=[]
    for t in range(8):h,cache=m.context(x[:,t:t+1],cache);parts.append(h)
    torch.testing.assert_close(full,torch.cat(parts,1),atol=1e-5,rtol=1e-5)
    changed=x.clone();changed[:,-1]=0;other,_=m.context(changed);torch.testing.assert_close(full[:,:-1],other[:,:-1])

def test_average_not_average_logits():
    a=torch.tensor([[10.,0.,0.]]);b=torch.tensor([[0.,2.,0.]])
    p=aggregate([a,b]).exp();torch.testing.assert_close(p,(a.softmax(-1)+b.softmax(-1))/2)
    assert not torch.allclose(p,aggregate([a,b],'logit').exp())
    torch.testing.assert_close(aggregate([a]).exp(),a.softmax(-1))
    with pytest.raises(ValueError):aggregate([])

def test_export_roundtrip_and_integrity(tmp_path):
    m=Rogue(config());export_model(m,tmp_path);n=load_model(tmp_path)
    for k,v in m.state_dict().items():torch.testing.assert_close(v,n.state_dict()[k])
    with open(tmp_path/'worker-0.safetensors','ab') as f:f.write(b'x')
    with pytest.raises(ValueError):verify(tmp_path)

def test_branch_freeze():
    m=Rogue(config());m.requires_grad_(False);m.workers[2].requires_grad_(True)
    m(torch.randint(0,32,(1,4)),[2])[0].sum().backward()
    assert all(p.grad is None for p in m.context.parameters())
    assert all(p.grad is None for p in m.workers[0].parameters())
    assert any(p.grad is not None for p in m.workers[2].parameters())

def test_splits_and_duplicates():
    for i in range(2000):
        text=f'document {i}';r=route(text)
        assert r==route(text) and len(r)==1
        assert not ('validation' in r and len(r)>1)
    assert set(route(str(i))[0] for i in range(2000))=={'validation','warmup','branch-0','branch-1','branch-2','branch-3'}

def test_steering_identity_zero_and_budget(tmp_path):
    c=config();p=tmp_path/'basis.json';p.write_text(json.dumps({'model_version':'v','site':'worker_output_pre_decoder_norm','vectors':[[1.]*c.width]*4}))
    s=Steering(p,'v',c.width,4);h=torch.randn(2,3,c.width)
    z,d=s.apply(h,0,0);assert z is h and d==0
    z,_=s.apply(h,1,3,.1);delta=(z-h).square().mean(-1).sqrt();bound=h.square().mean(-1).sqrt()*.1
    assert torch.all(delta<=bound+1e-6)
    negative,_=s.apply(h,1,-3,.1);torch.testing.assert_close(z-h,h-negative)
    with pytest.raises(ValueError):Steering(p,'wrong',c.width,4)

def test_ranked_ties():
    assert instant_runoff([torch.tensor([3.,2.,1.]),torch.tensor([1.,3.,2.]),torch.tensor([3.,1.,2.])])==0


def test_component_deploys_without_other_weights(tmp_path):
    from rogue.artifacts import load_component
    import shutil
    m=Rogue(config());export_model(m,tmp_path/'all')
    node=tmp_path/'node';node.mkdir()
    for name in ['manifest.json','config.json','worker-2.safetensors']:shutil.copy(tmp_path/'all'/name,node/name)
    worker,c,version=load_component(node,'worker',2)
    for key,value in m.workers[2].state_dict().items():torch.testing.assert_close(value,worker.state_dict()[key])
