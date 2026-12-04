import json, math
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from rogue import evaluate as module

class Model:
    config=SimpleNamespace(branches=2,vocab_size=2)
    workers=[lambda h: torch.tensor([[[.9,.1],[.4,.6]]]).log(),
             lambda h: torch.tensor([[[.2,.8],[.8,.2]]]).log()]
    def eval(self): return self
    def context(self,x): return x,None
    def decoder(self,z): return z

def test_accuracy_uses_ensemble_argmax_and_shifted_targets(tmp_path,monkeypatch):
    # Shifted labels are [0,1]; worker 0 gets both right, worker 1 neither.
    # Probability averaging predicts [0,0], giving exactly one correct token.
    data=tmp_path/'validation.bin';np.array([1,0,1],dtype='<u2').tofile(data)
    monkeypatch.setattr(module,'load_model',lambda *a:Model())
    monkeypatch.setattr(module,'verify',lambda *a:{'version':'fixture'})
    args=SimpleNamespace(threads=1,model='fixture',device='cpu',data=str(data),seq=2,batches=1,basis=None,strength=0.,budget=.2,method='probability',output=str(tmp_path/'result.json'))
    module.evaluate(args)
    result=json.loads((tmp_path/'result.json').read_text())
    rows=result['results']
    assert [r['correct_tokens'] for r in rows]==[2,0,1]
    assert [r['next_token_accuracy'] for r in rows]==[1.,0.,.5]
    assert all(r['tokens']==2 for r in rows)
    assert rows[-1]['nll']==pytest.approx(-math.log(.55*.4)/2)
    assert rows[-1]['perplexity']==pytest.approx(1/math.sqrt(.55*.4))
    args.batches=2
    with pytest.raises(ValueError,match='repeat'):module.evaluate(args)
    args.batches=0
    with pytest.raises(ValueError,match='positive'):module.evaluate(args)
