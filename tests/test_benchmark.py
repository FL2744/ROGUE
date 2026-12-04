import importlib.util
from pathlib import Path
import pytest
spec=importlib.util.spec_from_file_location('benchmark',Path(__file__).resolve().parents[1]/'scripts/benchmark_arc.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

def test_benchmark_uses_total_tokens_over_total_time():
    records=[{'step':i,'loss':2.,'seconds':s,'tokens':256,'peak_gpu_bytes':100} for i,s in enumerate([9.,1.,3.],1)]
    result=module.summarize(records,skip=1)
    assert result['input_tokens_per_second']==128
    assert result['measured_steps']==2
    assert module.summarize(records,skip=1,extra_skip=[2])['measured_steps']==1
    records[-1]['loss']=float('nan')
    with pytest.raises(ValueError):module.summarize(records,skip=1)
