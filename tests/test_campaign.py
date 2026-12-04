import importlib.util
from pathlib import Path
import pytest
spec=importlib.util.spec_from_file_location('campaign',Path(__file__).resolve().parents[1]/'scripts/full_pretrain.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
def test_full_plan_counts_and_small_corpus_guard():
    m={'unique_source_tokens_processed':10_000_000_000,'tokens':{'warmup':990_000_000,**{f'branch-{i}':2_227_500_000 for i in range(4)}}}
    phases=module.build_plan(m)
    assert len(phases)==5
    for phase in phases:
        assert phase['steps']*32768==phase['tokens_trained']
        assert 0<phase['tokens_omitted']<=32768
    m['unique_source_tokens_processed']=10_000_000
    with pytest.raises(ValueError,match='full FineWeb'):module.build_plan(m)
