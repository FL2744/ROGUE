import json
from types import SimpleNamespace
import pytest
import torch
from rogue.inference import prompt_for,run_request
from rogue.model import Config,Rogue
from rogue.artifacts import export_model

def test_chat_format():
    assert prompt_for({'mode':'chat','system':'Brief','messages':[{'role':'user','content':'Hello'}]})=='System: Brief\n\nUser: Hello\n\nAssistant:'
    assert prompt_for({'mode':'completion','prompt':'abc'})=='abc'
    with pytest.raises(ValueError):prompt_for({'mode':'chat','messages':[{'role':'assistant','content':'bad'}]})

def test_request_results_and_context_error(tmp_path):
    torch.manual_seed(42);model=tmp_path/'model';export_model(Rogue(Config.load('configs/tiny.json')),model)
    request=tmp_path/'request.json'
    def run(payload,name):
        request.write_text(json.dumps(payload));output=tmp_path/name
        args=SimpleNamespace(model=str(model),request=str(request),output=str(output),device='cpu',threads=1)
        return args,output
    payload={'id':'test','mode':'completion','prompt':'Hi','max_tokens':2,'temperature':.7,'top_p':.9,'seed':42}
    a,o=run(payload,'one.json');run_request(a);first=json.loads(o.read_text());assert first['status']=='complete' and first['request_id']=='test'
    a,o=run(payload,'two.json');run_request(a);assert json.loads(o.read_text())['token_ids']==first['token_ids']
    a,o=run({**payload,'prompt':'x'*1000},'fail.json')
    with pytest.raises(ValueError,match='context'):run_request(a)
    assert json.loads(o.read_text())['status']=='failed'
    with pytest.raises(ValueError,match='already exists'):run_request(a)
