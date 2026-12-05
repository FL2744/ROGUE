import os,shutil,subprocess,json
from pathlib import Path
import pytest,torch
from rogue.model import Config,Rogue
from rogue.artifacts import export_model,load_component
from rogue.ipfs import publish,fetch

@pytest.fixture
def kubo(tmp_path,monkeypatch):
    binary=os.environ.get('ROGUE_TEST_IPFS') or shutil.which('ipfs')
    if not binary:pytest.skip('Kubo is optional; set ROGUE_TEST_IPFS for offline integration tests')
    monkeypatch.setenv('IPFS_PATH',str(tmp_path/'ipfs-repo'))
    subprocess.run([binary,'init','--profile=test'],check=True,capture_output=True)
    return binary

def test_offline_ipfs_component_roundtrip_and_rejections(tmp_path,kubo):
    source=tmp_path/'model';torch.manual_seed(4);model=Rogue(Config.load('configs/tiny.json'))
    version=export_model(model,source)
    (source/'secret.key').write_text('must not be published')
    receipt=publish(source,'worker',2,kubo)
    dest=tmp_path/'fetched';fetch(receipt['cid'],dest,version,'worker',2,kubo)
    assert sorted(x.name for x in dest.iterdir())==['config.json','manifest.json','worker-2.safetensors']
    module,_,v=load_component(dest,'worker',2)
    for key,value in model.workers[2].state_dict().items():assert torch.equal(value,module.state_dict()[key])
    assert v==version
    with pytest.raises(ValueError,match='new directory'):fetch(receipt['cid'],dest,version,'worker',2,kubo)
    with pytest.raises(ValueError,match='unexpected model'):fetch(receipt['cid'],tmp_path/'wrong','0'*64,'worker',2,kubo)
    assert not (tmp_path/'wrong').exists()
    with pytest.raises(ValueError,match='size limit'):fetch(receipt['cid'],tmp_path/'small',version,'worker',2,kubo,1)
    assert not (tmp_path/'small').exists()
    # A valid CID does not replace application-level artifact hash checking.
    (source/'worker-2.safetensors').write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='hash mismatch'):publish(source,'worker',2,kubo)
    badcid=subprocess.check_output([kubo,'add','-r','-Q','--cid-version=1',str(source)],text=True).strip()
    with pytest.raises(ValueError,match='hash mismatch'):fetch(badcid,tmp_path/'corrupt',version,'worker',2,kubo)
    assert not (tmp_path/'corrupt').exists()

def test_ipfs_input_validation(tmp_path):
    with pytest.raises(ValueError):fetch('../bad',tmp_path/'out','0'*64)
    with pytest.raises(ValueError):fetch('b'+'a'*58,tmp_path/'out','unknown')
