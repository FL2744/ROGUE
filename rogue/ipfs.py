"""Optional Kubo CLI adapter for immutable model artifacts, never live activations."""
import json,re,shutil,subprocess,tempfile
from pathlib import Path
from .artifacts import verify

CID=re.compile(r'(?:b[a-z2-7]{20,120}|Qm[1-9A-HJ-NP-Za-km-z]{44})')

def _run(binary,args,stdout=subprocess.PIPE):
    return subprocess.run([binary,*args],stdout=stdout,stderr=subprocess.PIPE,check=True,timeout=300)

def _manifest(path):
    m=json.loads((path/'manifest.json').read_text())
    if not isinstance(m,dict) or m.get('format')!=1 or not isinstance(m.get('files'),dict):raise ValueError('invalid model manifest')
    if not isinstance(m.get('version'),str) or not re.fullmatch('[0-9a-f]{64}',m['version']):raise ValueError('invalid model version')
    for name,digest in m['files'].items():
        if not re.fullmatch(r'(?:config\.json|context\.safetensors|decoder\.safetensors|worker-[0-9]+\.safetensors)',name):raise ValueError('unexpected artifact filename')
        if not isinstance(digest,str) or not re.fullmatch('[0-9a-f]{64}',digest):raise ValueError('invalid artifact digest')
    return m

def _names(m,role,worker):
    names=set(m['files']) if role=='all' else {'config.json',(f'worker-{worker}' if role=='worker' else role)+'.safetensors'}
    if 'config.json' not in names or not names<=m['files'].keys():raise ValueError('missing component in manifest')
    return sorted(names)

def publish(model,role='all',worker=0,binary='ipfs'):
    source=Path(model);m=_manifest(source);names=_names(m,role,worker)
    verify(source,set(names))
    # Whitelist exports: never add checkpoints, datasets, credentials, or arbitrary directory contents.
    with tempfile.TemporaryDirectory(prefix='rogue-ipfs-publish-') as tmp:
        stage=Path(tmp)/'export';stage.mkdir()
        for name in ['manifest.json',*names]:shutil.copyfile(source/name,stage/name)
        verify(stage,set(names))
        cid=_run(binary,['add','--recursive','--quieter','--cid-version=1','--pin=true',str(stage)]).stdout.decode().strip()
    if not CID.fullmatch(cid):raise ValueError('unexpected CID from Kubo')
    return {'cid':cid,'uri':'ipfs://'+cid,'version':m['version'],'files':['manifest.json',*names]}

def fetch(cid,output,expected_version,role='all',worker=0,binary='ipfs',max_file_bytes=8*1024**3):
    cid=cid.removeprefix('ipfs://')
    if not CID.fullmatch(cid):raise ValueError('use an immutable root CID, not IPNS or a URL')
    if not re.fullmatch('[0-9a-f]{64}',expected_version):raise ValueError('expected model version required')
    if max_file_bytes<1:raise ValueError('positive file size limit required')
    output=Path(output)
    if output.exists():raise ValueError('output must be a new directory')
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.rogue-ipfs-',dir=output.parent) as tmp:
        stage=Path(tmp)/'export';stage.mkdir()
        def download(name,limit):
            target=stage/name
            with target.open('wb') as f:_run(binary,['cat',f'--length={limit+1}',f'/ipfs/{cid}/{name}'],stdout=f)
            if target.stat().st_size>limit:raise ValueError('artifact exceeds size limit')
        download('manifest.json',1024**2);m=_manifest(stage)
        if m['version']!=expected_version:raise ValueError('unexpected model version')
        names=_names(m,role,worker)
        for name in names:download(name,min(max_file_bytes,1024**2) if name=='config.json' else max_file_bytes)
        verify(stage,set(names))
        if output.exists():raise ValueError('output must be a new directory')
        stage.rename(output)
    return {'cid':cid,'version':m['version'],'output':str(output),'files':['manifest.json',*names]}
