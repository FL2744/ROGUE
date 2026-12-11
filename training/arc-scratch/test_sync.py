import importlib.util,json,tempfile,hashlib
from pathlib import Path
spec=importlib.util.spec_from_file_location('runner',Path(__file__).with_name('run.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
with tempfile.TemporaryDirectory() as d:
 s=Path(d)/'scratch';a=Path(d)/'archive';s.mkdir();a.mkdir()
 (s/'latest.pt').write_bytes(b'old');m.sync_tree(s,a);assert (a/'latest.pt').read_bytes()==b'old'
 (s/'latest.tmp').write_bytes(b'new checkpoint');(s/'latest.tmp').replace(s/'latest.pt');m.sync_tree(s,a);assert (a/'latest.pt').read_bytes()==b'new checkpoint'
 (s/'unfinished.tmp').write_bytes(b'bad');m.sync_tree(s,a);assert not (a/'unfinished.tmp').exists()
 model=s/'model';model.mkdir();(model/'config.json').write_text('{}');m.sync_tree(s,a);assert not (a/'model').exists()
 (model/'worker.safetensors').write_bytes(b'test weights');files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in model.iterdir()};(model/'manifest.json').write_text(json.dumps({'files':files}));m.sync_tree(s,a);assert (a/'model'/'worker.safetensors').read_bytes()==b'test weights'
 (s/'latest.pt').unlink();m.sync_tree(s,a);assert (a/'latest.pt').exists()
 corrupt=s/'corrupt';corrupt.mkdir();(corrupt/'config.json').write_text('{}');(corrupt/'manifest.json').write_text(json.dumps({'files':{'config.json':'bad'}}))
 try:m.sync_tree(s,a);raise AssertionError('bad hash accepted')
 except RuntimeError:pass
 assert not (a/'corrupt').exists()
 print('PASS: atomic checkpoint replacement, temporary exclusion, complete model publication, archive preservation, hash rejection')

# Exercise the exact staging flags with an old source file: content preserved,
# old timestamp not propagated into scratch.
import subprocess,os,time
with tempfile.TemporaryDirectory() as d:
 src=Path(d)/'source';dst=Path(d)/'staged';src.mkdir()
 f=src/'old.txt';f.write_text('old input');os.utime(f,(946684800,946684800))
 before=time.time()
 subprocess.run(['rsync','-r','--links','--perms',str(src)+'/',str(dst)+'/'],check=True)
 assert (dst/'old.txt').read_text()=='old input'
 assert (dst/'old.txt').stat().st_mtime>=before-2
 print('PASS: staging old inputs creates fresh scratch modification times')
