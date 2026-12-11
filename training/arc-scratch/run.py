"""Stage future experiment directories on scratch; retain durable outputs on projects."""
import argparse, fcntl, hashlib, json, os, shutil, signal, subprocess, sys, time
from pathlib import Path

BLOCKED={'mixed10b-20261206','worker-activations-20261207'}
IGNORE={'.git','__pycache__','.pytest_cache','.scratch-lock'}
def temporary(p):
 return p.name.startswith('slurm-') and p.suffix=='.log' or p.name in IGNORE or p.name.endswith(('.tmp','.part','.partial')) or p.name.startswith('.sync-')
def stable_copy(src,dst):
 before=src.stat()
 if dst.exists() and (dst.stat().st_size,dst.stat().st_mtime_ns)==(before.st_size,before.st_mtime_ns):return
 dst.parent.mkdir(parents=True,exist_ok=True);tmp=dst.with_name('.sync-'+dst.name)
 try:
  shutil.copy2(src,tmp);after=src.stat()
  if (before.st_ino,before.st_size,before.st_mtime_ns)!=(after.st_ino,after.st_size,after.st_mtime_ns):return
  with tmp.open('rb') as f:os.fsync(f.fileno())
  os.replace(tmp,dst)
 finally:
  if tmp.exists():tmp.unlink()
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def sync_tree(src,dst):
 """Never delete archives; publish model exports only when all manifest hashes match."""
 dst.mkdir(parents=True,exist_ok=True)
 for p in src.iterdir():
  if temporary(p):continue
  if p.is_symlink():raise RuntimeError(f'Symlinks are not supported; stage real inputs: {p}')
  target=dst/p.name
  if p.is_dir():
   is_model=(p/'config.json').exists()
   if is_model:
    manifest=p/'manifest.json'
    if not manifest.exists():continue
    m=json.loads(manifest.read_text())
    if target.exists():
     if not (target/'manifest.json').exists() or (target/'manifest.json').read_bytes()!=manifest.read_bytes():raise RuntimeError(f'Will not overwrite model export: {target}')
     continue
    if any(Path(n).name!=n or digest(p/n)!=h for n,h in m['files'].items()):raise RuntimeError(f'Incomplete/corrupt model export: {p}')
    temp=dst/('.sync-'+p.name)
    if temp.exists():shutil.rmtree(temp)
    shutil.copytree(p,temp)
    if any(digest(temp/n)!=h for n,h in m['files'].items()):raise RuntimeError(f'Copy verification failed: {p}')
    os.rename(temp,target)
   else:sync_tree(p,target)
  elif p.is_file():stable_copy(p,target)

def main():
 a=argparse.ArgumentParser();a.add_argument('project');a.add_argument('entry');a.add_argument('--interval',type=int,default=600);a.add_argument('--python',default='/projects/will_taggart_mcll/rogue/venv/bin/python');args=a.parse_args()
 if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Must run in a Slurm allocation')
 project=Path(args.project).resolve()
 if not str(project).startswith('/projects/will_taggart_mcll/rogue/experiments/') or project.name in BLOCKED:raise RuntimeError('Use a NEW future experiment directory, not an existing active campaign')
 if Path(args.entry).name!=args.entry or not (project/args.entry).is_file():raise ValueError('Entry must be a script in the experiment root')
 if args.interval<30:raise ValueError('Sync interval must be at least 30 seconds')
 # Stable scratch path preserves absolute paths stored in SFT resume specifications.
 work=Path('/scratch')/os.environ['USER']/'rogue-runs'/project.name
 lock=(project/'.scratch-lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 work.parent.mkdir(parents=True,exist_ok=True)
 if work.exists():
  if (work/'.scratch-project').read_text()!=str(project):raise RuntimeError('Scratch ownership mismatch')
  # Retain newer scratch checkpoints on restart; do not overwrite with older archive.
 else:
  stage=work.with_name(work.name+'.stage-'+os.environ['SLURM_JOB_ID'])
  subprocess.run(['rsync','-r','--links','--perms','--exclude=slurm-*.log','--exclude=.scratch-lock','--exclude=*.tmp','--exclude=*.partial',str(project)+'/',str(stage)+'/'],check=True)
  (stage/'.scratch-project').write_text(str(project))
  os.rename(stage,work)
 # Reject symlinks before computation, rather than silently running against project data.
 if any(p.is_symlink() for p in work.rglob('*')):raise RuntimeError('Replace symlinks with staged inputs')
 env=dict(os.environ,PYTHONPATH=str(work/'source'),PYTHONNOUSERSITE='1',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='8',TOKENIZERS_PARALLELISM='false',HF_HOME='/scratch/'+os.environ['USER']+'/rogue-hf-cache')
 (work/'scratch-launch.json').write_text(json.dumps({'job':os.environ['SLURM_JOB_ID'],'project':str(project),'scratch':str(work),'command':['srun',args.python,args.entry],'sync_seconds':args.interval},indent=2))
 child=subprocess.Popen(['srun',args.python,args.entry],cwd=work,env=env)
 def forward(sig,frame):
  if child.poll() is None:child.send_signal(sig)
 signal.signal(signal.SIGUSR1,forward);signal.signal(signal.SIGTERM,forward);signal.signal(signal.SIGINT,forward)
 failures=[];last=time.monotonic()
 while child.poll() is None:
  time.sleep(1)
  if time.monotonic()-last>=args.interval:
   try:sync_tree(work,project);print('Periodic archive sync completed',flush=True)
   except Exception as e:failures.append(repr(e));print('Archive sync failed: '+repr(e),flush=True)
   last=time.monotonic()
 rc=child.wait()
 try:sync_tree(work,project)
 except Exception as e:failures.append(repr(e));rc=rc or 74
 (project/('scratch-job-'+os.environ['SLURM_JOB_ID']+'.json')).write_text(json.dumps({'exit_code':rc,'sync_errors':failures,'scratch_retained':str(work)},indent=2))
 # Scratch is deliberately retained after success or failure for recovery.
 sys.exit(rc)
if __name__=='__main__':main()
