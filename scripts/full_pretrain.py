"""Sequential, restartable one-GPU campaign using the released training CLI."""
import argparse,json,math,os,signal,subprocess,sys,time,shutil
from pathlib import Path

TOKENS_PER_STEP=32*1024

def build_plan(manifest):
    if manifest['unique_source_tokens_processed']<9_000_000_000:raise ValueError('Expected the full FineWeb 10BT sample, not benchmark data')
    phases=[]
    for name in ['warmup','branch-0','branch-1','branch-2','branch-3']:
        tokens=manifest['tokens'][name];steps=(tokens-1)//TOKENS_PER_STEP
        if steps<1:raise ValueError('empty training phase')
        phases.append({'name':name,'tokens_available':tokens,'steps':steps,'tokens_trained':steps*TOKENS_PER_STEP,'tokens_omitted':tokens-steps*TOKENS_PER_STEP})
    return phases

def check_progress(folder,steps):
    p=folder/'progress.json'
    return p.exists() and json.loads(p.read_text())['step']==steps

def main():
    p=argparse.ArgumentParser();p.add_argument('--campaign',required=True);a=p.parse_args();root=Path(a.campaign).resolve();source=root/'source';runs=root/'runs';runs.mkdir(exist_ok=True)
    import torch
    from rogue.artifacts import verify,sha256
    if not os.environ.get('SLURM_JOB_ID') or torch.cuda.device_count()!=1 or 'A100' not in torch.cuda.get_device_name(0):raise RuntimeError('Exactly one allocated A100 is required')
    if not torch.cuda.is_bf16_supported():raise RuntimeError('BF16 unavailable')
    spec=json.loads((root/'campaign.json').read_text());manifest=json.loads((root/'data/manifest.json').read_text())
    if manifest['source_revision']!=spec['dataset_revision'] or manifest['overlap_fraction']!=0 or manifest['seed']!=42:raise ValueError('corpus specification mismatch')
    for name,count in manifest['tokens'].items():
        f=root/'data'/f'{name}.bin'
        if f.stat().st_size!=count*2 or sha256(f)!=manifest['sha256'][name]:raise ValueError('corpus checksum mismatch: '+name)
    phases=build_plan(manifest);(root/'training-plan.json').write_text(json.dumps({'tokens_per_step':TOKENS_PER_STEP,'phases':phases,'dataset_manifest_sha256':sha256(root/'data/manifest.json')},indent=2))
    state={'state':'running','job_id':os.environ['SLURM_JOB_ID'],'host':os.uname().nodename,'gpu':torch.cuda.get_device_name(0),'torch':torch.__version__,'cuda':torch.version.cuda,'phases':phases,'phase':None};stopping=False;active=None
    def persist(**kw):
        state.update(kw);state['updated_unix']=time.time();tmp=root/'status.json.tmp';tmp.write_text(json.dumps(state,indent=2));tmp.replace(root/'status.json')
    def stop(signum,*_):
        nonlocal stopping
        stopping=True
        if active is not None and active.poll() is None:active.send_signal(signal.SIGUSR1)
    for sig in (signal.SIGUSR1,signal.SIGTERM,signal.SIGINT):signal.signal(sig,stop)
    def command(args,phase,training=False):
        nonlocal active
        if stopping:raise InterruptedError('Stop requested; resubmit this campaign to resume')
        log=runs/(phase+'.log');persist(phase=phase)
        with log.open('a') as handle:
            active=subprocess.Popen([sys.executable,'-m','rogue.cli',*args],cwd=source,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
            for line in active.stdout:
                handle.write(line);handle.flush();print(line,end='',flush=True)
                if training:
                    try:r=json.loads(line)
                    except json.JSONDecodeError:continue
                    if 'step' not in r:continue
                    if not math.isfinite(r['loss']):
                        active.send_signal(signal.SIGUSR1);active.wait(timeout=120);raise ValueError('Nonfinite training loss; stopped campaign')
                    if r['step']%100==0:persist(step=r['step'],loss=r['loss'],tokens_per_second=r['tokens_per_second'])
                    # A completed step after a checkpoint proves the atomic save has finished.
                    if r['step']>1 and r['step']%1000==1:
                        latest=runs/phase/'latest.pt';previous=runs/phase/'previous.pt';tmp=previous.with_suffix('.tmp')
                        if latest.exists():shutil.copyfile(latest,tmp);tmp.replace(previous)
            code=active.wait();active=None
        if code:raise RuntimeError(f'{phase} exited {code}; see {log}')
        if stopping:raise InterruptedError('Stopped after checkpoint; resubmit the campaign to resume')
    def evaluate(model,name):
        out=runs/(name+'.json')
        if not out.exists():command(['evaluate','--model',str(model),'--data',str(root/'data/validation.bin'),'--seq','1024','--batches','16','--device','cuda','--threads','8','--output',str(out)],name)
        report=json.loads(out.read_text())
        if report['model_version']!=verify(model)['version'] or not all(math.isfinite(r['nll']) and r['tokens']>0 for r in report['results']):raise ValueError('Invalid validation report')
    persist()
    try:
        for phase in phases:
            name=phase['name'];folder=runs/name;steps=phase['steps'];export=folder/'export'
            if not check_progress(folder,steps) or not (export/'manifest.json').exists():
                args=['train','--config',str(source/'configs/rogue-100m.json'),'--data',str(root/'data'/f'{name}.bin'),'--output',str(folder),'--steps',str(steps),'--seq','1024','--batch','32','--accum','1','--lr','0.0003','--seed','42','--save-every','1000','--device','cuda','--bf16','--threads','8']
                if name!='warmup':args+=['--init',str(runs/'warmup/export'),'--branch',name.rsplit('-',1)[1]]
                if (folder/'latest.pt').exists():args+=['--resume',str(folder/'latest.pt')]
                command(args,name,True)
            if not check_progress(folder,steps):raise InterruptedError(f'{name} incomplete; no subsequent phase will run')
            verify(export)
            if name=='warmup':evaluate(export,'validation-warmup')
        merged=runs/'merged'
        if not (merged/'manifest.json').exists():
            if merged.exists():raise RuntimeError('Incomplete merge directory exists; preserve it before retrying merge')
            command(['merge','--base',str(runs/'warmup/export'),'--workers',*[f'{i}={runs}/branch-{i}/export' for i in range(4)],'--output',str(merged)],'merge')
        verify(merged);evaluate(merged,'validation-merged');persist(state='complete',phase='complete')
    except InterruptedError as e:persist(state='interrupted',error=str(e));raise SystemExit(75)
    except Exception as e:persist(state='failed',error=str(e));raise
if __name__=='__main__':main()
