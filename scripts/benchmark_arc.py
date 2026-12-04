#!/usr/bin/env python3
"""Bounded A100 benchmark of the released trainer, including GPU resume.

Run inside a one-GPU Slurm allocation. This never launches full pretraining.
"""
import argparse,json,math,os,signal,statistics,subprocess,sys,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def summarize(records,skip=10,extra_skip=()):
    chosen=[r for r in records if r['step']>skip and r['step'] not in extra_skip]
    if not chosen:raise ValueError('not enough steady-state steps')
    if not all(math.isfinite(r['loss']) and r['seconds']>0 for r in records):raise ValueError('nonfinite loss or invalid timing')
    seconds=sum(r['seconds'] for r in chosen);tokens=sum(r['tokens'] for r in chosen)
    return {'measured_steps':len(chosen),'input_tokens':tokens,'training_seconds':seconds,'input_tokens_per_second':tokens/seconds,'median_step_seconds':statistics.median(r['seconds'] for r in chosen),'peak_allocated_gpu_bytes':max(r['peak_gpu_bytes'] or 0 for r in records),'initial_loss':records[0]['loss'],'final_loss':records[-1]['loss'],'excludes':'startup, skipped steps, checkpoint/export I/O; no validation of language quality'}

def main():
    p=argparse.ArgumentParser();p.add_argument('--data-dir',required=True);p.add_argument('--output',required=True);p.add_argument('--config',default=str(ROOT/'configs/rogue-100m.json'));a=p.parse_args()
    import torch
    from rogue.model import Config,Rogue
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('run inside a Slurm job')
    if torch.cuda.device_count()!=1 or 'A100' not in torch.cuda.get_device_name(0):raise RuntimeError('exactly one visible A100 is required')
    if not torch.cuda.is_bf16_supported():raise RuntimeError('BF16 unavailable')
    out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=False);data=Path(a.data_dir).resolve();config=Path(a.config).resolve()
    report={'job_id':os.environ['SLURM_JOB_ID'],'host':os.uname().nodename,'gpu':torch.cuda.get_device_name(0),'gpu_total_bytes':torch.cuda.get_device_properties(0).total_memory,'torch':torch.__version__,'cuda':torch.version.cuda,'python':sys.version,'config':json.loads(config.read_text()),'dataset_manifest':json.loads((data/'manifest.json').read_text()),'runs':{}}
    try:report['git_commit']=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    except Exception:report['git_commit']=None
    # Construct the count on CPU, before subprocesses own the GPU.
    model=Rogue(Config.load(config));report['parameters']=model.parameter_counts();del model
    def persist():
        temp=out/'summary.json.tmp';temp.write_text(json.dumps(report,indent=2));os.replace(temp,out/'summary.json')
    persist()
    def run(name,batch,steps,init=None,branch=None,interrupt=False,resume=False):
        folder=out/name;stream=data/('warmup.bin' if branch is None else f'branch-{branch}.bin')
        args=[sys.executable,'-m','rogue.cli','train','--config',str(config),'--data',str(stream),'--output',str(folder),'--steps',str(steps),'--seq','256','--batch',str(batch),'--accum','1','--device','cuda','--bf16','--threads','8','--save-every','20']
        if init:args+=['--init',str(init),'--branch',str(branch)]
        if resume:args+=['--resume',str(folder/'latest.pt')]
        suffix='resume' if resume else 'initial';start=time.monotonic();sent=False
        with open(out/f'{name}-{suffix}.log','w') as log:
            process=subprocess.Popen(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,cwd=ROOT)
            for line in process.stdout:
                log.write(line);log.flush()
                try:record=json.loads(line)
                except json.JSONDecodeError:continue
                if 'step' not in record:continue
                print(json.dumps({'phase':name,'segment':suffix,**record}),flush=True)
                if interrupt and not sent and record['step']>=20:process.send_signal(signal.SIGUSR1);sent=True
            code=process.wait()
        if code:raise RuntimeError(f'{name}/{suffix} failed with {code}; see {name}-{suffix}.log')
        progress=json.loads((folder/'progress.json').read_text())
        if interrupt:
            if not sent or not 20<=progress['step']<steps:raise RuntimeError('checkpoint interruption was not exercised')
        elif progress['step']!=steps:raise RuntimeError('training ended before target')
        return {'wall_seconds':time.monotonic()-start,'completed_step':progress['step']}
    try:
        for name,batch,steps in [('warmup-b1',1,40),('warmup-b8',8,120)]:
            segments=[];extra=[]
            if batch==8:
                first=run(name,batch,steps,interrupt=True);segments.append(first)
                extra=list(range(first['completed_step']+1,first['completed_step']+11))
                segments.append(run(name,batch,steps,resume=True));report['checkpoint_resume_verified']=True
            else:segments.append(run(name,batch,steps))
            records=[json.loads(s) for s in (out/name/'metrics.jsonl').read_text().splitlines()]
            if [r['step'] for r in records]!=list(range(1,steps+1)):raise RuntimeError('duplicate or missing optimizer steps after resume')
            report['runs'][name]={'batch':batch,'seq':256,'accum':1,'segments':segments,**summarize(records,extra_skip=extra)};persist()
        name='worker0-b8';segment=run(name,8,100,init=out/'warmup-b8/export',branch=0)
        records=[json.loads(s) for s in (out/name/'metrics.jsonl').read_text().splitlines()]
        report['runs'][name]={'batch':8,'seq':256,'accum':1,'segments':[segment],**summarize(records)}
        w=report['runs']['warmup-b8']['input_tokens_per_second'];b=report['runs'][name]['input_tokens_per_second']
        report['illustrative_10BT_projection']={'warmup_tokens':1_000_000_000,'independent_tokens_total':9_000_000_000,'training_hours':(1e9/w+9e9/b)/3600,'limitations':'Same seq=256/batch=8, no checkpoint/evaluation/setup overhead. A short benchmark is not a completion guarantee; actual corpus counts and final hyperparameters control the budget.'}
        report['status']='complete';persist();print(json.dumps(report,indent=2))
    except Exception as e:
        report['status']='failed';report['error']=str(e);persist();raise

if __name__=='__main__':main()
