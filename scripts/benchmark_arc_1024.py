"""Sequence-1024 batch sweep of the unchanged released trainer on one A100."""
import argparse,json,math,os,signal,subprocess,sys,time
from pathlib import Path
from benchmark_arc import summarize
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser();p.add_argument('--data-dir',required=True);p.add_argument('--init',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    import torch
    if not os.environ.get('SLURM_JOB_ID') or torch.cuda.device_count()!=1 or 'A100' not in torch.cuda.get_device_name(0):raise RuntimeError('requires one allocated A100')
    out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=False)
    report={'status':'running','job_id':os.environ['SLURM_JOB_ID'],'gpu':torch.cuda.get_device_name(0),'gpu_total_bytes':torch.cuda.get_device_properties(0).total_memory,'torch':torch.__version__,'cuda':torch.version.cuda,'seq':1024,'bf16':True,'accum':1,'skip_steps':20,'sweep_measured_seconds':90,'confirmation_measured_seconds':300,'worker_init':a.init,'data_manifest':json.loads((Path(a.data_dir)/'manifest.json').read_text()),'runs':{},'recommendations':{}}
    def persist():
        tmp=out/'summary.json.tmp';tmp.write_text(json.dumps(report,indent=2));tmp.replace(out/'summary.json')
    def run(phase,batch,seconds,confirmation=False):
        name=f'{phase}-b{batch}'+('-confirm' if confirmation else '')
        folder=out/name;records=[];measured=0.;sent=False;start=time.monotonic()
        cmd=[sys.executable,'-m','rogue.cli','train','--config',str(ROOT/'configs/rogue-100m.json'),'--data',str(Path(a.data_dir)/('warmup.bin' if phase=='warmup' else 'branch-0.bin')),'--output',str(folder),'--steps','100000','--seq','1024','--batch',str(batch),'--accum','1','--device','cuda','--bf16','--threads','8','--save-every','100000']
        if phase=='worker0':cmd+=['--init',a.init,'--branch','0']
        report['active_run']=name;persist();print(f'START {name}',flush=True)
        with (out/f'{name}.log').open('w') as log:
            proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,cwd=ROOT)
            for line in proc.stdout:
                log.write(line);log.flush()
                try:r=json.loads(line)
                except json.JSONDecodeError:continue
                if 'step' not in r:continue
                records.append(r)
                if not math.isfinite(r['loss']):proc.terminate();raise RuntimeError(f'nonfinite loss in {name}')
                if r['step']>20:measured+=r['seconds']
                if measured>=seconds and not sent:proc.send_signal(signal.SIGUSR1);sent=True
            code=proc.wait()
        wall=time.monotonic()-start
        if code:
            logtext=(out/f'{name}.log').read_text()
            if 'CUDA out of memory' in logtext or 'torch.OutOfMemoryError' in logtext:
                result={'status':'cuda_oom','batch':batch,'wall_seconds':wall};report['runs'][name]=result;persist();print(json.dumps({name:result}),flush=True);return result
            raise RuntimeError(f'{name} exited {code}; see log')
        if not sent or measured<seconds:raise RuntimeError('duration target not reached')
        progress=json.loads((folder/'progress.json').read_text())
        if progress['step']!=len(records):raise RuntimeError('checkpoint step mismatch')
        result={'status':'complete','batch':batch,'wall_seconds':wall,'completed_steps':len(records),'all_input_tokens':sum(r['tokens'] for r in records),'end_to_end_tokens_per_second':sum(r['tokens'] for r in records)/wall,**summarize(records,skip=20)}
        report['runs'][name]=result;persist();print(json.dumps({name:result}),flush=True);return result
    persist()
    try:
        for phase in ['warmup','worker0']:
            candidates=[]
            for batch in [8,16,32,64,128]:
                r=run(phase,batch,90)
                if r['status']=='cuda_oom':break
                candidates.append(r)
                if r['peak_allocated_gpu_bytes']>report['gpu_total_bytes']*.85:break
            if not candidates:raise RuntimeError(f'no successful batches for {phase}')
            # Prefer the smallest batch within 3% of peak rate and below 80% allocated memory.
            safe=[r for r in candidates if r['peak_allocated_gpu_bytes']<report['gpu_total_bytes']*.8] or candidates
            peak=max(r['input_tokens_per_second'] for r in safe)
            chosen=next(r for r in safe if r['input_tokens_per_second']>=peak*.97)
            result=run(phase,chosen['batch'],300,True);report['recommendations'][phase]=result;persist()
        w=report['recommendations']['warmup']['input_tokens_per_second'];b=report['recommendations']['worker0']['input_tokens_per_second']
        report['illustrative_10BT_training_hours']=(1e9/w+9e9/b)/3600
        report['status']='complete';report.pop('active_run',None);persist()
    except Exception as e:
        report['status']='failed';report['error']=str(e);persist();raise
if __name__=='__main__':main()
