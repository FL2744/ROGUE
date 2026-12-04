import json,os,signal,subprocess,sys
from pathlib import Path
import numpy as np,torch
from rogue.artifacts import load_model
ROOT=Path(__file__).resolve().parents[1]

def test_checkpoint_resume_matches_uninterrupted(tmp_path):
    data=tmp_path/'tokens.bin';np.arange(1000,dtype=np.uint16).__mod__(256).tofile(data)
    def command(out):return [sys.executable,'-m','rogue.cli','train','--config',str(ROOT/'configs/tiny.json'),'--data',str(data),'--output',str(out),'--steps','6','--seq','8','--save-every','1','--threads','1']
    full=tmp_path/'full';subprocess.run(command(full),check=True,capture_output=True,cwd=ROOT)
    partial=tmp_path/'partial';p=subprocess.Popen(command(partial),stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,cwd=ROOT)
    line=p.stdout.readline();assert '"step"' in line;p.send_signal(signal.SIGUSR1);stdout,stderr=p.communicate(timeout=60);assert p.returncode==0,stderr
    state=torch.load(partial/'latest.pt',weights_only=True);assert state['step']<=6
    subprocess.run(command(partial)+['--resume',str(partial/'latest.pt')],check=True,capture_output=True,cwd=ROOT)
    a=load_model(full/'export');b=load_model(partial/'export')
    for k,v in a.state_dict().items():torch.testing.assert_close(v,b.state_dict()[k],atol=0,rtol=0)
    branch=tmp_path/'branch';subprocess.run(command(branch)+['--init',str(full/'export'),'--branch','2'],check=True,capture_output=True,cwd=ROOT)
    c=load_model(branch/'export')
    for k,v in a.context.state_dict().items():torch.testing.assert_close(v,c.context.state_dict()[k],atol=0,rtol=0)
    assert any(not torch.equal(v,c.workers[2].state_dict()[k]) for k,v in a.workers[2].state_dict().items())
