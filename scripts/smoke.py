#!/usr/bin/env python3
"""Offline tiny-model workflow. No corpus, credentials or GPU required."""
import argparse,json,subprocess,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=False);root=Path(__file__).resolve().parents[1]
def run(*args):subprocess.run([sys.executable,'-m','rogue.cli',*map(str,args)],check=True,cwd=root)
text=out/'text.jsonl'
with text.open('w') as f:
 for i in range(3000):f.write(json.dumps({'text':f'Document {i}. A small reproducible research example for language model testing.\n'})+'\n')
config=root/'configs/tiny.json';data=out/'data'
run('prepare','--config',config,'--input',text,'--output',data)
run('train','--config',config,'--data',data/'warmup.bin','--output',out/'warmup','--steps','3','--seq','16','--threads','1')
workers=[]
for i in range(4):
 run('train','--config',config,'--data',data/f'branch-{i}.bin','--output',out/f'branch-{i}','--init',out/'warmup/export','--branch',i,'--steps','2','--seq','16','--threads','1')
 workers.append(f'{i}={out}/branch-{i}/export')
run('merge','--base',out/'warmup/export','--output',out/'merged','--workers',*workers)
pairs=out/'pairs.json';pairs.write_text(json.dumps([{'positive':'I feel good.','negative':'I feel bad.'},{'positive':'A happy day.','negative':'A sad day.'}]))
run('calibrate','--model',out/'merged','--pairs',pairs,'--output',out/'basis.json')
run('evaluate','--model',out/'merged','--data',data/'validation.bin','--output',out/'evaluation.json','--seq','16','--batches','2','--basis',out/'basis.json','--strength','.2','--threads','1')
run('generate','--model',out/'merged','--prompt','Hello','--max-tokens','4','--basis',out/'basis.json','--strength','.2')
subprocess.run([sys.executable,str(root/'scripts/tls_demo.py'),'--model',str(out/'merged'),'--prompt','Hello','--output',str(out/'tls.json'),'--basis',str(out/'basis.json'),'--strength','.2'],check=True,cwd=root)
print('Full tiny workflow passed:',out)
