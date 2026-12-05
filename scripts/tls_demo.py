#!/usr/bin/env python3
"""A real multi-process TLS experiment; ephemeral test keys never leave the node."""
import argparse,itertools,json,socket,subprocess,sys,tempfile,time
from pathlib import Path
from rogue.artifacts import verify
from rogue.transport import RPC,envelope,tls_context
p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--prompt',default='Hello');p.add_argument('--output',required=True);p.add_argument('--device',default='cpu');p.add_argument('--basis');p.add_argument('--strength',type=float,default=0);p.add_argument('--budget',type=float,default=.2);p.add_argument('--require-hybrid',action='store_true');p.add_argument('--transport',choices=['binary','json'],default='binary');a=p.parse_args()
root=Path(__file__).resolve().parents[1];version=verify(a.model)['version'];processes=[];logs=[]
def port():
 with socket.socket() as s:s.bind(('127.0.0.1',0));return s.getsockname()[1]
ports=[port() for _ in range(6)]
with tempfile.TemporaryDirectory(prefix='rogue-tls-') as tmp:
 d=Path(tmp);certs=d/'certs';subprocess.run([sys.executable,str(root/'scripts/dev_certs.py'),'--output',str(certs)],check=True)
 def start(role,index,port):
  name=f'worker-{index}' if role=='worker' else role;log=open(d/(name+'.log'),'w');logs.append(log)
  args=[sys.executable,'-m','rogue.cli','serve','--model',a.model,'--role',role,'--worker',str(index),'--port',str(port),'--ca',str(certs/'ca.crt'),'--cert',str(certs/(name+'.crt')),'--key',str(certs/(name+'.key')),'--allow-client','client' if role=='context' else 'context','--threads','1','--timeout','10','--device',a.device,'--transport',a.transport]
  if a.require_hybrid:args+=['--require-hybrid']
  if role=='decoder' and a.basis:args+=['--basis',a.basis]
  if role=='context':args+=['--decoder',f'https://localhost:{ports[4]}','--workers']+[f'{i}=https://localhost:{ports[i]}' for i in range(4)]
  process=subprocess.Popen(args,stdout=log,stderr=log);processes.append(process)
  for _ in range(1200):
   if process.poll() is not None:raise RuntimeError((d/(name+'.log')).read_text())
   try:
    with socket.create_connection(('127.0.0.1',port),timeout=.1):return
   except OSError:time.sleep(.1)
  raise TimeoutError(name)
 try:
  for i in range(4):start('worker',i,ports[i])
  start('decoder',0,ports[4]);start('context',0,ports[5])
  ctx=tls_context(str(certs/'ca.crt'),str(certs/'client.crt'),str(certs/'client.key'),hybrid=a.require_hybrid);rpc=RPC(f'https://localhost:{ports[5]}',ctx,timeout=120,mode=a.transport)
  report={'model_version':version,'tls':'TLSv1.3','hybrid_required':a.require_hybrid,'transport':a.transport,'subsets':[]}
  for n in range(1,5):
   for subset in itertools.combinations(range(4),n):
    r=rpc.call('/generate',envelope(version,prompt=a.prompt,max_tokens=2,workers=list(subset),strength=a.strength,budget=a.budget));report['subsets'].append(r)
  for proc in processes[:3]:proc.terminate();proc.wait(timeout=10)
  report['three_workers_terminated']=rpc.call('/generate',envelope(version,prompt=a.prompt,max_tokens=2,strength=a.strength,budget=a.budget))
  assert report['three_workers_terminated']['trace'][0]['workers']==[3]
  report['negotiated_tls']=rpc.local.conn.sock.version();rpc.close();Path(a.output).parent.mkdir(parents=True,exist_ok=True);Path(a.output).write_text(json.dumps(report,indent=2));print(json.dumps({'output':a.output,'subsets':15,'surviving_workers':[3],'tls':report['negotiated_tls']}))
 finally:
  for proc in processes:
   if proc.poll() is None:proc.terminate()
  for proc in processes:proc.wait(timeout=20)
  for log in logs:log.close()
