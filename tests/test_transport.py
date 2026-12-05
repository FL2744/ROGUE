import json,os,socket,ssl,subprocess,sys,time
from pathlib import Path
import pytest,torch
from rogue.model import Config,Rogue
from rogue.artifacts import export_model
from rogue.transport import RPC,envelope,tls_context,ReplayGuard

ROOT=Path(__file__).resolve().parents[1]
def port():
    with socket.socket() as s:s.bind(('127.0.0.1',0));return s.getsockname()[1]

def test_replay_guard():
    g=ReplayGuard();r=envelope('v');g.accept(r)
    with pytest.raises(ValueError):g.accept(r)
    with pytest.raises(ValueError):g.accept({**envelope('v'),'timestamp':0})

@pytest.mark.parametrize('mode',['json','binary'])
def test_tls_pipeline_and_worker_loss(tmp_path,mode):
    certs=tmp_path/'certs';subprocess.run([sys.executable,str(ROOT/'scripts/dev_certs.py'),'--output',str(certs)],check=True,capture_output=True)
    model=tmp_path/'model';c=Config.load(ROOT/'configs/tiny.json');m=Rogue(c);version=export_model(m,model)
    ports=[port() for _ in range(6)];processes=[];logs=[]
    def start(role,index,p):
        name=f'worker-{index}' if role=='worker' else role;log=open(tmp_path/f'{name}.log','w');logs.append(log)
        cmd=[sys.executable,'-m','rogue.cli','serve','--model',str(model),'--role',role,'--worker',str(index),'--port',str(p),'--ca',str(certs/'ca.crt'),'--cert',str(certs/f'{name}.crt'),'--key',str(certs/f'{name}.key'),'--allow-client','client' if role=='context' else 'context','--threads','1','--timeout','1','--transport',mode]
        if role=='context':cmd+=['--decoder',f'https://localhost:{ports[4]}','--workers']+[f'{i}=https://localhost:{ports[i]}' for i in range(4)]
        process=subprocess.Popen(cmd,stdout=log,stderr=log,cwd=ROOT);processes.append(process)
        for _ in range(200):
            if process.poll() is not None:raise RuntimeError((tmp_path/f'{name}.log').read_text())
            try:
                with socket.create_connection(('127.0.0.1',p),timeout=.1):return
            except OSError:time.sleep(.05)
        raise TimeoutError(name)
    try:
        for i in range(4):start('worker',i,ports[i])
        start('decoder',0,ports[4]);start('context',0,ports[5])
        client=RPC(f'https://localhost:{ports[5]}',tls_context(str(certs/'ca.crt'),str(certs/'client.crt'),str(certs/'client.key')),timeout=30,mode=mode)
        response=client.call('/generate',envelope(version,prompt='Hello',max_tokens=2))
        assert len(response['token_ids'])>0 and response['trace'][0]['workers']==[0,1,2,3]
        assert client.local.conn.sock.version()=='TLSv1.3'
        # Exercise both codecs against the same loaded workers and decoder.
        from rogue.model import aggregate
        from rogue.tokenizer import load_tokenizer
        torch.set_num_threads(1);m.eval()
        ctx=tls_context(str(certs/'ca.crt'),str(certs/'context.crt'),str(certs/'context.key'))
        with torch.inference_mode():
            h,_=m.context(torch.tensor([load_tokenizer(c).encode('Hello',add_special_tokens=False)]))
            h=h[:,-1:];outputs=[]
            for i in range(4):
                results=[]
                for wire in ['json','binary']:
                    rpc=RPC(f'https://localhost:{ports[i]}',ctx,mode=wire)
                    try:results.append(rpc.call('/worker',envelope(version,position=4,hidden=h[0,0].tolist())))
                    finally:rpc.close()
                assert results[0]==results[1]
                assert torch.equal(torch.tensor(results[0]['hidden']),m.workers[i](h)[0,0])
                outputs.append(results[0])
            import itertools
            for n in range(1,5):
                for subset in itertools.combinations(outputs,n):
                    for method in ['probability','logit','ranked']:
                        results=[]
                        for wire in ['json','binary']:
                            rpc=RPC(f'https://localhost:{ports[4]}',ctx,mode=wire)
                            try:results.append(rpc.call('/decode',envelope(version,position=4,outputs=list(subset),method=method)))
                            finally:rpc.close()
                        assert results[0]==results[1]
            # Independent in-process reference for the full autoregressive sequence.
            tokens=load_tokenizer(c).encode('Hello',add_special_tokens=False);expected=[];cache=None
            for _ in range(2):
                x=torch.tensor([tokens if cache is None else [tokens[-1]]]);h,cache=m.context(x,cache)
                token=int(aggregate([m.decoder(w(h[:,-1:])) for w in m.workers])[0,0].argmax())
                tokens.append(token);expected.append(token)
                if token==load_tokenizer(c).eos_token_id:break
            assert response['token_ids']==expected
        # Real process loss: one worker remains.
        for process in processes[:3]:process.terminate();process.wait(timeout=5)
        response=client.call('/generate',envelope(version,prompt='Hello',max_tokens=1))
        assert response['trace'][0]['workers']==[3] and len(response['trace'][0]['failures'])==3
        processes[3].terminate();processes[3].wait(timeout=5)
        with pytest.raises(RuntimeError,match='no worker available'):client.call('/generate',envelope(version,prompt='Hello',max_tokens=1))
        bad=RPC(f'https://localhost:{ports[5]}',tls_context(str(certs/'ca.crt'),str(certs/'unauthorized.crt'),str(certs/'unauthorized.key')))
        with pytest.raises(RuntimeError,match='unauthorized'):bad.call('/health',envelope(version))
        bad.close()
        with pytest.raises(RuntimeError,match='version'):client.call('/health',envelope('wrong'))
        old=tls_context(str(certs/'ca.crt'),str(certs/'client.crt'),str(certs/'client.key'));old.minimum_version=old.maximum_version=ssl.TLSVersion.TLSv1_2
        with pytest.raises(ssl.SSLError):RPC(f'https://localhost:{ports[5]}',old).call('/health',envelope(version))
        client.close()
    finally:
        for process in processes:
            if process.poll() is None:process.terminate()
        for process in processes:process.wait(timeout=10)
        for log in logs:log.close()
