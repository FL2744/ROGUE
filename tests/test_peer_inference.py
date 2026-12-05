import copy,hashlib,json,os,shutil,socket,ssl,subprocess,sys,time
from pathlib import Path
from types import SimpleNamespace
import pytest,torch
pytest.importorskip('cryptography')
from rogue.model import Config,Rogue
from rogue.artifacts import export_model
from rogue.inference import run_request
from rogue.peer_inference import PeerBackend

ROOT=Path(__file__).resolve().parents[1]
@pytest.fixture
def network(tmp_path):
    certs=tmp_path/'certs'
    subprocess.run([sys.executable,str(ROOT/'scripts/dev_certs.py'),'--output',str(certs)],check=True,capture_output=True)
    subprocess.run(['/usr/bin/openssl','pkcs12','-export','-in',str(certs/'context.crt'),'-inkey',str(certs/'context.key'),'-out',str(certs/'context.p12'),'-passout','pass:test-secret'],check=True,capture_output=True)
    torch.manual_seed(1);torch.set_num_threads(1)
    model=tmp_path/'model';version=export_model(Rogue(Config.load(ROOT/'configs/tiny.json')),model)
    shared=tmp_path/'shared';shared.mkdir()
    for name in ['context.safetensors','decoder.safetensors','config.json','manifest.json']:shutil.copy2(model/name,shared/name)
    processes=[];logs=[];peers=[]
    try:
        for i in range(4):
            with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
            name=f'worker-{i}';log=open(tmp_path/f'{name}.log','w');logs.append(log)
            process=subprocess.Popen([sys.executable,'-m','rogue.cli','serve','--model',str(model),'--role','worker','--worker',str(i),'--port',str(port),'--ca',str(certs/'ca.crt'),'--cert',str(certs/f'{name}.crt'),'--key',str(certs/f'{name}.key'),'--allow-client','context','--threads','1'],cwd=ROOT,stdout=log,stderr=log);processes.append(process)
            for _ in range(200):
                if process.poll() is not None:raise RuntimeError((tmp_path/f'{name}.log').read_text())
                try:
                    with socket.create_connection(('127.0.0.1',port),timeout=.1):break
                except OSError:time.sleep(.05)
            fingerprint=hashlib.sha256(ssl.PEM_cert_to_DER_cert((certs/f'{name}.crt').read_text())).hexdigest()
            peers.append({'invitation':{'format':'rogue-peer-v1','name':name,'endpoint':f'https://localhost:{port}','worker':i,'modelVersion':version,'certificateSHA256':fingerprint,'repository':'','revision':''},'caPath':str(certs/'ca.crt'),'identityPath':str(certs/'context.p12'),'password':'test-secret'})
        yield SimpleNamespace(model=model,shared=shared,version=version,peers=peers,processes=processes,root=tmp_path)
    finally:
        for process in processes:
            if process.poll() is None:process.terminate()
        for process in processes:process.wait(timeout=10)
        for log in logs:log.close()

def arguments(n,output,mode='binary'):
    return SimpleNamespace(model=str(n.shared),output=str(output),device='cpu',threads=1,timeout=1.,transport=mode)

def test_local_shared_remote_workers_match_reference(network):
    n=network
    basis=n.root/'basis.json';basis.write_text(json.dumps({'model_version':n.version,'site':'worker_output_pre_decoder_norm','vectors':[[1.]*32 for _ in range(4)]}))
    for mode in ['binary','json']:
        backend=PeerBackend(arguments(n,n.root/'unused',mode),copy.deepcopy(n.peers))
        try:
            assert not list(n.shared.glob('worker-*.safetensors'))
            for chat in [False,True]:
                for temperature,strength in [(0.,0.),(.7,.3)]:
                    payload={'id':'test','mode':'chat' if chat else 'completion','messages':[{'role':'user','content':'Hi'}],'prompt':'Hi','max_tokens':3,'temperature':temperature,'seed':42,'top_p':.9,'strength':strength,'basis':str(basis)}
                    suffix=f'{mode}-{chat}-{temperature}'
                    a=arguments(n,n.root/f'remote-{suffix}.json',mode);run_request(a,request_override=payload,backend=backend)
                    a.model=str(n.model);a.output=str(n.root/f'local-{suffix}.json');run_request(a,request_override=payload)
                    remote=json.loads((n.root/f'remote-{suffix}.json').read_text());local=json.loads(Path(a.output).read_text())
                    assert remote['token_ids']==local['token_ids'] and remote['text']==local['text']
                    assert remote['basis_sha256']==local['basis_sha256']
                    assert all(step['workers']==[0,1,2,3] for step in remote['trace'])
        finally:backend.close()


def test_worker_loss_and_identity_rejection(network):
    n=network;args=arguments(n,n.root/'loss.json');backend=PeerBackend(args,copy.deepcopy(n.peers))
    try:
        for process in n.processes[:3]:process.terminate();process.wait(timeout=10)
        payload={'id':'loss','mode':'completion','prompt':'Hi','max_tokens':2}
        run_request(args,request_override=payload,backend=backend)
        result=json.loads(Path(args.output).read_text());assert all(x['workers']==[3] and len(x['failures'])==3 for x in result['trace'])
        n.processes[3].terminate();n.processes[3].wait(timeout=10)
        args.output=str(n.root/'all-lost.json')
        with pytest.raises(RuntimeError,match='No selected worker'):run_request(args,request_override=payload,backend=backend)
        assert json.loads(Path(args.output).read_text())['status']=='failed'
    finally:backend.close()


def test_pins_versions_selection_and_cli(network):
    n=network
    for change in ['version','duplicate','password']:
        peers=copy.deepcopy(n.peers)
        if change=='version':peers[0]['invitation']['modelVersion']='0'*64
        if change=='duplicate':peers[1]=copy.deepcopy(peers[0])
        if change=='password':peers[0]['password']='incorrect'
        with pytest.raises(ValueError):PeerBackend(arguments(n,n.root/'bad'),peers)
    peers=copy.deepcopy(n.peers[:1]);peers[0]['invitation']['certificateSHA256']='0'*64
    backend=PeerBackend(arguments(n,n.root/'pin.json'),peers)
    try:
        with pytest.raises(RuntimeError):backend.outputs(torch.zeros(1,1,32),0)
        assert 'fingerprint' in backend.trace[0]['failures'][0]['error']
    finally:backend.close()
    payload={'request':{'id':'cli','mode':'completion','prompt':'Hi','max_tokens':2},'peers':copy.deepcopy(n.peers[:1])}
    output=n.root/'cli.json'
    run=subprocess.run([sys.executable,'-m','rogue.cli','infer-peers','--model',str(n.shared),'--output',str(output),'--threads','1'],input=json.dumps(payload),text=True,capture_output=True,timeout=30,cwd=ROOT)
    assert run.returncode==0,run.stderr
    assert json.loads(output.read_text())['status']=='complete'
    assert 'test-secret' not in output.read_text()+run.stdout+run.stderr

@pytest.mark.skipif(not os.environ.get('ROGUE_NATIVE_LOCAL_TEST'),reason='native local generation harness not configured')
def test_native_local_generation(network):
    n=network;fixture=n.root/'native.json'
    fixture.write_text(json.dumps({'python':sys.executable,'model':str(n.shared),'peers':n.peers}))
    result=subprocess.run([os.environ['ROGUE_NATIVE_LOCAL_TEST'],str(fixture)],text=True,capture_output=True,timeout=120)
    assert result.returncode==0,result.stdout+result.stderr
    assert 'Native local generation passed' in result.stdout
    print(result.stdout)
