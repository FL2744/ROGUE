"""Optional macOS integration: compile the documented Swift harness first."""
import hashlib,json,os,socket,ssl,subprocess,sys,time
from pathlib import Path
import pytest
from rogue.model import Config,Rogue
from rogue.artifacts import export_model

@pytest.mark.skipif(not os.environ.get('ROGUE_NATIVE_PEER_TEST'),reason='native Swift peer harness not configured')
def test_native_peer_checks(tmp_path):
    root=Path(__file__).resolve().parents[1]
    certs=tmp_path/'certs'
    subprocess.run([sys.executable,str(root/'scripts/dev_certs.py'),'--output',str(certs)],check=True,capture_output=True)
    for name in ['context','unauthorized']:
        subprocess.run(['/usr/bin/openssl','pkcs12','-export','-in',str(certs/f'{name}.crt'),'-inkey',str(certs/f'{name}.key'),'-out',str(certs/f'{name}.p12'),'-passout','pass:test-only'],check=True,capture_output=True)
    version=export_model(Rogue(Config.load(root/'configs/tiny.json')),tmp_path/'model')
    with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
    cert=ssl.PEM_cert_to_DER_cert((certs/'worker-0.crt').read_text())
    (tmp_path/'invitation.json').write_text(json.dumps(dict(format='rogue-peer-v1',name='Local test worker',endpoint=f'https://localhost:{port}',modelVersion=version,worker=0,certificateSHA256=hashlib.sha256(cert).hexdigest(),repository='',revision='')))
    with (tmp_path/'service.log').open('w') as log:
        process=subprocess.Popen([sys.executable,'-m','rogue.cli','serve','--model',str(tmp_path/'model'),'--role','worker','--worker','0','--port',str(port),'--ca',str(certs/'ca.crt'),'--cert',str(certs/'worker-0.crt'),'--key',str(certs/'worker-0.key'),'--allow-client','context','--threads','1'],cwd=root,stdout=log,stderr=log)
        try:
            for _ in range(200):
                if process.poll() is not None:raise RuntimeError((tmp_path/'service.log').read_text())
                try:
                    with socket.create_connection(('127.0.0.1',port),timeout=.1):break
                except OSError:time.sleep(.05)
            result=subprocess.run([os.environ['ROGUE_NATIVE_PEER_TEST'],str(tmp_path)],capture_output=True,text=True,timeout=90)
            assert result.returncode==0,result.stdout+result.stderr
            assert 'Native mTLS integration passed' in result.stdout
            print(result.stdout)
        finally:
            process.terminate();process.wait(timeout=10)
