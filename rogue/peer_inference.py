"""Local shared computation, authenticated remote workers; credentials arrive on stdin."""
import concurrent.futures,json,math,os,ssl,sys,tempfile,threading,time
from pathlib import Path
from types import SimpleNamespace
import torch
from .artifacts import load_component
from .inference import run_request
from .transport import RPC,envelope


def identity_context(peer):
    from cryptography.hazmat.primitives.serialization import pkcs12,Encoding,PrivateFormat,BestAvailableEncryption
    password=peer.pop('password','')
    if not isinstance(password,str):raise ValueError('Invalid identity password')
    key,certificate,chain=pkcs12.load_key_and_certificates(Path(peer['identityPath']).read_bytes(),password.encode() or None)
    if key is None or certificate is None:raise ValueError('Client identity needs a private key and certificate')
    ca=Path(peer['caPath']).read_bytes()
    ctx=ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.load_verify_locations(cadata=ca.decode() if b'-----BEGIN' in ca else ca)
    ctx.minimum_version=ctx.maximum_version=ssl.TLSVersion.TLSv1_3
    # Only an encrypted key is written, with a fresh password never written to disk.
    secret=os.urandom(32)
    with tempfile.TemporaryDirectory(prefix='rogue-identity-') as directory:
        root=Path(directory);cert=root/'chain.pem';private=root/'key.pem'
        cert.write_bytes(b''.join(c.public_bytes(Encoding.PEM) for c in [certificate]+list(chain or [])))
        private.write_bytes(key.private_bytes(Encoding.PEM,PrivateFormat.PKCS8,BestAvailableEncryption(secret)))
        private.chmod(0o600);ctx.load_cert_chain(cert,private,password=secret)
    return ctx


class PeerBackend:
    def __init__(self,args,peers):
        self.pools={};self.clients={};self.trace=[];self.mode=args.transport;self.errors={}
        if not math.isfinite(args.timeout) or not 1<=args.timeout<=60:raise ValueError('Timeout must be 1–60 seconds')
        context,c,version=load_component(args.model,'context',device=args.device)
        decoder,dc,dv=load_component(args.model,'decoder',device=args.device)
        if c!=dc or version!=dv or not torch.equal(context.embedding.weight,decoder.head.weight):raise ValueError('Shared context and decoder do not match')
        self.model=SimpleNamespace(context=context,decoder=decoder,config=c);self.version=version
        if not isinstance(peers,list) or not 1<=len(peers)<=c.branches:raise ValueError('Select 1 to branches compatible peers')
        self.selected=[];endpoints=set()
        # Validate the entire selection before loading any credentials or sending requests.
        for peer in peers:
            invitation=peer['invitation'];i=invitation['worker'];endpoint=invitation['endpoint']
            if invitation.get('format')!='rogue-peer-v1' or type(i)!=int or not 0<=i<c.branches or i in self.selected or endpoint in endpoints:raise ValueError('Duplicate or invalid worker selection')
            if invitation.get('modelVersion')!=version:raise ValueError(f'Worker {i} model version differs from the local model')
            fingerprint=invitation['certificateSHA256']
            if not isinstance(fingerprint,str) or len(fingerprint)!=64 or any(x not in '0123456789abcdef' for x in fingerprint):raise ValueError('Invalid certificate fingerprint')
            self.selected.append(i);endpoints.add(endpoint)
        try:
            for peer in peers:
                i=peer['invitation']['worker'];invitation=peer['invitation']
                # Credential errors fail setup rather than silently masking configuration mistakes.
                ctx=identity_context(peer)
                self.clients[i]=RPC(invitation['endpoint'],ctx,args.timeout,mode=args.transport,fingerprint=invitation['certificateSHA256'])
                self.pools[i]=concurrent.futures.ThreadPoolExecutor(max_workers=1)
        except BaseException:self.close();raise

    def _worker(self,i,hidden,position):
        client=self.clients[i]
        # Health is checked before vectors on each attempt, including a rejoining worker.
        health=client.call('/health',envelope(self.version))
        if health.get('role')!='worker' or type(health.get('worker'))!=int or health['worker']!=i or health.get('version')!=self.version or health.get('tls')!='TLSv1.3':raise ValueError('worker health identity mismatch')
        result=client.call('/worker',envelope(self.version,position=position,hidden=hidden))
        if type(result.get('worker'))!=int or result['worker']!=i or result.get('version')!=self.version or type(result.get('position'))!=int or result['position']!=position:raise ValueError('stale or mismatched worker response')
        values=result.get('hidden');width=self.model.config.width
        if not isinstance(values,list) or len(values)!=width or any(type(v) not in (int,float) or not math.isfinite(v) or abs(v)>1e6 for v in values):raise ValueError('invalid worker vector')
        return values

    def outputs(self,h,position):
        hidden=h[0,0].float().cpu().tolist();started=time.monotonic()
        futures={i:self.pools[i].submit(self._worker,i,hidden,position) for i in self.selected}
        outputs=[];failures=[]
        for i,future in futures.items():
            try:outputs.append((i,torch.tensor(future.result(),dtype=torch.float32,device=h.device).reshape_as(h)))
            except Exception as e:failures.append({'worker':i,'error':str(e)[:256]})
        outputs.sort(key=lambda item:item[0])
        self.trace.append({'position':position,'workers':[i for i,_ in outputs],'failures':failures,'seconds':time.monotonic()-started})
        if not outputs:raise RuntimeError('No selected worker returned a valid vector; generation stopped')
        return outputs

    def report(self):return {'backend':'saved_peers','transport':self.mode,'selected_workers':self.selected,'trace':self.trace}
    def close(self):
        for i,pool in self.pools.items():
            pool.submit(self.clients[i].close)
            pool.shutdown(wait=True,cancel_futures=False)
        self.pools.clear()


def run_peers(args):
    if args.parent_pid:
        def watch():
            while True:
                if os.getppid()!=args.parent_pid:os._exit(130)
                time.sleep(1)
        threading.Thread(target=watch,daemon=True).start()
    output=Path(args.output)
    if output.exists():raise ValueError('Output already exists')
    backend=None;request={}
    try:
        raw=sys.stdin.buffer.read(1024*1024+1)
        if len(raw)>1024*1024:raise ValueError('Local request exceeds 1 MiB')
        payload=json.loads(raw);request=payload['request']
        torch.set_num_threads(args.threads)
        backend=PeerBackend(args,payload['peers'])
        run_request(args,request_override=request,backend=backend)
    except Exception as e:
        if not output.exists():
            output.parent.mkdir(parents=True,exist_ok=True)
            result={'status':'failed','request_id':request.get('id'),'backend':'saved_peers','error':str(e)}
            temporary=output.with_suffix('.tmp');temporary.write_text(json.dumps(result,indent=2));temporary.replace(output)
        print('Local peer generation failed; see the result file.',file=sys.stderr)
        raise SystemExit(1)
    finally:
        if backend is not None:backend.close()
