import concurrent.futures,json,math,ssl,threading,time
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import torch
from .artifacts import load_component
from .model import aggregate,instant_runoff
from .tokenizer import load_tokenizer
from .steering import Steering
from .transport import MAX_BODY,JSON_TYPE,BINARY_TYPE,encode_message,decode_message,RPC,ReplayGuard,envelope,peer_name,tls_context

class Service:
    def __init__(self,args):
        self.args=args;torch.set_num_threads(args.threads)
        self.module,self.config,self.version=load_component(args.model,args.role,args.worker,args.device)
        self.lock=threading.Lock();self.replay=ReplayGuard();self.steering=None
        if args.role=='context':
            self.tokenizer=load_tokenizer(self.config)
            ctx=tls_context(args.ca,args.cert,args.key,hybrid=args.require_hybrid)
            self.workers={int(s.split('=',1)[0]):RPC(s.split('=',1)[1],ctx,args.timeout,mode=args.transport) for s in args.workers}
            if not self.workers or any(not 0<=i<self.config.branches for i in self.workers):raise ValueError('registered workers required')
            if len(self.workers)!=len(args.workers):raise ValueError('duplicate worker IDs')
            self.decoder=RPC(args.decoder,ctx,args.timeout,mode=args.transport);self.pool=concurrent.futures.ThreadPoolExecutor(max_workers=len(self.workers))
        if args.role=='decoder' and args.basis:self.steering=Steering(args.basis,self.version,self.config.width,self.config.branches)
    def tensor(self,values):
        if not isinstance(values,list) or len(values)!=self.config.width:raise ValueError('wrong vector width')
        if any(isinstance(v,bool) or not isinstance(v,(float,int)) or not math.isfinite(v) or abs(v)>1e6 for v in values):raise ValueError('invalid vector')
        return torch.tensor(values,device=self.args.device,dtype=torch.float32).reshape(1,1,-1)
    @torch.inference_mode()
    def handle(self,path,request):
        self.replay.accept(request)
        if request.get('version')!=self.version:raise ValueError('model version mismatch')
        if path=='/health':return {'role':self.args.role,'worker':self.args.worker,'version':self.version,'tls':'TLSv1.3','hybrid_required':self.args.require_hybrid,'transport':self.args.transport}
        if path=='/worker' and self.args.role=='worker':
            h=self.tensor(request['hidden']);y=self.module(h)
            return {'worker':self.args.worker,'position':request['position'],'version':self.version,'hidden':y[0,0].float().cpu().tolist()}
        if path=='/decode' and self.args.role=='decoder':
            outputs=request['outputs'];ids=[x['worker'] for x in outputs]
            if not ids or len(ids)!=len(set(ids)) or any(type(i)!=int or not 0<=i<self.config.branches for i in ids):raise ValueError('invalid worker set')
            logits=[];deltas={};strength=float(request.get('strength',0));budget=float(request.get('budget',.2))
            if not math.isfinite(strength) or not math.isfinite(budget):raise ValueError('invalid steering controls')
            if strength and not self.steering:raise ValueError('no calibrated steering basis loaded')
            for output in sorted(outputs,key=lambda x:x['worker']):
                if output['version']!=self.version or output['position']!=request['position']:raise ValueError('stale worker response')
                h=self.tensor(output['hidden']);i=output['worker'];delta=0.
                if self.steering:h,delta=self.steering.apply(h,i,strength,budget)
                deltas[i]=delta;logits.append(self.module(h))
            method=request.get('method','probability')
            if method=='ranked':token=instant_runoff(logits)
            else:token=int(aggregate(logits,method)[0,0].argmax())
            return {'token':token,'workers':sorted(ids),'position':request['position'],'version':self.version,'steering':{'strength':strength,'budget':budget,'basis_sha256':self.steering.digest if self.steering else None,'delta_rms':deltas}}
        if path=='/generate' and self.args.role=='context':return self.generate(request)
        raise ValueError('unsupported route for service role')
    @torch.inference_mode()
    def generate(self,request):
        prompt=request['prompt'];limit=request.get('max_tokens',32)
        if not isinstance(prompt,str) or len(prompt)>65536 or type(limit)!=int or not 1<=limit<=512:raise ValueError('invalid generation request')
        tokens=self.tokenizer.encode(prompt,add_special_tokens=False)
        if not tokens or len(tokens)+limit>self.config.max_seq:raise ValueError('prompt plus generation exceeds context window')
        active=request.get('workers',sorted(self.workers))
        if not isinstance(active,list) or len(set(active))!=len(active) or not active or any(type(i)!=int or i not in self.workers for i in active):raise ValueError('invalid active workers')
        cache=None;new=[];trace=[];began=time.monotonic()
        for _ in range(limit):
            x=torch.tensor([tokens if cache is None else [tokens[-1]]],device=self.args.device)
            h,cache=self.module(x,cache);position=len(tokens)-1;hidden=h[0,-1].float().cpu().tolist();t=time.monotonic()
            futures={self.pool.submit(self.workers[i].call,'/worker',envelope(self.version,position=position,hidden=hidden)):i for i in active}
            done,pending=concurrent.futures.wait(futures,timeout=self.args.timeout);outputs=[];failed=[]
            for f in done:
                i=futures[f]
                try:
                    o=f.result()
                    if o.get('worker')!=i or o.get('position')!=position or o.get('version')!=self.version:raise ValueError('worker identity/position mismatch')
                    self.tensor(o['hidden']);outputs.append(o)
                except Exception as e:failed.append({'worker':i,'error':type(e).__name__})
            for f in pending:f.cancel();failed.append({'worker':futures[f],'error':'Timeout'})
            if not outputs:raise RuntimeError('no worker available; generation stopped')
            response=self.decoder.call('/decode',envelope(self.version,outputs=outputs,position=position,method=request.get('method','probability'),strength=request.get('strength',0),budget=request.get('budget',.2)))
            if response.get('version')!=self.version or response.get('position')!=position:raise ValueError('decoder response mismatch')
            token=response['token']
            if type(token)!=int or not 0<=token<self.config.vocab_size:raise ValueError('invalid decoded token')
            tokens.append(token);new.append(token);trace.append({'position':position,'token':token,'workers':response['workers'],'failures':failed,'seconds':time.monotonic()-t,'steering':response['steering']})
            if token==self.tokenizer.eos_token_id:break
        return {'text':self.tokenizer.decode(new),'token_ids':new,'version':self.version,'method':request.get('method','probability'),'transport':self.args.transport,'seconds':time.monotonic()-began,'trace':trace}

def serve(args):
    service=Service(args);allowed=set(args.allow_client)
    if not allowed:raise ValueError('provide an explicit client certificate CN allowlist')
    class Handler(BaseHTTPRequestHandler):
        protocol_version='HTTP/1.1'
        def do_POST(self):
            self.response_mode='json'
            try:
                kind=self.headers.get('Content-Type','').split(';',1)[0].strip().lower()
                if kind not in (JSON_TYPE,BINARY_TYPE):raise ValueError('unsupported content type')
                self.response_mode='binary' if kind==BINARY_TYPE else 'json'
                if peer_name(self.connection.getpeercert()) not in allowed:self.reply(403,{'error':'unauthorized client identity'});return
                if self.headers.get('Transfer-Encoding'):raise ValueError('chunked requests unsupported')
                n=int(self.headers.get('Content-Length','0'))
                if not 0<n<=MAX_BODY:raise ValueError('invalid body size')
                raw=self.rfile.read(n)
                if len(raw)!=n:raise ValueError('truncated request')
                request=decode_message(raw,kind)
                if not isinstance(request,dict):raise ValueError('JSON object required')
                if not service.lock.acquire(blocking=False):self.reply(503,{'error':'service busy'});return
                try:response=service.handle(self.path,request)
                finally:service.lock.release()
                self.reply(200,response)
            except (ValueError,KeyError,TypeError,OverflowError) as e:self.reply(400,{'error':str(e)[:256]})
            except Exception as e:self.reply(503,{'error':str(e)[:256]})
        def reply(self,status,payload):
            body,kind=encode_message(payload,self.response_mode);self.send_response(status);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
        def log_message(self,fmt,*items):print(json.dumps({'service':args.role,'http':fmt%items,'time':time.time()}),flush=True)
    ctx=tls_context(args.ca,args.cert,args.key,server=True,hybrid=args.require_hybrid)
    class Server(ThreadingHTTPServer):
        daemon_threads=True
        def get_request(self):
            sock,addr=super().get_request();sock.settimeout(15)
            try:return ctx.wrap_socket(sock,server_side=True),addr
            except Exception:sock.close();raise
    server=Server((args.host,args.port),Handler)
    print(json.dumps({'listening':args.port,'role':args.role,'version':service.version,'tls':'TLSv1.3','hybrid_required':args.require_hybrid}),flush=True)
    try:server.serve_forever()
    finally:server.server_close()
