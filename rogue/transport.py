"""Bounded JSON RPC over authenticated TLS 1.3; no tensor pickle on the wire."""
import http.client,json,ssl,threading,time,uuid,math
from urllib.parse import urlsplit

MAX_BODY=2*1024*1024

def tls_context(ca,cert,key,server=False,hybrid=False):
    ctx=ssl.create_default_context(ssl.Purpose.CLIENT_AUTH if server else ssl.Purpose.SERVER_AUTH,cafile=ca)
    ctx.minimum_version=ctx.maximum_version=ssl.TLSVersion.TLSv1_3
    ctx.load_cert_chain(cert,key);ctx.verify_mode=ssl.CERT_REQUIRED
    if server:ctx.options|=ssl.OP_NO_TICKET
    if hybrid:
        # This must raise on unsupported OpenSSL; never silently downgrade.
        ctx.set_ecdh_curve('X25519MLKEM768')
    return ctx

def peer_name(cert):
    names=[v for group in cert.get('subject',()) for k,v in group if k=='commonName']
    if len(names)!=1:raise ValueError('exactly one client identity required')
    return names[0]

class RPC:
    def __init__(self,url,context,timeout=10):
        p=urlsplit(url)
        if p.scheme!='https' or not p.hostname or p.path not in ('','/') or p.username:raise ValueError('use an HTTPS origin without path or credentials')
        self.host=p.hostname;self.port=p.port or 443;self.context=context;self.timeout=timeout;self.local=threading.local()
    def close(self):
        conn=getattr(self.local,'conn',None)
        if conn:conn.close();self.local.conn=None
    def call(self,path,payload):
        body=json.dumps(payload,allow_nan=False).encode()
        if len(body)>MAX_BODY:raise ValueError('request too large')
        conn=getattr(self.local,'conn',None)
        if conn is not None and time.monotonic()-getattr(self.local,'used',0)>10:self.close();conn=None
        if conn is None:conn=http.client.HTTPSConnection(self.host,self.port,context=self.context,timeout=self.timeout);self.local.conn=conn
        try:
            conn.request('POST',path,body,{'Content-Type':'application/json','Content-Length':str(len(body))})
            response=conn.getresponse();raw=response.read(MAX_BODY+1)
            if len(raw)>MAX_BODY:raise ValueError('response too large')
            result=json.loads(raw)
            if response.status!=200:raise RuntimeError(result.get('error',f'HTTP {response.status}'))
            self.local.used=time.monotonic()
            return result
        except Exception:
            self.close();raise

class ReplayGuard:
    def __init__(self,limit=8192):self.ids={};self.lock=threading.Lock();self.limit=limit
    def accept(self,request):
        rid=request.get('request_id');stamp=request.get('timestamp')
        if not isinstance(rid,str) or len(rid)>128 or not isinstance(stamp,(float,int)) or not math.isfinite(stamp) or abs(time.time()-stamp)>120:raise ValueError('invalid/stale request')
        with self.lock:
            now=time.monotonic();self.ids={k:v for k,v in self.ids.items() if now-v<240}
            if rid in self.ids:raise ValueError('duplicate request')
            if len(self.ids)>=self.limit:raise ValueError('replay window full; retry later')
            self.ids[rid]=now

def envelope(version,**kwargs):return {'request_id':str(uuid.uuid4()),'timestamp':time.time(),'version':version,**kwargs}
