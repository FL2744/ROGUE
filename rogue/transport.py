"""Bounded JSON / binary FP32 RPC over authenticated TLS 1.3; no tensor pickle on the wire."""
import http.client,json,ssl,threading,time,uuid,math,struct
from urllib.parse import urlsplit

MAX_BODY=2*1024*1024

JSON_TYPE='application/json'
BINARY_TYPE='application/vnd.rogue.fp32'
MAGIC=b'RGF1'
MAX_HEADER=128*1024

def encode_message(message,mode='json'):
    if mode=='json':
        body=json.dumps(message,allow_nan=False).encode()
        kind=JSON_TYPE
    elif mode=='binary':
        chunks=[];descriptors=[]
        def pack(value):
            if isinstance(value,dict):
                if '__rogue_tensor__' in value:raise ValueError('reserved tensor marker')
                result={}
                for key,item in value.items():
                    if key=='hidden':
                        if not isinstance(item,list) or not item:raise ValueError('vector required')
                        if len(item)>MAX_BODY//4:raise ValueError('vector too large')
                        if any(type(x) not in (int,float) or not math.isfinite(x) or abs(x)>1e6 for x in item):raise ValueError('invalid vector')
                        index=len(chunks);chunk=struct.pack('<'+'f'*len(item),*item)
                        chunks.append(chunk);descriptors.append({'dtype':'float32','shape':[len(item)],'nbytes':len(chunk)})
                        result[key]={'__rogue_tensor__':index}
                    else:result[key]=pack(item)
                return result
            if isinstance(value,list):return [pack(x) for x in value]
            return value
        header=json.dumps({'message':pack(message),'tensors':descriptors},allow_nan=False,separators=(',',':')).encode()
        if len(header)>MAX_HEADER:raise ValueError('metadata too large')
        body=MAGIC+struct.pack('!I',len(header))+header+b''.join(chunks);kind=BINARY_TYPE
    else:raise ValueError('unknown transport mode')
    if len(body)>MAX_BODY:raise ValueError('message too large')
    return body,kind

def decode_message(body,content_type):
    if len(body)>MAX_BODY:raise ValueError('message too large')
    kind=content_type.split(';',1)[0].strip().lower()
    if kind==JSON_TYPE:
        result=json.loads(body)
    elif kind==BINARY_TYPE:
        if len(body)<8 or body[:4]!=MAGIC:raise ValueError('invalid binary frame')
        size=struct.unpack('!I',body[4:8])[0]
        if not 0<size<=MAX_HEADER or 8+size>len(body):raise ValueError('invalid metadata length')
        header=json.loads(body[8:8+size])
        if not isinstance(header,dict) or set(header)!={'message','tensors'} or not isinstance(header['tensors'],list):raise ValueError('invalid metadata')
        vectors=[];offset=8+size
        for desc in header['tensors']:
            if not isinstance(desc,dict) or set(desc)!={'dtype','shape','nbytes'}:raise ValueError('invalid tensor descriptor')
            shape=desc['shape']
            if desc['dtype']!='float32' or not isinstance(shape,list) or len(shape)!=1 or type(shape[0])!=int or not 0<shape[0]<=MAX_BODY//4:raise ValueError('invalid dtype or shape')
            n=shape[0]*4
            if type(desc['nbytes'])!=int or desc['nbytes']!=n or offset+n>len(body):raise ValueError('invalid tensor byte count')
            values=list(struct.unpack('<'+'f'*shape[0],body[offset:offset+n]));offset+=n
            if any(not math.isfinite(x) or abs(x)>1e6 for x in values):raise ValueError('invalid vector')
            vectors.append(values)
        if offset!=len(body):raise ValueError('trailing binary data')
        used=set()
        def unpack(value,key=None):
            if isinstance(value,dict):
                if '__rogue_tensor__' in value:
                    index=value['__rogue_tensor__']
                    if key!='hidden' or len(value)!=1 or type(index)!=int or not 0<=index<len(vectors) or index in used:raise ValueError('invalid tensor reference')
                    used.add(index);return vectors[index]
                return {k:unpack(v,k) for k,v in value.items()}
            if isinstance(value,list):return [unpack(x) for x in value]
            return value
        result=unpack(header['message'])
        if len(used)!=len(vectors):raise ValueError('unused tensor payload')
    else:raise ValueError('unsupported content type')
    if not isinstance(result,dict):raise ValueError('message object required')
    return result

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
    def __init__(self,url,context,timeout=10,mode='json',fingerprint=None):
        if mode not in ('json','binary'):raise ValueError('unknown transport mode')
        self.mode=mode;self.fingerprint=fingerprint
        if fingerprint is not None and (not isinstance(fingerprint,str) or len(fingerprint)!=64 or any(c not in '0123456789abcdef' for c in fingerprint)):raise ValueError('invalid certificate fingerprint')
        p=urlsplit(url)
        if p.scheme!='https' or not p.hostname or p.path not in ('','/') or p.username or p.password or p.query or p.fragment:raise ValueError('use an HTTPS origin without path or credentials')
        self.host=p.hostname;self.port=p.port or 443;self.context=context;self.timeout=timeout;self.local=threading.local()
    def close(self):
        conn=getattr(self.local,'conn',None)
        if conn:conn.close();self.local.conn=None
    def call(self,path,payload):
        body,content_type=encode_message(payload,self.mode)
        if len(body)>MAX_BODY:raise ValueError('request too large')
        conn=getattr(self.local,'conn',None)
        if conn is not None and time.monotonic()-getattr(self.local,'used',0)>10:self.close();conn=None
        if conn is None:conn=http.client.HTTPSConnection(self.host,self.port,context=self.context,timeout=self.timeout);self.local.conn=conn
        try:
            if conn.sock is None:
                conn.connect()
                if self.fingerprint is not None:
                    import hashlib,hmac
                    if not hmac.compare_digest(hashlib.sha256(conn.sock.getpeercert(binary_form=True)).hexdigest(),self.fingerprint):raise ValueError('server certificate fingerprint mismatch')
            conn.request('POST',path,body,{'Content-Type':content_type,'Content-Length':str(len(body))})
            response=conn.getresponse();raw=response.read(MAX_BODY+1)
            if len(raw)>MAX_BODY:raise ValueError('response too large')
            result=decode_message(raw,response.getheader('Content-Type',''))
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
