import json,struct
import pytest,torch
from rogue.transport import encode_message,decode_message,BINARY_TYPE,MAX_BODY,MAGIC

def frame(header,payload):
    h=json.dumps(header).encode();return MAGIC+struct.pack('!I',len(h))+h+payload

def test_exact_fp32_roundtrip_and_size():
    torch.manual_seed(17);values=torch.randn(512).tolist();values[:3]=[0.,-0.,1.1754943508222875e-38]
    obj={'version':'test','hidden':values,'outputs':[{'worker':0,'hidden':values}]}
    binary,kind=encode_message(obj,'binary');text,_=encode_message(obj,'json')
    got=decode_message(binary,kind)
    assert got==decode_message(text,'application/json')
    assert struct.pack('<512f',*got['hidden'])==struct.pack('<512f',*values)
    assert len(binary)<len(text)
    size=struct.unpack('!I',binary[4:8])[0];assert len(binary)-8-size==4096

@pytest.mark.parametrize('damage',['magic','truncated','trailing','dtype','shape','bytes','nan','unused','reference','header'])
def test_reject_malformed_binary(damage):
    body,_=encode_message({'hidden':[1.,2.]},'binary');size=struct.unpack('!I',body[4:8])[0]
    h=json.loads(body[8:8+size]);payload=body[8+size:]
    if damage=='magic':body=b'BAD!'+body[4:]
    elif damage=='truncated':body=body[:-1]
    elif damage=='trailing':body+=b'x'
    elif damage=='header':body=MAGIC+struct.pack('!I',MAX_BODY)+b'{}'
    else:
        if damage=='dtype':h['tensors'][0]['dtype']='float16'
        if damage=='shape':h['tensors'][0]['shape']=[True]
        if damage=='bytes':h['tensors'][0]['nbytes']=4
        if damage=='nan':payload=struct.pack('<ff',float('nan'),2.)
        if damage=='unused':h['message']={}
        if damage=='reference':h['message']['hidden']['__rogue_tensor__']=1
        body=frame(h,payload)
    with pytest.raises(ValueError):decode_message(body,BINARY_TYPE)

def test_limits_and_unsupported_format():
    with pytest.raises(ValueError):decode_message(b'x'*(MAX_BODY+1),BINARY_TYPE)
    with pytest.raises(ValueError):decode_message(b'{}','application/octet-stream')
    with pytest.raises(ValueError):encode_message({'hidden':[float('inf')]},'binary')
    with pytest.raises(ValueError):encode_message({'hidden':[True]},'binary')
