"""File-based desktop inference jobs; plain-text chat is not instruction tuning."""
import json, math, time
from pathlib import Path
import torch
from .artifacts import load_model, verify
from .tokenizer import load_tokenizer
from .model import aggregate
from .steering import Steering

def prompt_for(request):
    if request.get('mode') == 'completion':
        prompt=request.get('prompt')
        if not isinstance(prompt,str) or not prompt.strip():raise ValueError('A nonempty prompt is required')
        return prompt
    if request.get('mode') != 'chat':raise ValueError('mode must be chat or completion')
    messages=request.get('messages',[])
    if not isinstance(messages,list) or not messages:raise ValueError('Chat needs messages')
    parts=[]
    system=request.get('system','')
    if not isinstance(system,str):raise ValueError('Invalid system text')
    if system.strip():parts.append('System: '+system.strip())
    for i,m in enumerate(messages):
        role='user' if i%2==0 else 'assistant'
        if m.get('role')!=role or not isinstance(m.get('content'),str) or not m['content'].strip():raise ValueError('Chat must alternate user/assistant and contain nonempty text')
        parts.append(role.title()+': '+m['content'])
    if messages[-1]['role']!='user':raise ValueError('Chat must end with user')
    return '\n\n'.join(parts)+'\n\nAssistant:'

@torch.inference_mode()
def run_request(args,request_override=None,backend=None):
    output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():raise ValueError('Output already exists')
    request=request_override if request_override is not None else json.loads(Path(args.request).read_text());started=time.monotonic()
    try:
        prompt=prompt_for(request)
        n=request.get('max_tokens',64);temp=request.get('temperature',0.);top=request.get('top_p',.95);seed=request.get('seed',42)
        if type(n)!=int or not 1<=n<=512:raise ValueError('max_tokens must be 1–512')
        if not isinstance(temp,(int,float)) or not math.isfinite(temp) or not 0<=temp<=2:raise ValueError('temperature must be 0–2')
        if not isinstance(top,(int,float)) or not math.isfinite(top) or not 0<top<=1:raise ValueError('top_p must be >0 and <=1')
        if type(seed)!=int or not 0<=seed<2**32:raise ValueError('seed must be uint32')
        strength=request.get('strength',0.);budget=request.get('budget',.2)
        if not math.isfinite(strength) or abs(strength)>10 or not math.isfinite(budget) or not 0<=budget<=2:raise ValueError('Invalid steering controls')
        torch.set_num_threads(args.threads);torch.manual_seed(seed)
        model=backend.model if backend is not None else load_model(args.model,args.device).eval();tok=load_tokenizer(model.config);version=backend.version if backend is not None else verify(args.model)['version']
        ids=tok.encode(prompt,add_special_tokens=False);prompt_count=len(ids)
        if not ids or len(ids)+n>model.config.max_seq:raise ValueError(f'Prompt has {len(ids)} tokens; prompt + {n} output tokens must fit context {model.config.max_seq}. Start a new chat or shorten the input.')
        basis=Steering(request['basis'],version,model.config.width,model.config.branches) if strength else None
        torch.manual_seed(seed)  # Sampling must not depend on component construction order.
        new=[];cache=None;reason='length';text=''
        for _ in range(n):
            h,cache=model.context(torch.tensor([ids if cache is None else [ids[-1]]],device=args.device),cache)
            logits=[]
            outputs=backend.outputs(h[:,-1:],len(ids)-1) if backend is not None else [(i,w(h[:,-1:])) for i,w in enumerate(model.workers)]
            for i,z in outputs:
                z=basis.apply(z,i,strength,budget)[0] if basis else z;logits.append(model.decoder(z))
            lp=aggregate(logits)[0,-1].float()
            if temp==0:token=int(lp.argmax())
            else:
                probs=torch.softmax(lp/temp,dim=-1);values,indices=probs.sort(descending=True)
                remove=values.cumsum(0)-values>=top;values[remove]=0;values/=values.sum()
                token=int(indices[torch.multinomial(values,1)])
            new.append(token);ids.append(token)
            if token==tok.eos_token_id:reason='eos';text=tok.decode(new[:-1]);break
            text=tok.decode(new)
            if request['mode']=='chat':
                stops=[text.find(x) for x in ['\nUser:','\n\nUser:','\nSystem:','\n\nSystem:'] if x in text]
                if stops:text=text[:min(stops)];reason='role_boundary';break
        result={'status':'complete','request_id':request.get('id'),'mode':request['mode'],'text':text,'token_ids':new,'prompt_tokens':prompt_count,'generated_tokens':len(new),'finish_reason':reason,'model_version':version,'seconds':time.monotonic()-started,'temperature':temp,'top_p':top,'seed':seed,'strength':strength,'budget':budget,'basis_sha256':basis.digest if basis else None}
        if backend is not None:result.update(backend.report())
    except Exception as e:
        result={'status':'failed','request_id':request.get('id'),'error':str(e)}
        if backend is not None:result.update(backend.report())
        temporary=output.with_suffix('.tmp');temporary.write_text(json.dumps(result,indent=2));temporary.replace(output)
        raise
    temporary=output.with_suffix('.tmp');temporary.write_text(json.dumps(result,indent=2));temporary.replace(output);print(json.dumps(result))
