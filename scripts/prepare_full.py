"""Run the pinned corpus preparation with progress and a completion sentinel."""
import argparse,json,time,os
from pathlib import Path
from types import SimpleNamespace
from rogue import data

def main():
    p=argparse.ArgumentParser();p.add_argument('--campaign',required=True);a=p.parse_args();root=Path(a.campaign).resolve();spec=json.loads((root/'campaign.json').read_text())
    target=root/'data';status=root/'preparation-status.json';start=time.monotonic();count=0
    def record(state,**more):
        sizes={f.stem:f.stat().st_size//2 for f in target.glob('*.bin')} if target.exists() else {}
        item={'state':state,'documents_seen':count,'tokens_written':sum(sizes.values()),'streams':sizes,'elapsed_seconds':time.monotonic()-start,**more}
        tmp=status.with_suffix('.tmp');tmp.write_text(json.dumps(item,indent=2));tmp.replace(status);print(json.dumps(item),flush=True)
    if (target/'manifest.json').exists():
        record('already_prepared');return
    if target.exists():raise RuntimeError('Partial data directory exists; preserve/rename it and restart preparation into a new data directory. Do not treat it as complete.')
    original=data.documents
    def progress(args):
        nonlocal count
        last=time.monotonic()
        for text in original(args):
            count+=1;yield text
            if time.monotonic()-last>=30:record('preparing');last=time.monotonic()
    data.documents=progress
    args=SimpleNamespace(config=str(root/'source/configs/rogue-100m.json'),input=None,revision=spec['dataset_revision'],text_column='text',output=str(target),seed=42,validation=.01,warmup=.10,overlap=0.,max_tokens=0)
    try:record('starting');data.prepare(args);record('complete')
    except Exception as e:record('failed',error=str(e));raise
if __name__=='__main__':main()
