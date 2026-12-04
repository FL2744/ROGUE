#!/usr/bin/env python3
"""Publish only the release allowlist. Never uploads environments or run data."""
from pathlib import Path
import argparse,hashlib,json
from huggingface_hub import HfApi,CommitOperationAdd
p=argparse.ArgumentParser();p.add_argument('--repo',default='will-taggart/ROGUE');p.add_argument('--dry-run',action='store_true');a=p.parse_args();root=Path(__file__).resolve().parents[1]
roots=['README.md','LICENSE','THIRD_PARTY.md','VALIDATION.md','RELEASE_STATUS.md','pyproject.toml','.gitignore','ROGUE.pdf','ROGUE.md','ROGUE.tex','ROGUE.html','ROGUE-Source.zip','references.bib','preamble.tex','build_proposal.py','content.json','PAPER_README.md']
files=[root/name for name in roots]
for directory in ['rogue','configs','tests','scripts','training','assets','macos','downloads','paper','figures']:
 for f in (root/directory).rglob('*'):
  rel=f.relative_to(root)
  if not f.is_file() or f.is_symlink() or any(x in {'.build','dist','__pycache__','.DS_Store','.swiftpm'} for x in rel.parts):continue
  if f.suffix in {'.key','.pem','.p12','.pyc','.pt','.bin','.safetensors'}:raise ValueError(f'unexpected release file: {rel}')
  files.append(f)
files += [root/'verification'/name for name in ['Sources.md','Checks.md','verify_package.py']]
files=sorted(set(files));manifest={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
(root/'verification/release-files.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('Release files:',len(files),'bytes:',sum(f.stat().st_size for f in files))
if a.dry_run:
 print('\n'.join(manifest));raise SystemExit
api=HfApi();info=api.model_info(a.repo);assert not info.private,'Target must already be public'
result=api.create_commit(repo_id=a.repo,repo_type='model',commit_message='Release ROGUE 0.2.0: native chat and completions, ARC benchmarks, updated proposal and notarized macOS app',operations=[CommitOperationAdd(path_in_repo=str(f.relative_to(root)),path_or_fileobj=str(f)) for f in files])
print(result.commit_url)
(root/'verification/published.json').write_text(json.dumps({'repo':a.repo,'commit':result.oid,'url':result.commit_url},indent=2))
