from pathlib import Path
import json,re,zipfile
r=Path(__file__).resolve().parents[1]
d=json.loads((r/'content.json').read_text());md=(r/'ROGUE.md').read_text();tex=(r/'ROGUE.tex').read_text()
used={int(n) for group in re.findall(r'\[(\d+(?:,\d+)*)\]',md.split('## References')[0]) for n in group.split(',')}
assert used==set(range(1,len(d['references'])+1))
assert tex.count('\\bibitem{')==len(d['references'])
assert md.index('## AI Disclosure')<md.index('## References')<md.index('## Suggested Citation')
for name in re.findall(r'!\[[^\]]*\]\(([^)]+)\)',md):assert (r/name).is_file(),name
assert '/Users/' not in tex
archive=r/'ROGUE-Source.zip'
if not archive.exists():archive=r/'Source.zip'
with zipfile.ZipFile(archive) as z:
 assert z.testzip() is None
 assert all(n in z.namelist() for n in ['ROGUE.tex','ROGUE.pdf','content.json','references.bib','preamble.tex'])
print('References, figure paths, section order and source ZIP passed.')
