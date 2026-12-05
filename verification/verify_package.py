from pathlib import Path
import json,re,zipfile,hashlib
import pymupdf as fitz
r=Path(__file__).resolve().parent.parent
content=json.loads((r/'content.json').read_text())
corroboration={
 'transformer':'https://proceedings.neurips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html',
 'mbt':'https://github.com/GaotangLi/Multi-Branch-Transformer (author repository; not independent peer review); supplied v1 PDF read locally, sections 2–4 and Table 1',
 'moe':'https://dblp.org/rec/conf/iclr/ShazeerMMDLHD17.html (metadata only); OpenReview blocked by browser challenge',
 'switch':'https://arxiv.org/abs/2101.03961; https://jmlr.org/papers/volume23/21-0998/21-0998.pdf',
 'ensemble':'https://proceedings.neurips.cc/paper_files/paper/2017/hash/9ef2ed4b7fd2c810847ffa5fa85bce38-Abstract.html',
 'petals':'https://arxiv.org/abs/2209.01188; https://arxiv.org/html/2209.01188v2 (Internet collaboration and internal structure)',
 'calibration':'https://arxiv.org/abs/1706.04599; https://proceedings.mlr.press/v70/guo17a/guo17a.pdf',
 'glu':'https://arxiv.org/html/2002.05202v1 (same source, not independent corroboration); no independent metadata record established',
 'fineweb':'https://proceedings.neurips.cc/paper_files/paper/2024/file/370df50ccfdf8bde18f8f9c2d9151bda-Paper-Datasets_and_Benchmarks_Track.pdf',
 'chinchilla':'https://proceedings.neurips.cc/paper_files/paper/2022/file/c1e2faff6f588870935f114ebe04a3e5-Paper-Conference.pdf',
 'flash':'https://proceedings.neurips.cc/paper_files/paper/2022/hash/67d57c32e20fd0a7a302cb81d36e40d5-Abstract-Conference.html',
 'dataset':'FineWeb paper and official card; sample-10BT is approximately 10B GPT-2 tokens and 27.6GB. Mutable card, revision to be pinned before training.',
 'allocation':'Cross-check: ARC May 2025 changes. FAQ still has old 1M wording; proposal follows allocation page 2M per PI across projects.',
 'billing':'ARC partition examples and table conflict in older prose. Use table only for provisional calculation; confirm live TRESBillingWeights.',
 'gpu':'NVIDIA A100 white paper used for BF16 specifications; ARC used for cluster/device identity only.',
 'a100':'https://www.nvidia.com/en-us/data-center/a100/?ncid=no-ncid; dense 312 versus sparse 624 TFLOP/s. No application performance evidence.',
 'policy':'ARC FAQ cross-check for walltime; precise live preemption grace period not established and not assumed.'}
claims={
 'transformer':'Attention/positionwise FFN separation; architecture section read.',
 'mbt':'Shared/branched stacks, normalized concat fusion, small MoE scale, fusion ablation, single-H200 limits. Not evidence for ROGUE effectiveness.',
 'moe':'Sparse gated FFN experts, supported by arXiv abstract; no full-text numerical claim used.',
 'switch':'Token routing and sparse activation; abstract/full-text opening checked. JMLR 2022 version reconciled with 2021 preprint.',
 'ensemble':'Probability averaging, section 2.4 explicitly checked; ensemble benefits do not transfer automatically to shared-backbone workers.',
 'petals':'Collaborative internet inference with remote model blocks; no claim that it implements the proposed FFN architecture.',
 'calibration':'Held-out temperature scaling as an ablation; not a claim that this model is calibrated.',
 'glu':'SwiGLU definition in equations 5–6; design option, no imported benchmark claim.',
 'fineweb':'Broad web corpus and documented filtering/deduplication; not conflated with FineWeb-Edu.',
 'chinchilla':'Fixed-compute data/parameter allocation; no guarantee of optimal token ratio for this architecture.',
 'flash':'IO-aware exact attention can alter runtime; no benchmark transferred to ARC.',
 'dataset':'Official sample size and tokenizer-dependent token count.',
 'allocation':'2M units/month per PI, shared among subsidized allocations.',
 'billing':'100 A100 + 8 CPU + 8 RAM = 116 SU/hour under stated table assumptions.',
 'gpu':'A100 80GB on TinkerCliffs; no measured training rate.',
 'a100':'Dense BF16 tensor peak 312 TFLOP/s, not effective model throughput.',
 'policy':'Preemptable zero billing, interruption/requeue, short QoS double rate.'}
corroboration.update({
'mlkem':'FIPS 203 primary PDF and DOI https://doi.org/10.6028/NIST.FIPS.203 resolved; NIST 2024 finalized-standards announcement corroborates. Landing page intermittently inaccessible.',
'hybridtls':'https://datatracker.ietf.org/doc/rfc10024/ cross-checked with RFC Editor; August 2026 Proposed Standard; same IETF provenance.',
'openssl':'Versioned OpenSSL 3.5 manual HISTORY and upstream SSL_CONF_cmd documentation; library support is not a test of a future RPC runtime.',
'mldsa':'Primary FIPS 204 PDF title, DOI and abstract checked; NIST finalized-standards announcement corroborates. DOI/landing-page access failed in this pass.',
 'tls13':'RFC Editor primary record, protocol abstract and early-data replay limitations; authoritative standard, no independent implementation validation.'})
claims.update({
'mlkem':'ML-KEM establishes shared secrets; NIST FIPS 203, August 13, 2024.',
'hybridtls':'Standardized hybrid TLS groups including X25519MLKEM768; not full post-quantum authentication.',
'openssl':'Hybrid groups introduced in OpenSSL 3.5; deployment still must enforce and verify negotiation.',
'mldsa':'ML-DSA is a post-quantum signature standard; a complete TLS/PKI profile remains unspecified future work.',
 'tls13':'TLS transport and early-data replay distinction; persistent connections and disabled resumption are proposed policies.'})
corroboration.update({'caa':'ACL Anthology metadata and arXiv:2312.06681 cross-checked; published ACL author name used.','affector':'Local AFFECTOR-ARC engine/steering.py and project README inspected; HF repository identity verified by API.'})
claims.update({'caa':'Mean paired activation differences and signed inference-time additions; no transfer of efficacy claims to ROGUE.','affector':'RMS-normalized matched-pair calibration and bounded activation displacement; different injection site in ROGUE.'})
corroboration.update({'btm': 'arXiv abstract and PDF metadata agree; these are the same provenance, not independent corroboration.', 'btx': 'arXiv abstract and PDF metadata agree; OpenReview full-text access blocked by browser challenge. Cited as 2024 preprint.', 'adapterfusion': 'ACL Anthology publication and arXiv:2005.00247 cross-checked; published 2021 version used instead of 2020 submission date.', 'upcycling': 'arXiv metadata and PDF agree; PDF explicitly states ICLR 2023. Published PDF author Carlos Riquelme used; arXiv expands surname to Riquelme Ruiz.', 'upcyclingcost': 'PMLR proceedings record and provided BibTeX agree; same provenance. Linked raw PDF inaccessible in browser; no independent metadata record established.'})
claims.update({'btm': 'Abstract and introduction: independent full-model experts, domain specialization and poor random-partition comparison; no ROGUE result inferred.', 'btx': 'Abstract and introduction: independent specialist training, FFN assembly, other-weight averaging and learned token routing.', 'adapterfusion': 'Abstract and PDF: two-stage adapter learning and composition; NLU evidence, not an autoregressive scaling result.', 'upcycling': 'Abstract and introduction: initialize MoE from dense checkpoint and continue training; not a frozen-interface worker experiment.', 'upcyclingcost': 'Publisher abstract only: improved quality can accompany increased inference cost. No numerical result imported.'})
corroboration['weightspace']='Author-hosted article metadata and full experimental descriptions checked December 4, 2026. Blog report; no independent replication or peer-reviewed publication established.'
claims['weightspace']='Experiments 8 and additional Gemma test: targeted loop repair versus unestablished reasoning gain. Used as motivation for a proposed experiment, not evidence of ROGUE efficacy.'
corroboration.update({'ipfscli':'Official Kubo RPC reference and pin-files guide cross-checked; same project provenance, not independent research. Offline Kubo 0.43.1 exercised add/cat and pin behavior. Accessed December 5, 2026.','ipfscid':'Official content-addressing guide and linked CID inspector explanations; same provenance. No independent experimental claim. Accessed December 5, 2026.'})
claims.update({'ipfscli':'Component artifact publication/retrieval and retention semantics; not computation or a live peer registry.','ipfscid':'Content identifiers address content, not endpoints, and are distinct from raw file hashes.'})
notes=['# Source verification record','Original sources accessed December 3, 2026; scaling literature and ARC GPU guide checked December 4, 2026. Prototype throughput is measured; worker-scaling quality and larger-model runtimes remain proposed or extrapolated. Implementation baseline: commit 0c352ab; configs/rogue-100m.json and training/07-benchmark-results.md.','Identity/metadata, corroboration/resolution, and claim relevance are recorded separately. Where independent corroboration or full text was unavailable, the limitation is explicit. The linked private ChatGPT conversation was inaccessible; the supplied conversation and PDF guided the proposal.']
for n,ref in enumerate(content['references'],1):
 key,authors,year,title,venue,url=ref
 notes += [f'## [{n}] {key}',f'Identity: {authors}. {year}. {title}. {venue}.',f'Primary: {url}',f'Corroboration/resolution: {corroboration[key]}',f'Claim/access scope: {claims[key]}']
(r/'verification'/'Sources.md').write_text('\n\n'.join(notes)+'\n')
md=(r/'ROGUE.md').read_text();tex=(r/'ROGUE.tex').read_text();body=md.split('## References')[0]
nrefs=len(content['references'])
assert nrefs==32
used={int(n) for group in re.findall(r'\[(\d+(?:,\d+)*)\]',body) for n in group.split(',')}
assert used==set(range(1,nrefs+1)),used
assert len(re.findall(r'\\bibitem\{',tex))==nrefs
for target in re.findall(r'!\[[^\]]*\]\(([^)]+)\)',md):assert (r/target).exists()
assert md.index('## AI Disclosure')<md.index('## References')<md.index('## Suggested Citation')
assert '/Users/' not in tex
pdf=fitz.open(r/'ROGUE.pdf');assert len(pdf)>=7
text='\n'.join(p.get_text() for p in pdf);assert 'SUGGESTED CITATION' in text
assert 'William Taggart and William Taggart' not in text
log=(r/'verification'/'build-output.txt').read_text()
assert not re.search(r'Overfull|Undefined control|undefined references|Missing character',log)
for i,p in enumerate(pdf):p.get_pixmap(matrix=fitz.Matrix(1.5,1.5)).save(r/'verification'/f'page-{i+1}.png')
for start in range(0,len(pdf),4):
 sheet=fitz.open();p=sheet.new_page(width=1224,height=1584)
 for j in range(start,min(start+4,len(pdf))):
  k=j-start;p.show_pdf_page(fitz.Rect((k%2)*612,(k//2)*792,(k%2+1)*612,(k//2+1)*792),pdf,j)
 p.get_pixmap(matrix=fitz.Matrix(.85,.85)).save(r/'verification'/f'sheet-{start//4+1}.png')
(r/'verification'/'Checks.md').write_text('# Verification\n\nPDF built with Tectonic from the delivered TeX. No overfull boxes, missing characters, or unresolved references reported. All pages inspected visually via rendered contact sheets; final page inspected at higher resolution. Two original diagrams and one native Chat screenshot, benchmark tables, thirty-two bibliography entries. Citation numbers and required closing-section order checked across Markdown and TeX. Local image targets exist. Markdown received structural checks and GitHub hosted rendering inspection; Hugging Face bytes were checked, but its hosted Markdown rendering was not exercised. Markdown omits negative thin spacing and spells out thinspace to avoid escaped punctuation becoming literal punctuation on GitHub. HTML is a convenience preview with plain-text equation fallbacks. Source archive dependencies are relative; original third-party PDF is not bundled. These paper checks do not validate model behavior. Prototype checks and actual ARC throughput are recorded in VALIDATION.md and training/07-benchmark-results.md.\n')
files=['ROGUE.pdf','ROGUE.tex','ROGUE.md','ROGUE.html','references.bib','preamble.tex','PAPER_README.md','build_proposal.py','content.json','verification/Sources.md','verification/Checks.md','verification/verify_package.py']
files += [str(p.relative_to(r)) for p in (r/'figures').iterdir()]
with zipfile.ZipFile(r/'ROGUE-Source.zip','w',zipfile.ZIP_DEFLATED) as z:
 for name in files:z.write(r/name,name)
with zipfile.ZipFile(r/'ROGUE-Source.zip') as z:
 assert z.testzip() is None
 out=r/'verification'/'rebuild';out.mkdir(exist_ok=True)
 for name in ['ROGUE.tex']+[n for n in files if n.startswith('figures/')]:z.extract(name,out)
print(f'Validated {len(pdf)} pages, {nrefs} cited references, figures, section order, TeX log, and ZIP integrity.')
