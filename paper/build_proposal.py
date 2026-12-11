from pathlib import Path
import re,json,html,zipfile
import pymupdf as fitz
ROOT=Path(__file__).resolve().parent
content=json.loads((ROOT/'content.json').read_text())
TITLE=content['title'];SUBTITLE=content['subtitle'];abstract=content['abstract'];blocks=content['blocks'];refs=content['references']
# Diagram creation: original vector drawings, not empirical figures.
blue=(0.12,0.27,0.39); pale=(0.93,0.96,0.98); grey=(0.35,0.39,0.43)
def diagram(name,training=False):
 d=fitz.open(); page=d.new_page(width=720,height=250 if not training else 230)
 def box(x,y,w,h,label):
  page.draw_rect(fitz.Rect(x,y,x+w,y+h),color=blue,fill=pale,width=1)
  page.insert_textbox(fitz.Rect(x+5,y+8,x+w-5,y+h-3),label,fontsize=10,fontname='helv',align=1,color=blue)
 def arrow(a,b):
  page.draw_line(a,b,color=grey,width=1)
  import math
  ang=math.atan2(b[1]-a[1],b[0]-a[0]); s=5
  page.draw_polyline([(b[0]-s*math.cos(ang-.5),b[1]-s*math.sin(ang-.5)),b,(b[0]-s*math.cos(ang+.5),b[1]-s*math.sin(ang+.5))],color=grey,width=1)
 if not training:
  box(10,87,135,66,'Committed tokens\nTokenizer + embedding')
  box(175,87,135,66,'Causal backbone\nShared KV cache')
  for j in range(4):
   y=10+j*52;box(345,y,130,40,'FFN worker '+chr(65+j));arrow((310,120),(345,y+20));arrow((475,y+20),(520,120))
  box(520,77,185,86,'Remote-capable decoder\nOptional per-worker CAA\nHead + average probabilities')
  arrow((145,120),(175,120))
  page.draw_polyline([(615,163),(615,232),(78,232)],color=grey,width=1);arrow((78,232),(78,153))
  page.insert_text((245,224),'Selected token + committed sequence',fontsize=10,color=grey)
 else:
  box(180,8,360,55,'~1B common warm-up from FineWeb 10BT\nShared components + all four branches train')
  box(180,85,360,42,'Freeze shared backbone and decoder')
  arrow((360,63),(360,85))
  for j in range(4):
   x=8+j*180;box(x,163,164,48,'Branch '+chr(65+j)+' trains\n~2.25B unique tokens')
   arrow((360,127),(x+82,163))
  page.insert_text((180,228),'Remaining ~9B tokens split into four disjoint shards',fontsize=10,color=grey)
 d.save(ROOT/'figures'/f'{name}.pdf');page.get_pixmap(matrix=fitz.Matrix(2,2)).save(ROOT/'figures'/f'{name}.png')
diagram('architecture');diagram('training',True)
# Emit equivalent Markdown and LaTeX from one content set.
def esc(s):
 s=s.replace('–','--').replace('—','---').replace('’',"'").replace('“','``').replace('”',"''")
 return ''.join({'&':r'\&','%':r'\%','$':r'\$','#':r'\#','_':r'\_','{':r'\{','}':r'\}','~':r'\textasciitilde{}'}.get(c,c) for c in s)
def prose(s):
 parts=re.split(r'(\[\d+(?:,\d+)*\])',s)
 return ''.join(r'\cite{'+','.join(refs[int(n)-1][0] for n in re.findall(r'\d+',t))+'}' if re.fullmatch(r'\[\d+(?:,\d+)*\]',t) else esc(t) for t in parts)
preamble=(ROOT/'preamble.tex').read_text()
preamble+='\n\\usepackage{tabularx,array}\n\\setlength{\\emergencystretch}{2em}\n'
tex=preamble+'\n\\begin{document}\n\\title{'+esc(TITLE)+'}\n\\subtitle{'+esc(SUBTITLE)+'}\n\\author{William Taggart}\n\\affiliation{\\institution{Modern and Classical Languages and Literatures, Virginia Tech}\\city{Blacksburg}\\state{Virginia}\\country{USA}}\n\\email{wtaggart@vt.edu}\n\\renewcommand{\\shortauthors}{William Taggart}\n\\date{December 11, 2026}\n\\begin{abstract}\n'+esc(abstract)+'\n\\end{abstract}\n\\maketitle\n\\noindent\\textit{Technical report. Research status through December 11, 2026.}\n\n'
md='# '+TITLE+'\n\n*'+SUBTITLE+'*\n\nWilliam Taggart  \nModern and Classical Languages and Literatures, Virginia Tech  \nwtaggart@vt.edu  \nTechnical report · December 11, 2026\n\n## Abstract\n\n'+abstract+'\n\n'
ht=['<h1>'+html.escape(TITLE)+'</h1><p><em>'+html.escape(SUBTITLE)+'</em></p><p>William Taggart · Virginia Tech<br>Technical report · December 11, 2026</p><h2>Abstract</h2><p>'+html.escape(abstract)+'</p>']
nt=nf=0
for b in blocks:
 kind=b[0]
 if kind in ('section','subsection'):
  tex+='\\'+kind+'{'+esc(b[1])+'}\n';md+=('## ' if kind=='section' else '### ')+b[1]+'\n\n';ht+=['<h2>'+html.escape(b[1])+'</h2>']
 elif kind=='p':tex+=prose(b[1])+'\n\n';md+=b[1]+'\n\n';ht+=['<p>'+html.escape(b[1])+'</p>']
 elif kind=='equation':
  tex+='\\begin{equation}\n'+b[1]+'\n\\end{equation}\n\n';md+='$$\n'+b[1].replace(r'\,',r'\thinspace ').replace(r'\!','')+'\n$$\n\n';ht+=['<pre>'+html.escape(b[2])+'</pre>']
 elif kind=='figure':
  nf+=1;tex+='\\begin{figure}[htbp]\n\\centering\\includegraphics[width=\\linewidth]{figures/'+b[1]+'.pdf}\n\\caption{'+esc(b[2])+'}\n\\Description{'+esc(b[2])+'}\n\\end{figure}\n'
  md+='!['+b[2]+'](figures/'+b[1]+'.png)\n\n**Figure '+str(nf)+'.** '+b[2]+'\n\n';ht+=['<figure><img src="figures/'+b[1]+'.png"><figcaption>Figure '+str(nf)+'. '+html.escape(b[2])+'</figcaption></figure>']
 elif kind=='table':
  nt+=1;cap,heads,rows,widths=b[1:];cols=''.join('>{\\raggedright\\arraybackslash}p{'+str(w)+'\\linewidth}' for w in widths)
  tex+='\\begin{table}[htbp]\n\\caption{'+esc(cap)+'}\n\\small\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{'+cols+'}\n\\toprule\n'+' & '.join('\\textbf{'+esc(h)+'}' for h in heads)+r' \\'+ '\n\\midrule\n'
  for row in rows:tex+=' & '.join(esc(s) for s in row)+r' \\'+ '\n'
  tex+='\\bottomrule\n\\end{tabular}\n\\end{table}\n'
  md+='**Table '+str(nt)+'.** '+cap+'\n\n| '+' | '.join(heads)+' |\n| '+' | '.join(['---']*len(heads))+' |\n'+''.join('| '+' | '.join(row)+' |\n' for row in rows)+'\n'
  ht+=['<table><caption>Table '+str(nt)+'. '+html.escape(cap)+'</caption><tr>'+''.join('<th>'+html.escape(h)+'</th>' for h in heads)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(s)+'</td>' for s in row)+'</tr>' for row in rows)+'</table>']
tex+='\\begingroup\n\\small\n\\begin{thebibliography}{99}\n';md+='## References\n\n';ht+=['<h2>References</h2><ol>'];bib=''
for i,(key,authors,year,title,venue,url) in enumerate(refs,1):
 text=f'{authors}. {year}. {title}. {venue}.'
 tex+='\\bibitem{'+key+'} '+esc(text)+' \\url{'+url+'}.\n'
 md+=f'{i}. {authors}. {year}. [{title}]({url}). {venue}.\n\n';ht+=['<li>'+html.escape(text)+' <a href="'+url+'">Source</a></li>']
 bib+='@misc{'+key+',\n  author = {'+authors.replace(', and ',' and ').replace(', ',' and ')+'},\n  title = {{'+title+'}},\n  year = {'+year+'},\n  note = {'+venue+'},\n  url = {'+url+'}\n}\n\n'
tex+='\\end{thebibliography}\n\\endgroup\n';ht+=['</ol>']
citation='William Taggart. 2026. '+TITLE+'. '+SUBTITLE+'. Technical report. Modern and Classical Languages and Literatures, Virginia Tech. https://huggingface.co/will-taggart/ROGUE'
tex+='\\section*{Suggested Citation}\n'+esc(citation)+'\n\\end{document}\n';md+='## Suggested Citation\n\n'+citation+'\n';ht+=['<h2>Suggested Citation</h2><p>'+html.escape(citation)+'</p>']
(ROOT/'ROGUE.tex').write_text(tex);(ROOT/'ROGUE.md').write_text(md);(ROOT/'references.bib').write_text(bib)
(ROOT/'content.json').write_text(json.dumps({'title':TITLE,'subtitle':SUBTITLE,'abstract':abstract,'blocks':blocks,'references':refs},indent=2))
(ROOT/'ROGUE.html').write_text('<!doctype html><meta charset="utf-8"><title>ROGUE technical report</title><style>body{max-width:850px;margin:50px auto;font:17px/1.6 Georgia;color:#202830;padding:0 25px}h1{font-size:30px;line-height:1.2}h2{font-size:23px;margin-top:32px}img{width:100%}table{width:100%;border-collapse:collapse;font-size:15px;margin:22px 0}td,th{border-bottom:1px solid #bbc;padding:8px;text-align:left}caption,figcaption{font-size:14px;text-align:left}pre{white-space:pre-wrap;background:#f2f5f7;padding:15px;font-size:13px}a{color:#174a70}</style>'+''.join(ht))
(ROOT/'PAPER_README.md').write_text('Technical paper: [PDF](ROGUE.pdf) · [LaTeX](ROGUE.tex) · [Markdown](ROGUE.md) · [Source bundle](ROGUE-Source.zip)\n\n# ROGUE: Resilient Output Generation Using Ensembles\n\n*Shared Attention and Independently Trainable Workers for Distributed Language Modeling*\n\nWilliam Taggart · Virginia Tech\n\nTechnical report covering the implemented 98.1M-parameter architecture, nominal 21.1B-token training lineage, external evaluations, small-model comparisons, aggregation and attention pilots, and explanatory fine-tuning with replay. Proposed worker expansion and distributed-resilience studies are distinguished from completed measurements.\n\nBuild the delivered source with `tectonic ROGUE.tex` (a TeX bundle download may be needed on first use). The bibliography is embedded in the TeX for a one-command build; `references.bib` is supplied for reuse. `build_proposal.py` and `content.json` document generation; the TeX and figures are sufficient to build the PDF.\n')
print('Generated',len(md.split()),'words;',len(refs),'references')
