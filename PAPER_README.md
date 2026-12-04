Technical paper: [PDF](ROGUE.pdf) · [LaTeX](ROGUE.tex) · [Markdown](ROGUE.md) · [Source bundle](ROGUE-Source.zip)

# ROGUE: Resilient Output Generation Using Ensembles

*Shared Attention and Independently Trainable Workers for Distributed Language Modeling*

William Taggart · Virginia Tech

Research proposal for shared contextual processing, independent FFN workers, and probability voting, including worker-count scaling, collaborative worker development, a proposed weight-space programming experiment, related research, and conditional larger-model compute budgets. The paper describes the research design; prototype implementation and validation are documented separately in the project README.

Build the delivered source with `tectonic ROGUE.tex` (a TeX bundle download may be needed on first use). The bibliography is embedded in the TeX for a one-command build; `references.bib` is supplied for reuse. `build_proposal.py` and `content.json` document generation; the TeX and figures are sufficient to build the PDF.
