Technical paper: [PDF](ROGUE.pdf) · [LaTeX](ROGUE.tex) · [Markdown](ROGUE.md) · [Source bundle](ROGUE-Source.zip)

# ROGUE: Resilient Output Generation Using Ensembles

*Shared Attention and Independently Trainable Workers for Distributed Language Modeling*

William Taggart · Virginia Tech

Technical report covering the implemented 98.1M-parameter architecture, nominal 21.1B-token training lineage, external evaluations, small-model comparisons, aggregation and attention pilots, and explanatory fine-tuning with replay. Proposed worker expansion and distributed-resilience studies are distinguished from completed measurements.

Build the delivered source with `tectonic ROGUE.tex` (a TeX bundle download may be needed on first use). The bibliography is embedded in the TeX for a one-command build; `references.bib` is supplied for reuse. `build_proposal.py` and `content.json` document generation; the TeX and figures are sufficient to build the PDF.
