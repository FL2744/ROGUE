# Research evidence through December 11, 2026

Saved numerical reports underlying the [technical paper](../../ROGUE.md) and [research-status guide](../../training/11-research-status.md). These files contain results, identities and protocols, not model weights or corpora.

- `pretraining-*`: final +10B joint continuation, fixed before/after text tests and training-loop counters.
- `wikitext2-*`, `arc-easy-*`, `blimp-results.json`, `aci-results.json`: final/7B benchmark evidence; all final base results exclude SFT and CAA.
- `leaderboard-comparison.json`: dated illustrative peer selection, exclusion flags, source hash, metrics and computed efficiency. Other models were not rerun here. Absence of a flag does not prove benchmark independence.
- `aggregation-pilots.json`: within-study voting comparisons on an earlier SFT checkpoint; different studies use different question sets.
- `architecture-*`: 10M-token added-attention pilot; changed loss objective is an explicit confound.
- `sft-comparison.json`, `replay-comparison.json`: compact 512K SFT/replay results. Reused test sets and prompt formats are disclosed in the paper.
- `concept-audit.json`, `explanatory-sft.json`: candidate and generation probes plus the matched full-model/workers-only explanatory study. Photosynthesis is explicitly taught. Lexical cues are a proxy, not factual-accuracy grading.

Dataset revisions and checkpoint hashes are retained where available. Numeric tables are exploratory, single-run results; repeated prompt wrappers are not independent samples. No public claim of official leaderboard submission is made.
