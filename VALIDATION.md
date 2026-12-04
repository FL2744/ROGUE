# Validation record

## Original ROGUE 0.1.0 checks

## Completed locally

- Python unit/integration suite: **11 tests passed**. Causal full-sequence and incremental KV outputs agree; future tokens do not affect earlier outputs; arithmetic probability aggregation is distinct from logit averaging; a single worker reduces correctly; empty worker sets fail explicitly.
- Component safetensors round-trip and corruption rejection; a worker deploys with only its own weights, config and manifest.
- Frozen shared components remain unchanged during independent worker training.
- Deterministic corpus routing keeps identical text in one split; validation is separate.
- CAA: exact zero-strength bypass, opposite signed displacement, RMS cap and model-version rejection.
- CPU interruption/resume: model weights after resumed training exactly match the uninterrupted fixture run; optimizer and data positions restore.
- Real TLS 1.3 component processes: successful generation, three killed workers with one survivor, explicit failure after all workers stop, unauthorized client rejection, incompatible model rejection and TLS 1.2 rejection.
- Full tiny workflow: JSONL preparation, shared warm-up, four independent worker runs, merge, CAA calibration, all 15 subset NLL evaluations, local generation and 15-subset TLS experiment with steering. Outputs from this untrained-scale fixture are not useful language.
- Real pinned GPT-2 tokenizer downloaded and round-tripped successfully. Configuration count: 98,100,224 unique parameters.
- Native Swift app builds. Script-generation checks cover eight actions, shell syntax, branch-specific data selection, shell quoting and scheduler-field validation. Connection and CAA screens inspected from actual app-window captures in light/dark modes. Interactive SSH/Duo and live Slurm submission were not exercised against ARC.
- Proposal: CAA section and diagram added, 24 references, synchronized PDF/TeX/Markdown/source archive, no unresolved references/overfull boxes, visually inspected pages and clean source rebuild.
- Apple Developer ID signing, notarization acceptance, ticket stapling and Gatekeeper assessment: see [release status](RELEASE_STATUS.md).

## Local environment

Apple Silicon macOS; Python 3.14.10; PyTorch 2.15.0 CPU; Transformers 4.57.6; OpenSSL 4.1.0. Runtime behavior may differ on Linux/CUDA. The ARC bootstrap uses a separately documented PyTorch 2.6.0 CUDA 12.4 wheel with Python 3.11/3.12 and must be validated there before full training. `pip freeze` is recorded by the installer for each actual deployment.

## Not yet validated

Full 98M-model pretraining, A100 memory/throughput, CUDA resume reproducibility, Internet latency/bandwidth, malicious-worker robustness, multi-user service capacity, long-lived session recovery, trained-model quality and CAA behavioral efficacy. No ARC compute job or corpus-scale download was performed for this release.

The optional hybrid key-exchange setting was attempted locally and rejected by the Python SSL binding as an unknown curve name. It fails closed; **post-quantum transport is not a validated capability of v0.1**. Classical mutually authenticated TLS 1.3 is validated. The proposal describes the intended stronger profile separately from implemented release status.

App UI automation was unavailable and system accessibility automation was not permitted; screenshots and native script-generation tests were used instead. These checks do not imply end-to-end ARC account verification.


## Version 0.2.0 — December 4, 2026

- 14 Python tests passed, including structured chat prompts, reproducible sampled
  completion, context-limit errors, atomic result files and overwrite refusal.
- Native script-generation checks passed, including chat/completion request
  encoding, persistence and restoration. Swift release build succeeded.
- Actual Chat and Completions windows were captured and visually inspected.
- ARC job 9247081 completed with exit 0:0 on one A100. Both chat and sampled
  completion produced result JSON using the earlier short warm-up checkpoint.
  The 27-second allocation cost approximately 0.83 SUs at 110 SU/hour.
  Outputs were mechanically valid but not useful language-quality evidence.
- The new desktop generation path uses in-process worker/decoder execution in
  a Slurm job, with SSH submission/retrieval. It does not benchmark TLS services.
- Apple accepted notarization for 0.2.0; the ticket was stapled and Gatekeeper
  verification passed. See RELEASE_STATUS.md.

The older entries below/above describe their original release checks; ARC
throughput is now documented in training/07-benchmark-results.md.
