# Validation record

## Current research validation — December 11, 2026

Completed model training and evaluation now supersede the historical pretraining/quality status below. The final +10B base checkpoint has measured WikiText-2, ARC-Easy, BLiMP and ACI results; replay, attention and explanatory-SFT pilots have preserved result records. These measurements still do not establish reliable assistant behavior, general scientific understanding or broad Internet resilience. See [research status](training/11-research-status.md) and [saved evidence](benchmarks/research-20261211/README.md).

The matched explanatory SFT job completed with exit0:0. Local and compute-node tiny-model tests covered answer-target masking, replay, full/worker-only parameter scopes, checkpoint exports/reloads and final evaluation. Workers-only frozen tensor hashes remained unchanged. No app code or binary changed in the documentation revision.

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

## Not yet validated at the original 0.1 release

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

## Binary transport, IPFS and native peers (December 5, 2026)

Binary FP32 and JSON modes were compared over real local TLS services: exact worker vectors and decoder results for all 15 nonempty worker subsets and probability, logit and ranked aggregation; generated token IDs matched an in-process reference. Malformed binary frames and tensor limits were tested. Offline Kubo 0.43.1 tests exercised component-only publish/fetch, artifact hash/version checks, size limits and corrupt-weight rejection. No trained weights were published to public IPFS.

Native peer tests exercise invitation schema/origin validation, persistence, duplicate/conflict handling, secret-free export, and removal. A compiled Swift client connected to the actual Python worker using TLS 1.3 and a PKCS#12 client identity; incorrect fingerprints, model/worker mismatches, unauthorized identities, wrong passwords and unreachable endpoints were rejected. Availability is a point-in-time health check, not evidence of model quality, throughput, or Internet readiness. No ARC jobs or campaign files were changed.

Final local verification: 32 Python tests passed with native peer integration and Kubo enabled; existing native script-generation checks passed. IPv6 endpoint normalization has a native regression check. The updated app is version 0.2.0 build 5, signed, notarized and Gatekeeper-verified.

The installed `/Applications/ROGUE.app` was inspected through its native interface: the Peers tab, invitation form, saved entry details and removal confirmation rendered and operated correctly. The temporary UI test entry was removed.

## Local shared-context generation with saved peers (build 6)

Tiny-model tests compare Chat and Completions against all-in-process generation, with binary/JSON transport, greedy/seeded sampling and nonzero CAA. Exact generated token IDs and text matched on the same CPU runtime. Tests load only context and decoder files on the client, exercise three-worker and all-worker loss, reject mismatched model versions, duplicate IDs, wrong pins and incorrect identity passwords, and exercise the stdin CLI without writing passwords to results. A compiled Swift harness verifies actual helper execution, automatic conversation updates, completion results, settings/history persistence, legacy history decoding and cancellation. No ARC campaign was changed. This is not a full-model or Internet performance benchmark.

Build 6 verification: 36 Python tests passed with Kubo and both native integration harnesses enabled; the eight existing native ARC script-generation workflows also passed.

Build 6 was signed, notarized, stapled and installed at `/Applications/ROGUE.app`. The native UI was inspected in both generation modes; runtime configuration can be collapsed. Installed executable bytes match the notarized release build.
