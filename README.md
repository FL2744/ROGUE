---
language:
- en
license: mit
inference: false
tags:
- research
- distributed-inference
- pytorch
- activation-steering
- macos
- slurm
- language-model
---

<img src="assets/rogue-icon.png" width="180" alt="ROGUE: Bright Bosch-inspired owl in a turquoise egg with a red trumpet flower" />

# ROGUE

**Resilient Output Generation Using Ensembles**  
*Shared Attention and Independently Trainable Workers for Distributed Language Modeling*

ROGUE is a research prototype that separates a language model into a shared context service, independent feed-forward workers, and a shared decoder. Workers can disappear without making the next prediction undefined, provided at least one valid response remains. Whether the resulting model produces useful language—and how quality changes under worker loss—is an experimental question.

**[Download the native macOS app](https://github.com/FL2744/ROGUE/releases/download/v0.2/ROGUE-0.2.0-macOS-arm64.zip)** · Apple Developer ID signed and notarized · Apple Silicon · macOS 15+

[Release/signing verification](RELEASE_STATUS.md) · [Checksums](downloads/SHA256SUMS.txt) · [Complete ARC training instructions](training/README.md)

**Repositories:** [GitHub](https://github.com/FL2744/ROGUE) · [Hugging Face](https://huggingface.co/will-taggart/ROGUE) · [ROGUE 0.2 release](https://github.com/FL2744/ROGUE/releases/tag/v0.2)

**Technical paper:** [PDF](ROGUE.pdf) · [Markdown](ROGUE.md) · [LaTeX](ROGUE.tex) · [Paper source ZIP](ROGUE-Source.zip)

The technical report covers the implemented architecture, completed nominal 21.1B-token training lineage, WikiText-2/ARC-Easy/BLiMP/ACI results, comparisons with unflagged small models, and controlled attention, aggregation, replay and explanatory-SFT pilots.

The macOS workspace uses horizontal blue-selected tabs, light and dark panel styling, and a text-only header. The sidebar labels the app **EXPERIMENTAL SOFTWARE**.

**Research status — December 11, 2026:** the 98.1M-parameter model has completed the original FineWeb campaign and 11.1B nominal joint continuation tokens, including the final +10B run with 40% Wikipedia, 40% FineWeb-Edu and 20% FineWeb. Nominal cumulative campaign exposure is **21.1B tokens**, not 21.1B updates to every component or 21.1B unique tokens. Trained checkpoints remain separate from the app and are not distributed in this source repository. Basic open-ended factual generation is still unreliable.

| Final pretrained checkpoint (no SFT/CAA) | Result |
|---|---:|
| WikiText-2 byte perplexity, context 1,024 / stride 512 | 2.1348 |
| WikiText-2 token perplexity, same setting | 30.1555 |
| WikiText-2 byte perplexity, context 256 / stride 256 | 2.4477 |
| ARC-Easy, unnormalized continuation scoring | 43.10% |
| BLiMP, all 67,000 pairs | 75.53% |
| ACI, 5,000-item attribution diagnostic | 51.81 |

These scores do not establish assistant competence. The leaderboard comparison is a community-report snapshot with differing tokenizers, context windows and scoring settings, not an official ROGUE ranking. See [current research results and limitations](training/11-research-status.md) and the [saved result bundle](benchmarks/research-20261211/README.md).

Full-model explanatory SFT learned a **taught** photosynthesis explanation across three prompt formats but increased general-text perplexity by about 13–16%. Workers-only tuning preserved perplexity much better (about 1.7–3.9% increase) but confused photosynthesis with respiration. Held-out concepts remained weak. Neither outcome establishes broad scientific understanding.

## Architecture

```text
Input text / committed tokens
              │
 [Tokenizer + embedding + causal attention/FFNs + KV cache]
              │ contextual vector
       ┌──────┼──────┬──────┐
       ▼      ▼      ▼      ▼
    Worker 0 Worker 1 Worker 2 Worker 3
     SwiGLU   SwiGLU  SwiGLU  SwiGLU
       └──────┴──────┴──────┘
              │ separate worker vectors
              ▼
 [Optional per-worker CAA → shared normalization/head]
              │ separate vocabulary distributions
              ▼
 [Average available probabilities → select next token]
              │
              └── back to context component
```

All inter-service network traffic uses mutually authenticated **TLS 1.3**. In this initial protocol, the context coordinator relays worker outputs to the decoder. Context, workers and decoder can be separate processes or hosts. Training starts in one process on one A100; distributed inference is a separate experiment.

The main prediction rule is **probability averaging**, not hidden-vector averaging or ranked-choice voting. With one response, it equals that worker's distribution. Zero responses return unavailable. Logit averaging and a bounded top-candidate instant-runoff vote are included as experimental comparisons. Shared context and decoder are still critical dependencies; this is not decentralized consensus or Byzantine fault tolerance.

## Existing components, new arrangement

| Component | Implementation |
|---|---|
| Tokenizer | Pinned, MIT-licensed GPT-2 tokenizer; no GPT-2 model weights |
| Causal context | PyTorch scaled-dot-product attention, RMSNorm, learned positions, residual SwiGLU blocks and cached keys/values |
| Independent workers | Three residual SwiGLU FFNs each; no attention or session state |
| Decoder | Shared RMSNorm and vocabulary projection, tied to input embeddings during training |
| Aggregation | Arithmetic probability mixture in stable log space; logit and ranked-vote controls |
| CAA | Per-worker matched activation differences injected before decoder normalization |
| Transport | Binary FP32 / JSON comparison RPC, TLS 1.3, client identity allowlists, model/position checks and replay window |
| Desktop | Native SwiftUI/AppKit, system SSH, native authentication prompts, editable Slurm jobs |

The default configuration has **98,100,224 unique parameters**, width 512, ten context blocks and four workers of **9,438,720 parameters each**. Exported component files are safetensors. The vocabulary weight is physically copied to context and decoder deployments even though it is one tied parameter during training. Exact counts are recorded in every export manifest. See [architecture and limits](training/03-services.md).

## Contrastive activation addition

CAA is an optional module **between the worker outputs and decoder**. For each worker, matched positive/negative examples produce a mean activation difference, normalized to unit RMS. During decoding, a signed strength scales that direction relative to the current worker-vector RMS; a separate budget caps the displacement. The shared head then converts each steered vector to probabilities before averaging.

This follows the calibration and displacement-control ideas in [AFFECTOR-ARC](https://huggingface.co/will-taggart/AFFECTOR-ARC), adapted to ROGUE's worker boundary, and the method described by [Rimsky et al. (ACL 2024)](https://aclanthology.org/2024.acl-long.828/). It does not reuse AFFECTOR's Qwen layer hooks or emotion atlas. Strength **0 bypasses steering exactly**; negative values reverse direction. Calibration is tied to the complete model artifact version and must be repeated after weight changes. Behavioral efficacy is unmeasured.

The CLI and macOS app support calibration, signed strength, RMS budget and comparative evaluation. [CAA instructions and controls](training/04-experiments.md)

## Train on ARC

Start with [the full training guide](training/README.md). The workflow is:

1. Install dependencies on ARC and verify the environment inside a GPU allocation.
2. Stream and tokenize a pinned FineWeb 10BT sample. Deterministically reserve validation, common warm-up, and four independent branch streams. Optional extra overlap is configurable.
3. Benchmark a short run. Select the full step budget from actual token counts and measured throughput.
4. For the original two-phase recipe, train all components during warm-up, then freeze context and decoder and train each worker on its assigned stream. The completed later continuations instead updated all components jointly; see the research-status guide.
5. Merge workers only when their frozen shared interfaces match. Evaluate all 15 nonempty worker subsets and optional CAA controls.
6. Run separate TLS services and measure failures, reconnection and latency.

Training checkpoints include optimizer, data position and RNG state and support interruption/resume. The preparation pass itself is not resumable. Corpus fractions balance documents approximately, not exact token counts. The confirmed sequence-1024 starting point is microbatch 32 on one A100 80GB. Five-minute measurements reached 38,590 input tokens/s for shared warm-up and 227,011 for worker-only training. [Benchmark results and limits](training/07-benchmark-results.md). These short phase-specific rates do not predict later joint-continuation throughput; the final +10B training loop took 72.68 hours on one A100.

## Native macOS app

![ROGUE Completions workspace](assets/app-completions.png)

The desktop follows the restrained native interface of [ARC-Explorer](https://huggingface.co/will-taggart/ARC-Explorer) and [AFFECTOR-ARC](https://huggingface.co/will-taggart/AFFECTOR-ARC). Its eight workspaces cover connection/resources, setup/corpus, training/merging, chat, completions, generation/CAA, experiments, and jobs/logs. Every compute action opens an editable Slurm script before submission. Jobs continue after the app closes. The ARC workflow keeps training on the cluster. Local + saved peers mode uses a separately installed Mac Python runtime for shared context and decoding.

![ROGUE Chat workspace](assets/app-chat.png)

Chat maintains conversation history; Completions continues a free-form prompt. Both offer greedy or temperature/top-p decoding, a reproducible seed, optional CAA, saved requests, retrieved outputs and JSON export. Generation runs through queued ARC GPU jobs; results are fetched into the app after completion. Chat uses plain-text role labels. Whether the selected checkpoint is base or instruction-tuned depends on the separate model export; the app does not supply trained weights or a persistent streaming server. [Chat and completions guide](training/06-chat-completions.md).

[Desktop walkthrough](training/05-macos.md) · [Swift source](macos/) · [Build and release instructions](macos/README.md)

## Local development checks

With Python 3.11+ and a compatible PyTorch wheel:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[test,data]'
python -m pytest -q
python scripts/smoke.py --output /tmp/rogue-smoke-NEW
```

The smoke script uses a tiny byte-tokenizer model and synthetic text. It trains all phases, calibrates CAA, evaluates subsets and starts real TLS processes. It tests implementation mechanics, not language-model capability. [Validation record](VALIDATION.md)

## Security and deployment scope

TLS 1.3 is mandatory for service RPC. An optional `--require-hybrid` profile requires X25519MLKEM768 support and fails on unsupported runtimes; ordinary TLS 1.3 is not automatically post-quantum. The tested Python SSL binding cannot select this hybrid group, so the hybrid option currently fails closed on that runtime; only the classical TLS 1.3 path is validated. Development certificates use classical authentication. Component hosts can see their inputs and outputs. Request-local KV state, bounded concurrency and in-memory replay detection make this a controlled research deployment; production Internet operation requires additional supervision, PKI lifecycle management, durable sessions and abuse controls. [Transport details](training/03-services.md)

## Licensing and attribution

Code: MIT, Copyright 2026 William Taggart. Upstream libraries, tokenizer and dataset retain their own licenses. [Third-party notices](THIRD_PARTY.md). No FineWeb documents or third-party model weights are redistributed. The icon was generated with OpenAI's image-generation tool; its prompt is recorded in [asset provenance](assets/PROVENANCE.md).

William Taggart · Modern and Classical Languages and Literatures · Virginia Tech. Independent research software, not an official ARC service.

## Transport and artifact distribution

Separate-service inference defaults to binary FP32 vectors over mutual TLS 1.3; JSON remains available with `--transport json` for controlled comparisons. [Wire format and comparison commands](training/03-services.md#binary-fp32-and-json-comparison). Optional Kubo commands publish and fetch immutable model/component exports through IPFS, verifying the expected model version and artifact hashes before use. Live activations remain on direct TLS connections. [IPFS deployment guide](training/08-ipfs.md). These changes do not modify running training campaigns.

## Trusted peers

The native app provides **Connection → Peers** for shareable worker invitations, a saved peer list, and authenticated TLS 1.3 availability checks. Invitations include the endpoint, model version, worker ID and certificate fingerprint; credentials stay local. HF links can identify downloadable weights separately from online services. See [peer setup and checks](training/09-peers.md). In build 6, Chat and Completions can use **Local + saved peers**, keeping context, KV state, CAA and decoding on the Mac while selected workers supply FFN outputs over TLS. ARC mode remains available. [Local generation setup](training/10-local-generation.md).
