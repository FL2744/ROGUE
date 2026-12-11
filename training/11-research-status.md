# ROGUE research status — December 11, 2026

The authoritative narrative and complete tables are in the [technical report](../ROGUE.md). Numerical evidence is in [benchmarks/research-20261211](../benchmarks/research-20261211/README.md).

## Model and checkpoint lineage

The default model has 98,100,224 unique parameters, a pinned GPT-2 tokenizer, width 512, ten shared causal attention/FFN blocks (8 heads, FFN inner width 1536), and four workers. Each worker has three residual RMSNorm/SwiGLU blocks with internal width 2048 and contains 9,438,720 parameters. The shared decoder is an RMSNorm and vocabulary projection tied to the input embedding. Context length is 1024. Workers have no attention or KV cache; the context component owns sequence state. All four workers participate in the reported probability-average ensemble.

Nominal lineage: original FineWeb 10B → mixed 100M joint → mixed 1B joint → mixed 10B joint. The final continuation is 40% Wikipedia, 40% FineWeb-Edu, 20% FineWeb and updates all components using mean per-worker next-token cross-entropy. Total nominal campaign exposure is 21.1B; nominal update exposure is 14.35B per worker and 12.1B for shared components. Actual initial corpus tokenization differs from the sample label. These are presentations, not unique corpus tokens. Independent pilot/SFT forks are not part of this base total.

The final base manifest version is `d3e140e3767034bb81f4aa217a04936897d529e3a83b45322f51771fb1e47341`. Source software, desktop version and model-checkpoint version are distinct. A model is not upgraded by installing the app.

## Results and interpretation

The final +10B run improved fixed test perplexity from 26.73→21.04 on Wikipedia, 35.75→29.84 on Edu, and 46.17→41.07 on FineWeb. It used 10B target tokens, 305,180 updates and 72.68 training-loop hours on one A100. Queue, preparation and evaluation overhead are additional.

WikiText-2 uses raw-v1 test, space-joined rows and no BOS/EOS. At 1024/512 context/stride, byte PPL is 2.1348, token PPL 30.1555 and next-token accuracy 38.13%. At 256/256, byte PPL is 2.4477. Byte PPL is exp(total NLL/scored UTF-8 bytes), not token PPL. ARC-Easy is 43.10% using unnormalized continuation likelihood; BLiMP 75.53%; ACI 51.81. ACI is attribution, not factual accuracy. Community leaderboard scores have protocol differences; the report excludes review-flagged entries and does not claim an official rank.

The original topology remains the baseline. A 10M-token extra-attention pilot slightly favored one added pass over its trained control, but all pilot outputs regressed against the untouched base. It also changed the loss to ensemble NLL, so it does not isolate architecture alone. Voting/rank/calibration changes produced small differences rather than a robust solution.

The prior 512K SFT recipe improves short-answer behavior but mostly teaches brief answer strings: median 3 targets including EOS. Explanatory study 9445700 used 256K answer targets and 2.048M FineWeb replay targets per arm. Full-model tuning correctly reproduced a taught photosynthesis explanation across three final formats but raised general-text PPL 13–16%. Workers-only froze context and decoder (73 verified tensors), better retained PPL (+1.7–3.9%), and confused respiration with photosynthesis. Eight final withheld concepts remained weak. Automatic lexical coverage is not factual accuracy; output examples must be inspected. Rephrasing a taught concept is not an unseen-knowledge test.

## Running future work

Preserve the final base export and derive separate immutable experiment outputs. Use scratch for staged arrays, working directories and active checkpoint writes, then copy complete artifacts and results to projects. See [scratch wrappers](arc-scratch/README.md) where available. The old completed run was not migrated in place. Compute belongs in Slurm allocations, not login-node Python sessions.

The repository's standard CLI implements the original two-phase workflow; later research campaigns used dedicated scripts and manifests. This report is not a claim that every pilot is exposed as a desktop button. Do not launch a stock two-phase command expecting it to reproduce a joint continuation or the explanatory SFT pilot. Obtain the corresponding archived campaign scripts and manifests, preserve dataset revisions and hashes, and run a short allocated validation first.

## Desktop and deployment

ROGUE 0.2.0 build 6 remains the signed/notarized interface release. It bundles neither model weights nor Python/PyTorch/CUDA. ARC mode submits jobs and retrieves outputs; Local + saved peers mode launches a separate local runtime with shared context/decoder and matching remote workers. Existing checkpoint-compatible exports can be selected without rebuilding the app. Additional-attention pilot artifacts require their experimental wrapper and are not normal app-compatible exports.

Use matching complete manifests and service versions for context, decoder and workers. Recalibrate CAA after any weight change. Do not mix a trained worker with an incompatible shared checkpoint merely because vector dimensions match. TLS 1.3 protects transport; worker operators still see vectors they process. IPFS distributes immutable weights/manifests, not live computation. Arbitrary worker replacement, specialist routers and broad Internet resilience remain research directions.
