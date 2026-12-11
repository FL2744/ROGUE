# Train and deploy ROGUE on Virginia Tech ARC

This is the v0.2 research implementation, not a pretrained assistant. Run the short checks before committing a full token budget. No model weights, corpus, Python environment or CUDA runtime are distributed in this repository.

1. [Install and verify ARC resources](01-install.md)
2. [Prepare the corpus and train four workers](02-pretraining.md)
3. [Export, deploy and test TLS services](03-services.md)
4. [Calibrate CAA and run experiments](04-experiments.md)
5. [Use the native macOS controller](05-macos.md)

The supplied configuration contains **98,100,224 unique trainable parameters**: a ten-block causal context backbone, four three-layer residual SwiGLU workers, and an embedding-tied output head. The proposal's 100M example is a planning approximation. Model width is 512, attention has eight heads, worker intermediate width is 2,048, and the GPT-2 vocabulary has 50,257 tokens. Context length is 1,024; start training with 256-token sequences to profile memory and speed.

All GPU work below runs inside Slurm allocations. Replace example paths, username, account and module with your own values. The app does not know your allocation or module automatically. ARC's live scheduler is authoritative.

## Storage and budget

Use project storage for retained exports/checkpoints and scratch for active token streams. Reserve about 100–150 GB for the first campaign, more if retaining multiple complete checkpoints. Token files use little-endian uint16, so 10B stored tokens occupy about 20 GB before extra overlap. Streaming preparation does not require downloading the complete 28 GB source first, although library caches can grow. Four independently retained training runs take additional space.

Home: 640 GB/user; free project storage: 50 TB/PI across projects; cluster scratch: subject to available space and 90-day deletion; node-local `$TMPDIR`: deleted at job end. Project storage is not automatically backed up. Run `quota` to inspect your actual allocation. [ARC storage](https://www.docs.arc.vt.edu/resources/storage.html)

The 2M monthly SU allowance is shared across a PI's free allocations. The proposal's illustrative one-A100 request costs approximately 116 SU/hour for one GPU, eight CPUs and 64 GB RAM under its cited rates. Confirm live billing and remaining allocation before training. Neither a 24–48-hour finish nor any throughput is a measured result for this release. [ARC allocations](https://www.docs.arc.vt.edu/pi_info/allocations.html)


Chat and completions are available in v0.2.0. See [the guide](06-chat-completions.md) for saved history, ARC job submission, result retrieval, sampling, and CAA.

[Measured A100 throughput and recommended batch size](07-benchmark-results.md).

[Optional IPFS artifact distribution](08-ipfs.md) · [Trusted peer invitations and availability](09-peers.md).

[Local Chat and Completions with saved peers](10-local-generation.md).

[Scratch execution and checkpoint archival for future ARC submissions](arc-scratch/README.md). Use this launcher for new experiments; historical campaign scripts are preserved as execution records.


## Current model research status

[Completed training, checkpoints and experimental limits](11-research-status.md). The desktop is an interface to separately supplied runtimes and versioned model exports; installing it does not install or update model weights.
