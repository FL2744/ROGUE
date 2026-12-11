# Local context and decoding with saved workers

ROGUE 0.2.0 build 6 lets **Chat** and **Completions** use **Local + saved peers**. The tokenizer, shared context, KV cache, CAA and probability-averaging decoder run in a local CPU Python process. Only the selected FFN services run remotely. The existing ARC GPU-job mode remains available; there is no automatic fallback between modes.

## Install the local runtime

The signed Mac app does not bundle Python or PyTorch. Install a separate environment with Python 3.11 or newer and the optional `peers` dependencies:

```bash
mkdir -p ~/VIBES
cd ~/VIBES
git clone https://github.com/FL2744/ROGUE.git rogue-local
cd rogue-local
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[peers]'
.venv/bin/python -m rogue.cli infer-peers --help
```

If you already have a development checkout, use its environment rather than cloning over it. `peers` installs the `cryptography` library to read the client PKCS#12 identities already used by the native peer checks. This installs no training corpus and starts no service. No GPU or CUDA installation is required for the local CPU path. The configured tokenizer may download its pinned assets on first use; these are separate from model weights.

## Supply matching shared components

Choose an immutable model export that contains:

- `manifest.json` and `config.json`;
- `context.safetensors` and `decoder.safetensors` from the same export.

Worker weight files do not need to be on the Mac. The complete export manifest must remain intact, even when only shared component files are present. The loader verifies the required hashes and checks that the shared embedding and decoder head match. Each selected invitation must name exactly the same complete model version, and worker IDs must be distinct and within the model configuration. A `latest.pt` training checkpoint is not an export.

Obtain these files from a trusted, completed export or an immutable HF revision. Do not copy a directory while it is being rewritten by training. ROGUE's public software repository does not currently supply pretrained weights. This feature does not download or modify the running ARC campaign.

## Configure the app

1. Import your workers under **Connection → Peers**, verify their invitations, and save your CA and client identity paths as described in [the peer guide](09-peers.md). Worker operators must authorize the client certificate's Common Name. A reachable endpoint or private network is still required.
2. Open **Generation → Chat** or **Completions** and select **Local + saved peers**.
3. Choose the environment's absolute Python executable, for example `/Users/YOU/VIBES/rogue-local/.venv/bin/python`, and the local shared-component export directory. Choose CPU threads and a peer socket timeout of 1–60 seconds.
4. Select one or more saved workers with distinct IDs. Enter the PKCS#12 identity password for each selected peer for this run. Leave it blank only for an identity without a password. Passwords are cleared when generation starts and must be reentered for the next run.
5. Keep **Binary FP32** selected, or choose **JSON comparison**. Enter a prompt and output budget. Sampling controls work in both modes. For CAA, select a compatible local basis file and a nonzero strength; strength zero needs no basis.
6. Click **Generate with peers**. Results and request metadata appear automatically when the helper finishes. **Cancel local generation** stops the helper without stopping remote worker services. This version returns a completed response, not streaming tokens.

Model settings, sampling and selected peers are recorded with each request. Local results live under `~/Library/Application Support/ROGUE/inference/REQUEST-ID/result.json`; settings live in `local-generation.json`. The existing history export includes result traces and public invitation provenance, but excludes identity passwords and private keys. Logs/history include prompts and generated text; review before sharing.

## Failure and privacy behavior

For every token step, the local process requests workers concurrently, verifies worker health and responses, applies CAA locally if enabled, and averages the available predictions in worker-ID order. It checks TLS 1.3, CA trust, hostname and the invitation's exact leaf-certificate fingerprint **before sending a request on a new connection**. The health response must match the expected role, model and worker ID before a vector is sent. Returned vectors must have the expected width and finite bounded FP32 values, version and token position. Connections are reused during a request.

A failed worker is omitted for that token and retried on the next step. At least one valid response is required; if all workers fail, the request fails without adding an incomplete assistant turn to the conversation. Result metadata records selected and responding worker IDs, failures and timing for each step. A malformed local selection or unreadable/wrong-password credential fails setup instead of silently hiding configuration errors.

The peer timeout applies to socket operations, not a quality-of-service guarantee. The app also limits each helper run to 30 minutes and offers cancellation. If the app exits, the helper detects loss of its parent and stops. A request recorded as running is marked interrupted when the app restarts; read an already completed local result or discard the interrupted entry before starting another chat turn. The KV cache is rebuilt from the recorded conversation for each request.

Identity passwords travel to the helper through its stdin pipe, never command-line arguments or persisted request history. PKCS#12 loading uses short-lived owner-private temporary storage containing an encrypted private key with a random in-memory password; files are removed after the TLS context is loaded. This does not claim secure erasure from memory. TLS does not conceal activations from the selected worker operators, nor does it prove their mathematical correctness. Use trusted peers. This mode enforces ordinary TLS 1.3, not the optional hybrid post-quantum group.

## Verification and limits

Local tests compare generated token IDs and text against the all-in-process reference for Chat and Completions, binary and JSON transport, greedy and seeded sampled decoding, and CAA. They also exercise three-worker loss, all-worker loss, wrong certificate pins, incompatible versions, duplicate worker IDs and wrong identity passwords. A native Swift harness launches the actual Python helper and worker services, checks history persistence and secret exclusion, and cancels a request. These are tiny synthetic-model CPU tests, not evidence of trained-model quality, Internet latency or macOS throughput for the full model.

Seeded sampling now initializes its RNG after component loading, so construction order cannot change the random sequence between the two backends. Sampled outputs can differ from earlier builds for the same seed; greedy decoding is unaffected. Equality across different hardware or PyTorch versions is not guaranteed.


## Current model research status

[Completed training, checkpoints and experimental limits](11-research-status.md). The desktop is an interface to separately supplied runtimes and versioned model exports; installing it does not install or update model weights.
