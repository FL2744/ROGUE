# 3. Independent services and TLS 1.3

## Components

- **Context service:** tokenizer, embedding, ten causal attention/FFN blocks, positional embeddings, and request-local KV cache. It coordinates each decoding step.
- **Worker services:** independent residual SwiGLU FFNs. Each receives one contextual vector and returns one output vector; it has no KV cache or cross-worker communication.
- **Decoder service:** optional per-worker CAA, shared RMSNorm and vocabulary projection, probability averaging, and greedy token selection. Alternative logit averaging and bounded-candidate instant-runoff voting are experimental controls.

Workers return vectors to the context coordinator, which forwards valid responses to the decoder. Thus the transport path is context → workers → context coordinator → decoder → context. The coordinator relay keeps worker configuration simple; the decoder remains a separate process or host. The coordinator owns committed tokens and rejects mismatched worker IDs, model versions and positions. Worker outputs are interpreted independently by the shared head; hidden vectors are not averaged.

**Each network hop uses TLS 1.3 with mutual certificate authentication.** Training on one GPU uses in-process tensor calls and does not serialize tensors through TLS. SSH controls ARC job submission; it does not replace the inter-service TLS protocol.

## Run the included experiment

Within an allocated node and installed environment:

```bash
python scripts/tls_demo.py --model "$ROGUE_ROOT/runs/merged" \
  --prompt 'The purpose of scientific research is' \
  --device cuda --output "$ROGUE_ROOT/runs/tls-experiment.json"
```

This launches six separate processes (context, four workers, decoder), with separate component modules and ephemeral local certificates. It evaluates all 15 nonempty subsets, then terminates three worker processes and checks that generation proceeds with the fourth. All processes share the allocated GPU when `--device cuda` is set. The supervisor terminates them on completion. The temporary CA and private keys are deleted when it exits normally. Results contain generated tokens, participating workers, failures, latency and steering metadata. CPU mode is available for small fixtures.

To include CAA, add `--basis PATH --strength 0.2 --budget 0.2`. To require hybrid post-quantum key exchange, add `--require-hybrid` **only with a Python/OpenSSL build that supports X25519MLKEM768**. Unsupported builds fail instead of falling back. The tested Python SSL binding rejected this group even though the system OpenSSL is recent; the hybrid path is not validated in this release and may require a different TLS binding or a verified external TLS termination layer. Ordinary TLS 1.3 alone is not a post-quantum claim. The initial development certificates use classical RSA authentication even when hybrid key exchange is selected. The paper's full cryptographic profile remains a design target; this release uses the TLS library's permitted TLS 1.3 record ciphers rather than claiming an enforced AES-256-only profile.

## Deploy components on separate allocated hosts

Export folders contain `manifest.json`, `config.json`, `context.safetensors`, `decoder.safetensors`, and `worker-N.safetensors`. Copy only the manifest, configuration and relevant component weight file to each service host. Context also needs access to the pinned tokenizer assets. The decoder additionally needs a matching CAA basis if steering is enabled. The decoder copy of the vocabulary weights duplicates the tied embedding for physical deployment; unique trainable parameter counts do not count this twice.

Use a protected CA or institution-managed PKI to issue server/client certificates. Each server certificate must have its real DNS hostname in subjectAltName; each client identity must have a unique certificate CN. Configure both `serverAuth` and `clientAuth` EKUs where a component acts in both roles. Never share worker private keys or deploy the CA private key to workers. `scripts/dev_certs.py` is for isolated local tests, not a production certificate authority.

The following are separate commands on allocated nodes. Replace all hostname, artifact and certificate paths. Keep service ports on the permitted private network; follow ARC policies for cross-node access and external connections.

Worker 0 (repeat with each worker's own index and identity):

```bash
python -m rogue.cli serve --role worker --worker 0 \
  --model /path/to/worker-0-export --device cuda --host 0.0.0.0 --port 9100 \
  --ca /private/ca.crt --cert /private/worker-0.crt --key /private/worker-0.key \
  --allow-client context
```

Decoder:

```bash
python -m rogue.cli serve --role decoder \
  --model /path/to/decoder-export --device cuda --host 0.0.0.0 --port 9200 \
  --ca /private/ca.crt --cert /private/decoder.crt --key /private/decoder.key \
  --allow-client context --basis /path/to/caa.json
```

Omit `--basis` for unsteered deployment. Context/coordinator:

```bash
python -m rogue.cli serve --role context \
  --model /path/to/context-export --device cuda --host 0.0.0.0 --port 9300 \
  --ca /private/ca.crt --cert /private/context.crt --key /private/context.key \
  --allow-client client --timeout 10 \
  --workers 0=https://worker0.example:9100 1=https://worker1.example:9100 \
            2=https://worker2.example:9100 3=https://worker3.example:9100 \
  --decoder https://decoder.example:9200
```

Read the artifact `version` from `manifest.json`, and call from an authorized client:

```bash
python -m rogue.cli request --url https://context.example:9300 \
  --version MODEL_VERSION_FROM_MANIFEST \
  --ca /private/ca.crt --cert /private/client.crt --key /private/client.key \
  --prompt 'The purpose of scientific research is' --max-tokens 32 \
  --strength 0 --output response.json
```

All endpoints must use the same model manifest version. Add `--require-hybrid` to **every** server and the client to enforce the hybrid profile end to end. Certificate hostnames remain checked. Do not use self-signed trust bypasses or HTTP fallback.

## Protocol and failure limits

The protocol supports bounded binary FP32 vectors with JSON metadata, and JSON vectors as a comparison mode; neither format uses pickle. Payloads are capped at 2 MiB; width, finiteness, roles, version, token position and worker uniqueness are checked. The binary FP32 payload is twice the size of a hypothetical BF16 payload. TLS protects data on the network; authorized endpoints still see activations. An authenticated malicious worker can submit misleading predictions. This is not Byzantine consensus.

The service rejects repeated IDs and timestamps outside a two-minute window, with an in-memory replay window. Synchronize host clocks. This guard is not a persistent distributed log and does not survive a restart. Each service serializes model operations and returns busy responses for concurrent requests; it is a research prototype, not a multi-tenant production server. Persistent HTTP/TLS connections are reused where available; timeouts, reconnects and each generation request can cause new handshakes. No 0-RTT support is used.

One valid worker response is sufficient; zero produces an explicit unavailable error. A missing decoder or context stops generation. Context KV and unreturned generation output are request-local: a context crash requires restarting generation from a known committed prompt. Generation does not silently slide the window; prompt plus requested tokens must fit the configured maximum. Deployment must handle service supervision, PKI rotation/revocation, rate limits, Internet firewalling and durable session recovery before public multi-user operation.

## Binary FP32 and JSON comparison

New service deployments default to `--transport binary` on the context coordinator; `--transport json` selects the previous comparison format. Set the same option on `rogue request` or `scripts/tls_demo.py` to record a consistent experiment. Services accept both content types and reply using the request format. The context's flag controls its outgoing worker and decoder connections independently of the external client's format. Upgrade all service hosts before enabling binary; older servers only understand JSON. There is no automatic fallback.

```bash
python scripts/tls_demo.py --model "$ROGUE_ROOT/runs/merged" --device cuda \
  --transport binary --output "$ROGUE_ROOT/runs/tls-binary.json"
python scripts/tls_demo.py --model "$ROGUE_ROOT/runs/merged" --device cuda \
  --transport json --output "$ROGUE_ROOT/runs/tls-json.json"
```

Use the same immutable model, prompt, device and steering settings for both runs. Compare token IDs and participating workers separately from wall times, request IDs and failure timings. Reports identify the coordinator's transport. Local CPU fixture tests establish exact worker-output and decoder-result equivalence, including all 15 subsets and probability, logit and ranked voting; both transport pipelines match an in-process generation reference. Internet and CUDA performance are not established by those tests.

Wire format `application/vnd.rogue.fp32`: four magic bytes `RGF1`, a four-byte unsigned big-endian JSON-header length, a UTF-8 JSON header, then contiguous **little-endian IEEE-754 FP32** vector bytes. The header has `message` and ordered `tensors` fields. Each `hidden` vector becomes a `{"__rogue_tensor__": index}` reference; descriptors contain `dtype: "float32"`, one-dimensional `shape`, and `nbytes`. Decoder requests can contain multiple worker vectors. Only hidden-vector fields are binary; other values remain JSON metadata. Non-vector replies still use the same frame with an empty tensor list. JSON mode uses `application/json`.

The receiver checks framing, a 128 KiB metadata limit, a 2 MiB total-body limit, dtype, shape, exact byte counts, references, finite values and the existing magnitude bound. Service-level checks then enforce the configured vector width, worker identity, model version and position. No pickle is accepted. A width-512 vector occupies 2,048 payload bytes, excluding framing, metadata, HTTP and TLS. Four workers cost 16 KiB for context-to-worker requests plus worker responses, and another 8 KiB when the coordinator relays their outputs to the decoder. BF16 remains a separate numerical experiment. Python list conversion and per-token Internet round trips remain costs even with binary encoding.

This change only affects service RPC. In-process training and the native app's queued in-process chat/completion jobs do not use it. Existing frozen ARC campaign snapshots are not updated by changing this repository.


## Current model research status

[Completed training, checkpoints and experimental limits](11-research-status.md). The desktop is an interface to separately supplied runtimes and versioned model exports; installing it does not install or update model weights.
