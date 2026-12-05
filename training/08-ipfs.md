# 8. IPFS distribution of model artifacts

IPFS distributes immutable weights, configuration and manifests; live hidden vectors continue over direct mutually authenticated TLS 1.3. It does not start worker services, discover live workers or guarantee availability. Install the optional [Kubo CLI](https://docs.ipfs.tech/reference/kubo/cli/) separately on a permitted host; it is not bundled with ROGUE. Configure and operate its node according to your network policy. Do not run an IPFS daemon or artifact-transfer workload on an ARC login node.

Publish a completed immutable export, or only one worker:

```bash
python -m rogue.cli ipfs-publish --model /path/to/export --role worker --worker 0
# For an entire model, use --role all (the default).
```

This verifies the selected components, stages only the manifest, configuration and selected safetensors files, then invokes `ipfs add --recursive --quieter --cid-version=1 --pin=true`. Its receipt includes the root CID and ROGUE model version. Files elsewhere in the export directory, such as keys, logs and optimizer checkpoints, are excluded. The original full manifest is retained even for a component-only package so workers retain the shared model identity.

Fetch on a worker host using the **expected model version obtained through a trusted channel**:

```bash
python -m rogue.cli ipfs-fetch --cid ROOT_CID \
  --expected-version MODEL_VERSION --role worker --worker 0 \
  --output /path/to/new-worker-export
```

The command retrieves only manifest, config and worker-0 weights. It rejects mutable IPNS names, unsafe filenames, unexpected model versions, hash mismatches and existing destinations. Files are staged and moved into place only after verification. Manifest/config downloads are limited to 1 MiB; the default per-weight-file limit is 8 GiB, adjustable with `--max-file-bytes`. Each Kubo subprocess has a five-minute timeout; rerun a failed fetch after resolving connectivity. `--ipfs-bin` selects a specific Kubo executable. Then launch the normal `serve --role worker --model /path/to/new-worker-export` command with its TLS identity, as described in [service deployment](03-services.md).

A [CID](https://docs.ipfs.tech/concepts/content-addressing/) identifies content, not its author's trustworthiness or model quality, and is not the same as ROGUE's SHA-256 manifest version. Retain both. Publishing pins the export on the local node; reliable sharing requires reachable hosts that retain the data. [Pinning](https://docs.ipfs.tech/how-to/pin-files/) protects blocks against garbage collection. Fetching creates a durable normal-filesystem export but does not promise to pin the IPFS cache. Arrange independent replicas if needed.

Only publish artifacts intended for sharing: IPFS content distribution is not private storage. TLS protects live service traffic but does not make published weights confidential. This helper does not publish prompts, activations, training data or TLS keys. No trained ROGUE weights have been published by these implementation tests.

## Local verification

The IPFS integration test uses real Kubo with a fresh `IPFS_PATH`, no daemon, and a tiny synthetic model. It checks exact worker-weight recovery, file selection, overwrite refusal, version mismatch, byte limits and corrupted-weight rejection. It does not establish public-network retrieval or pinning-service availability.

```bash
ROGUE_TEST_IPFS=/path/to/ipfs python -m pytest tests/test_ipfs.py -q
python -m pytest tests/test_binary_codec.py tests/test_transport.py -q
```
