# Trusted peers in the macOS app

ROGUE 0.2.0 build 5 adds **Connection → Peers**: create/import/export worker invitations, retain a local peer list, and explicitly check availability. The Mac uses native networking for these checks; it needs neither Python nor model weights. The worker host still runs the Python/PyTorch service described in [the deployment guide](03-services.md).

This is discovery and diagnostics. Saved peers are not automatically used by Chat or Completions, which still submit ARC inference jobs. The app does not launch a local worker, traverse NAT, operate a relay, publish a public directory, or download linked weights. Deploy services separately and use the CLI coordinator's `--workers ID=https://host:port` registration when running a distributed experiment. No running training campaign needs modification.

## 1. Prepare a worker and credentials

Start a worker with the exact exported model manifest, its worker ID, a reachable HTTPS address, and TLS certificates. Its certificate must have the endpoint hostname (or IP address) in Subject Alternative Name. Use a CA you and the participant trust. Keep CA private keys on the issuing host; never distribute them.

Example service command (replace paths, host and identity):

```bash
python -m rogue.cli serve \
  --model /path/to/worker-export --role worker --worker 0 \
  --host 0.0.0.0 --port 8443 --device cpu --threads 2 \
  --ca /secure/ca.crt --cert /secure/worker-0.crt --key /secure/worker-0.key \
  --allow-client peer-alice --transport binary
```

The client certificate's Common Name must be explicitly included in `--allow-client`; add other authorized identities if needed, including the context coordinator. The service still requires TLS 1.3 and client authentication. Avoid reusing a coordinator private key for another participant.

The app accepts one trusted CA certificate (PEM or DER) and a PKCS#12 client identity containing its certificate and private key. To package an existing identity, use OpenSSL on its owning host; this command prompts for an export password:

```bash
openssl pkcs12 -export -in peer-alice.crt -inkey peer-alice.key \
  -certfile ca.crt -out peer-alice.p12
chmod 600 peer-alice.p12
```

Transfer the client identity securely to its owner; exchange the CA certificate through a trusted channel. Neither goes inside the public invitation. The PKCS#12 password is entered in the app, held only for the check and cleared from the field; it is not written to the profile, invitation or Keychain. Imported identities are memory-only. ROGUE stores local credential **paths**, so keep the files in a stable location.

## 2. Create and share an invitation

In **Connection → Peers → Create invitation**, enter:

- A descriptive name and HTTPS origin, such as `https://worker.example.org:8443` (no path, user information, query or fragment).
- Worker ID and the exact `version` from the exported `manifest.json`.
- SHA-256 of the worker's **leaf certificate in DER form**. Use **Read certificate…** to calculate this from its PEM or DER certificate. This is not the CA fingerprint or a public-key hash.
- Optionally, an HF repository URL and its exact 40-character commit revision for the weights. These are informational links, not service addresses.

Save the peer, select it, and choose **Export invitation…**. Send the resulting `.rogue-peer.json` through a trusted channel and verify the fingerprint with the operator. Invitations are not digitally signed: possession of a file alone does not establish trust. An endpoint is public metadata and may reveal network information.

The format is `rogue-peer-v1` with these fields: `format`, `name`, `endpoint`, `modelVersion`, `worker`, `certificateSHA256`, `repository`, and `revision`. Both optional artifact fields are present as empty strings when unused. Imported files are limited to 16 KiB and reject extra fields, including credentials. Reimporting an identical invitation does not create a duplicate. A conflicting entry for the same endpoint is rejected; verify the change and remove the old entry before replacement. Certificate renewal requires an updated fingerprint and invitation.

## 3. Import and check

Choose **Import invitation…**, inspect the endpoint and fingerprint, and select the peer. Choose your trusted CA and client PKCS#12 files, enter the identity password, and choose **Check availability**. Importing alone never connects. Paths can also be saved without making a connection.

The app sends an authenticated JSON `POST /health` with a fresh request ID, timestamp and expected model version. TLS is restricted to 1.3. The native client checks the CA chain, hostname, certificate validity and exact certificate fingerprint, then requires a worker response with the expected model version and worker ID. It refuses redirects, limits the response to 16 KiB, and bounds the request to approximately ten seconds. Health uses JSON metadata even when tensor traffic uses binary FP32; no model vectors or prompts are sent by this check.

Results show the check time and either availability or a failure. A successful check is a point-in-time observation, not a reservation or quality assessment. Busy services can report HTTP 503; failed authentication, incompatible versions and unreachable endpoints are distinct from a successful check. Results reset to unchecked when the app restarts. The saved peer list and credential paths live in `~/Library/Application Support/ROGUE/peers.json`, with owner-only file permissions. Removing a peer removes this local entry, not its remote service or credentials.

The native probe does not enforce the optional hybrid post-quantum group. Its TLS 1.3 check must not be described as validation of that stricter profile. A service configured to require hybrid exchange may reject a native client that cannot negotiate its group.

## Connectivity and artifact distribution

Use reachable endpoints or a private network for the first trusted-group experiments. Invitations identify peers; they do not open firewall ports or tunnel traffic. HF repositories and [IPFS](08-ipfs.md) distribute artifacts, not compute. A downloadable worker is not necessarily an online service. Current compatibility uses the complete exported model's version hash; exchanging an independently changed worker requires an explicitly assembled compatible export and manifest.

## Local verification

The native test harness can run against an isolated real Python worker with temporary development certificates. No ARC access is required:

```bash
swiftc -swift-version 5 -parse-as-library \
  macos/Sources/Peers.swift macos/Tests/PeerTests.swift -o /tmp/rogue-peer-tests
ROGUE_NATIVE_PEER_TEST=/tmp/rogue-peer-tests \
  python -m pytest tests/test_native_peers.py -q -s
```

The test covers invitation validation and persistence, secret-free export, duplicate/conflicting entries, authenticated availability, wrong fingerprints, model/worker mismatches, unauthorized identities, wrong identity passwords and an unreachable endpoint. It establishes local interoperability, not internet reachability or volunteer-network security.
