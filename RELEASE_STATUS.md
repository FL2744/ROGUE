# ROGUE 0.2.0 release

- Platform: Apple Silicon, macOS 15 or later.
- Peer update: invitations, saved peers and native TLS availability checks, version 0.2.0 build 5.
- Bundle identifier: `edu.vt.taggart.rogue`.
- Developer ID Application: William Taggart (`HQSX3AJ8U7`).
- Hardened runtime and timestamped signatures applied to the app and SSH authentication helper.
- Apple notarization submission: `b825a4c8-cd83-4473-b06c-fd471415d79d`.
- Apple status: **Accepted** (December 5, 2026, Eastern time).
- Ticket stapled and validated.
- `codesign --verify --deep --strict` and Gatekeeper assessment passed.
- Distribution: [ROGUE-0.2.0-macOS-arm64.zip](downloads/ROGUE-0.2.0-macOS-arm64.zip).
- [SHA-256 checksum](downloads/SHA256SUMS.txt).

The app controls remote ARC jobs; it does not contain a model, corpus, Python, PyTorch or CUDA. Apple notarization is a software distribution check, not validation of research results or ARC compatibility. See [VALIDATION.md](VALIDATION.md).

## Legacy download

ROGUE 0.1.0 build 3 retains its original functionality with the updated artwork. Apple notarization accepted December 5, 2026: `b73af76c-5e38-4f11-8603-2f34705cf471`. Ticket stapled; signature and Gatekeeper checks passed. Both downloadable ZIPs are listed in `downloads/SHA256SUMS.txt`.
