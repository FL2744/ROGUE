# ROGUE 0.2.0 release

- Platform: Apple Silicon, macOS 15 or later.
- Bundle identifier: `edu.vt.taggart.rogue`.
- Developer ID Application: William Taggart (`HQSX3AJ8U7`).
- Hardened runtime and timestamped signatures applied to the app and SSH authentication helper.
- Apple notarization submission: `cef90756-dee2-4384-b799-db9ab7f4c4fc`.
- Apple status: **Accepted** (December 4, 2026, Eastern time).
- Ticket stapled and validated.
- `codesign --verify --deep --strict` and Gatekeeper assessment passed.
- Distribution: [ROGUE-0.2.0-macOS-arm64.zip](downloads/ROGUE-0.2.0-macOS-arm64.zip).
- [SHA-256 checksum](downloads/SHA256SUMS.txt).

The app controls remote ARC jobs; it does not contain a model, corpus, Python, PyTorch or CUDA. Apple notarization is a software distribution check, not validation of research results or ARC compatibility. See [VALIDATION.md](VALIDATION.md).
