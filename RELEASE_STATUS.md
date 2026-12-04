# ROGUE 0.1.0 release

- Platform: Apple Silicon, macOS 15 or later.
- Bundle identifier: `edu.vt.taggart.rogue`.
- Developer ID Application: William Taggart (`HQSX3AJ8U7`).
- Hardened runtime and timestamped signatures applied to the app and SSH authentication helper.
- Apple notarization submission: `96fa4c42-7bc3-4def-b5ee-602b4e497df9`.
- Apple status: **Accepted** (December 3, 2026, Eastern time).
- Ticket stapled and validated.
- `codesign --verify --deep --strict` and Gatekeeper assessment passed.
- Distribution: [ROGUE-0.1.0-macOS-arm64.zip](downloads/ROGUE-0.1.0-macOS-arm64.zip).
- [SHA-256 checksum](downloads/SHA256SUMS.txt).

The app controls remote ARC jobs; it does not contain a model, corpus, Python, PyTorch or CUDA. Apple notarization is a software distribution check, not validation of research results or ARC compatibility. See [VALIDATION.md](VALIDATION.md).
