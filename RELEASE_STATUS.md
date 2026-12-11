# ROGUE 0.2.0 release

- Platform: Apple Silicon, macOS 15 or later.
- Local generation update: Chat and Completions with local shared context/decoding and selected saved workers, version 0.2.0 build 6.
- Bundle identifier: `edu.vt.taggart.rogue`.
- Developer ID Application: William Taggart (`HQSX3AJ8U7`).
- Hardened runtime and timestamped signatures applied to the app and SSH authentication helper.
- Apple notarization submission: `a79fdb9d-6749-472f-991a-e046c3cf7b0e`.
- Apple status: **Accepted** (December 5, 2026, Eastern time).
- Ticket stapled and validated.
- `codesign --verify --deep --strict` and Gatekeeper assessment passed.
- Distribution: [ROGUE-0.2.0-macOS-arm64.zip](downloads/ROGUE-0.2.0-macOS-arm64.zip).
- [SHA-256 checksum](downloads/SHA256SUMS.txt).

The app controls remote ARC jobs; it does not contain a model, corpus, Python, PyTorch or CUDA. Apple notarization is a software distribution check, not validation of research results or ARC compatibility. See [VALIDATION.md](VALIDATION.md).

## Legacy download

ROGUE 0.1.0 build 3 retains its original functionality with the updated artwork. Apple notarization accepted December 5, 2026: `b73af76c-5e38-4f11-8603-2f34705cf471`. Ticket stapled; signature and Gatekeeper checks passed. Both downloadable ZIPs are listed in `downloads/SHA256SUMS.txt`.

## December 11 research-documentation update

The technical report, research-status guide and measured result bundle now cover the final +10B continuation and explanatory SFT. No executable code or app resources changed in this revision; the existing signed/notarized 0.2.0 build 6 binary remains current. Model checkpoints and software releases have separate versions.
