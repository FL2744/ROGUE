# ROGUE for macOS

Native SwiftUI/AppKit ARC controller, Apple Silicon, macOS 15+. No Python environment or model weights are embedded. See [the desktop workflow](../training/05-macos.md).

```bash
bash macos/build.sh
```

The output is `macos/dist/ROGUE.app`, ad hoc signed for development.

To sign and notarize your own release, use an installed Developer ID Application certificate and an existing notarytool Keychain profile:

```bash
SIGNING_IDENTITY='Developer ID Application: Your Name (TEAMID)' \
NOTARY_PROFILE='your-notary-profile' bash macos/release.sh
```

The release process signs both executables with hardened runtime, submits the app to Apple, requires Accepted status, staples the ticket, verifies Gatekeeper, and then creates the distributable ZIP. Credentials are not part of this repository. If interrupted after submission, use the saved submission ID to inspect or wait for that submission before retrying.

The native script-generation test can be run without ARC access:

```bash
swiftc -swift-version 5 -parse-as-library \
  macos/Sources/Workspace.swift macos/Sources/Process.swift macos/Sources/Inference.swift macos/Sources/Peers.swift macos/Sources/LocalGeneration.swift macos/Tests/main.swift \
  -o /tmp/rogue-native-tests
/tmp/rogue-native-tests
```


Chat and completions are available in v0.2.0. See [the guide](../training/06-chat-completions.md) for saved history, ARC job submission, result retrieval, sampling, and CAA.

## Appearance

The workspace uses blue selected horizontal tabs, light/dark section surfaces and monochrome action buttons, inspired by ARC Explorer. The header is text-only; the approved owl artwork remains the Dock/Finder icon. The sidebar contains project links, log export and a red `EXPERIMENTAL SOFTWARE` label.

## Trusted peers

Build 5 adds **Connection → Peers** with invitation creation/import/export, persistent peer entries and native TLS 1.3 availability checks. See [the peer guide](../training/09-peers.md) for credentials, trust checks, networking limits and the native integration test. No Python is required on the Mac for peer checks.

Build 6 adds local CPU context/decoding with selected saved workers in Chat and Completions. A separate Python environment with `rogue-lm[peers]` and matching model exports is required; [setup guide](../training/10-local-generation.md). The native peer health checks still need no Python.


## Current model research status

[Completed training, checkpoints and experimental limits](../training/11-research-status.md). The desktop is an interface to separately supplied runtimes and versioned model exports; installing it does not install or update model weights.
