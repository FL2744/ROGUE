#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${SIGNING_IDENTITY:?Set a Developer ID Application identity}"
: "${NOTARY_PROFILE:?Set a notarytool Keychain profile}"
app="$PWD/macos/dist/ROGUE.app"
mkdir -p release-work downloads
codesign --force --options runtime --timestamp --sign "$SIGNING_IDENTITY" "$app/Contents/Resources/ROGUEAskpass"
codesign --force --options runtime --timestamp --sign "$SIGNING_IDENTITY" "$app"
codesign --verify --deep --strict --verbose=2 "$app"
ditto -c -k --keepParent "$app" release-work/ROGUE-submit.zip
xcrun notarytool submit release-work/ROGUE-submit.zip --keychain-profile "$NOTARY_PROFILE" --output-format json > release-work/submission.json
id=$(python3 -c 'import json; print(json.load(open("release-work/submission.json"))["id"])')
echo "Submitted $id; polling Apple in bounded intervals."
while true; do
 xcrun notarytool info "$id" --keychain-profile "$NOTARY_PROFILE" --output-format json > release-work/notarization.json
 status=$(python3 -c 'import json; print(json.load(open("release-work/notarization.json"))["status"])')
 if [[ "$status" == Accepted ]]; then break; fi
 if [[ "$status" != 'In Progress' ]]; then echo "Notarization failed: $status" >&2; exit 1; fi
 sleep 15
done
xcrun stapler staple "$app"
xcrun stapler validate "$app"
codesign --verify --deep --strict --verbose=2 "$app"
spctl --assess --type execute --verbose=2 "$app"
ditto -c -k --keepParent "$app" downloads/ROGUE-0.1.0-macOS-arm64.zip
shasum -a 256 downloads/ROGUE-0.1.0-macOS-arm64.zip > downloads/SHA256SUMS.txt
