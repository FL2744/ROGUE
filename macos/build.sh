#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
app="$PWD/dist/ROGUE.app"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources" .build/ROGUE.iconset
for size in 16 32 128 256 512; do
 sips -z "$size" "$size" ../assets/rogue-icon.png --out ".build/ROGUE.iconset/icon_${size}x${size}.png" >/dev/null
 double=$((size*2));sips -z "$double" "$double" ../assets/rogue-icon.png --out ".build/ROGUE.iconset/icon_${size}x${size}@2x.png" >/dev/null
done
iconutil -c icns .build/ROGUE.iconset -o "$app/Contents/Resources/ROGUE.icns"
cp ../assets/rogue-icon.png "$app/Contents/Resources/"
swift build -c release --product ROGUE
bin=$(swift build -c release --show-bin-path)
cp "$bin/ROGUE" "$app/Contents/MacOS/ROGUE"
swiftc -swift-version 5 -O -target arm64-apple-macosx15.0 Sources/Askpass.swift -o "$app/Contents/Resources/ROGUEAskpass"
cat > "$app/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleExecutable</key><string>ROGUE</string>
<key>CFBundleIdentifier</key><string>edu.vt.taggart.rogue</string>
<key>CFBundleName</key><string>ROGUE</string>
<key>CFBundleDisplayName</key><string>ROGUE</string>
<key>CFBundleShortVersionString</key><string>0.1.0</string>
<key>CFBundleVersion</key><string>1</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>LSMinimumSystemVersion</key><string>15.0</string>
<key>CFBundleIconFile</key><string>ROGUE</string>
<key>NSHighResolutionCapable</key><true/>
<key>NSPrincipalClass</key><string>NSApplication</string>
<key>NSHumanReadableCopyright</key><string>Copyright 2026 William Taggart</string>
</dict></plist>
PLIST
codesign --force --sign - "$app/Contents/Resources/ROGUEAskpass"
codesign --force --sign - "$app"
echo "$app"
