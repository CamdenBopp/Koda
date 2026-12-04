#!/bin/bash
set -euo pipefail
koda_root="$(cd "$(dirname "$0")/.." && pwd -P)"
if [[ $# -gt 1 ]]; then echo "Usage: $0 [NEW_APP_PATH]" >&2; exit 1; fi
koda_output="${1:-$koda_root/Runs/KodaExplorer-$(date -u +%Y%m%dT%H%M%SZ).app}"
if [[ -e "$koda_output" ]]; then echo "App destination exists: $koda_output" >&2; exit 1; fi
"$koda_root/Scripts/bootstrap.sh" >/dev/null
swift build --package-path "$koda_root" --product koda-explorer
koda_bin="$(swift build --package-path "$koda_root" --show-bin-path)"
mkdir -p "$(dirname "$koda_output")"
koda_stage="$(mktemp -d "$(dirname "$koda_output")/.koda-explorer-build-XXXXXX")"
trap 'rm -rf "$koda_stage"' EXIT
mkdir -p "$koda_stage/KodaExplorer.app/Contents/MacOS"
cp "$koda_bin/koda-explorer" "$koda_stage/KodaExplorer.app/Contents/MacOS/koda-explorer"
cat > "$koda_stage/KodaExplorer.app/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleIdentifier</key><string>dev.koda.feature-explorer</string>
<key>CFBundleName</key><string>Koda Explorer</string>
<key>CFBundleDisplayName</key><string>Koda Explorer</string>
<key>CFBundleExecutable</key><string>koda-explorer</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>0.1.0</string>
<key>CFBundleVersion</key><string>1</string>
<key>LSMinimumSystemVersion</key><string>14.0</string>
<key>NSHighResolutionCapable</key><true/>
</dict></plist>
PLIST
/usr/bin/codesign --force --sign - "$koda_stage/KodaExplorer.app"
mv -n "$koda_stage/KodaExplorer.app" "$koda_output"
if [[ -d "$koda_stage/KodaExplorer.app" ]]; then echo "App destination appeared during build" >&2; exit 1; fi
echo "Built local app: $koda_output"
