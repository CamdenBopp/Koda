#!/bin/zsh
set -eu
probe_dir="$(cd "$(dirname "$0")" && pwd)"
developer_dir="$(xcode-select -p)"
frameworks="$developer_dir/Platforms/MacOSX.platform/Developer/Library/Frameworks"
sdk="$(xcrun --sdk macosx --show-sdk-path)"
mkdir -p /tmp/koda-research/apple-evaluations
xcrun swiftc -parse-as-library -target arm64-apple-macosx27.0 -sdk "$sdk" \
  -F "$frameworks" \
  -Xlinker -rpath -Xlinker "$developer_dir/.." \
  -Xlinker -rpath -Xlinker "$frameworks" \
  "$probe_dir/MatchedProbe.swift" -o /tmp/koda-research/apple-evaluations/matched-probe
/tmp/koda-research/apple-evaluations/matched-probe
