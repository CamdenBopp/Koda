#!/bin/bash
set -euo pipefail
if [[ $# -gt 1 ]]; then echo "Usage: $0 [NEW_OUTPUT_DIRECTORY]" >&2; exit 1; fi
koda_root="$(cd "$(dirname "$0")/.." && pwd -P)"
cd "$koda_root"
koda_output="${1:-Runs/release-validation-$(date -u +%Y%m%dT%H%M%SZ)}"
if [[ -e "$koda_output" ]]; then echo "Output exists: $koda_output" >&2; exit 1; fi
./Scripts/bootstrap.sh
swift test
swift build -c release --product koda
swift build -c release --product koda-explorer
koda_bin="$(swift build -c release --show-bin-path)"
mkdir -p "$koda_output"
"$koda_bin/koda" --version > "$koda_output/version.txt"
"$koda_bin/koda" pruning-demo --output "$koda_output/pruning-demo"
"$koda_bin/koda" check-pruning-demo --run "$koda_output/pruning-demo"
"$koda_bin/koda" prune-experts \
  --weights "$koda_output/pruning-demo/teacher-weights.safetensors" \
  --config "$koda_output/pruning-demo/expert-pruning.json" \
  --observations "$koda_output/pruning-demo/expert-observations.json" \
  --output "$koda_output/pruned-weights"
"$koda_bin/koda" check-expert-pruning \
  --weights "$koda_output/pruning-demo/teacher-weights.safetensors" --run "$koda_output/pruned-weights"
"$koda_bin/koda" heal-adapter \
  --config "$koda_output/pruning-demo/healing-configuration.json" \
  --samples "$koda_output/pruning-demo/healing-samples.json" --output "$koda_output/adapter"
"$koda_bin/koda" check-adapter-healing --run "$koda_output/adapter"
echo "Core source-release validation passed: $koda_output"
echo "Native MLX and Apple SDK checks require their separate provisioned environment."
