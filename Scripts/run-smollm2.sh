#!/bin/bash
set -euo pipefail
koda_root="$(cd "$(dirname "$0")/.." && pwd)"
koda_model="$koda_root/Models/smollm2-135m-instruct"
koda_output="${1:-$koda_root/Runs/smollm2-$(date -u +%Y%m%dT%H%M%SZ)}"
koda_trials="${2:-12}"
koda_config="${3:-$koda_root/Examples/smoke.json}"
if [[ $# -gt 3 ]]; then
  echo "Usage: $0 [OUTPUT_DIRECTORY] [TRIALS] [CONFIG_JSON]" >&2
  exit 1
fi
"$koda_root/Scripts/bootstrap.sh" >/dev/null
if [[ ! -f "$koda_model/model.safetensors" ]]; then
  echo "Missing model. Run $koda_root/Scripts/download-smollm2.sh first." >&2
  exit 1
fi
swift build --package-path "$koda_root/Integrations/MLX" --product koda-mlx
koda_binary_directory="$(swift build --package-path "$koda_root/Integrations/MLX" --show-bin-path)"
exec "$koda_binary_directory/koda-mlx" experiment \
  --model "$koda_model" --projection model.layers.0.mlp.down_proj \
  --output "$koda_output" --trials "$koda_trials" --seed 42 --config "$koda_config"
