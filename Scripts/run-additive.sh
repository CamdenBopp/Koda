#!/bin/bash
set -euo pipefail
koda_root="$(cd "$(dirname "$0")/.." && pwd -P)"
if [[ $# -gt 3 ]]; then echo "Usage: $0 [OUTPUT_DIRECTORY] [MODEL_DIRECTORY] [CONFIG_JSON]" >&2; exit 1; fi
koda_output="${1:-$koda_root/Runs/additive-$(date -u +%Y%m%dT%H%M%SZ)}"
koda_model="${2:-$koda_root/Models/smollm2-135m-instruct}"
koda_config="${3:-$koda_root/Examples/additive-small.json}"
"$koda_root/Scripts/bootstrap.sh" >/dev/null
if [[ ! -f "$koda_model/model.safetensors" ]]; then echo "Missing local model. Run Scripts/download-smollm2.sh or supply a complete checkpoint." >&2; exit 1; fi
swift build --package-path "$koda_root/Integrations/MLX" --product koda-mlx
koda_binary_directory="$(swift build --package-path "$koda_root/Integrations/MLX" --show-bin-path)"
exec "$koda_binary_directory/koda-mlx" additive-experiment --model "$koda_model" --config "$koda_config" --output "$koda_output"
