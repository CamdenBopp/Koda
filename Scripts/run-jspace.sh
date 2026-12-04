#!/bin/bash
set -euo pipefail
koda_root="$(cd "$(dirname "$0")/.." && pwd -P)"
if [[ $# -gt 4 ]]; then echo "Usage: $0 [OUTPUT_DIRECTORY] [MODEL_DIRECTORY] [CONFIG_JSON] [MODEL_ID]" >&2; exit 1; fi
koda_output="${1:-$koda_root/Runs/jspace-$(date -u +%Y%m%dT%H%M%SZ)}"
koda_model="${2:-$koda_root/Models/smollm2-135m-instruct}"
koda_config="${3:-$koda_root/Examples/jspace-small.json}"
koda_model_id="${4:-HuggingFaceTB/SmolLM2-135M-Instruct}"
"$koda_root/Scripts/bootstrap.sh" >/dev/null
if [[ ! -f "$koda_model/model.safetensors" ]]; then echo "Missing local model. Supply a complete pinned checkpoint." >&2; exit 1; fi
swift build --package-path "$koda_root/Integrations/MLX" --product koda-mlx
koda_bin="$(swift build --package-path "$koda_root/Integrations/MLX" --show-bin-path)"
exec "$koda_bin/koda-mlx" fit-jspace --model "$koda_model" --model-id "$koda_model_id" --config "$koda_config" --output "$koda_output"
