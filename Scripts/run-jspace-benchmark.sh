#!/bin/bash
set -euo pipefail
koda_root="$(cd "$(dirname "$0")/.." && pwd)"
koda_output="${1:-$koda_root/Runs/jspace-benchmark}"
koda_model="${2:-$koda_root/Models/smollm2-135m-instruct}"
koda_runs="${3:-$koda_root/Runs/jspace-smol-fit-001,$koda_root/Runs/jspace-smol-six-001}"
koda_config="${4:-$koda_root/Examples/jspace-benchmark.json}"
"$koda_root/Scripts/bootstrap.sh" >/dev/null
swift build --package-path "$koda_root/Integrations/MLX" --product koda-mlx
koda_bin="$(swift build --package-path "$koda_root/Integrations/MLX" --show-bin-path)"
exec "$koda_bin/koda-mlx" benchmark-jspace --model "$koda_model" --runs "$koda_runs" --config "$koda_config" --output "$koda_output"
