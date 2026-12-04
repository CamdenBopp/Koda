#!/bin/bash
set -euo pipefail
koda_root="$(cd "$(dirname "$0")/.." && pwd)"
if [[ $# -ne 2 ]]; then
  echo "Usage: $0 RUN_DIRECTORY OUTPUT_MODEL_DIRECTORY" >&2
  exit 1
fi
"$koda_root/Scripts/bootstrap.sh" >/dev/null
swift build --package-path "$koda_root/Integrations/MLX" --product koda-mlx
koda_binary_directory="$(swift build --package-path "$koda_root/Integrations/MLX" --show-bin-path)"
exec "$koda_binary_directory/koda-mlx" materialize \
  --model "$koda_root/Models/smollm2-135m-instruct" --run "$1" --output "$2" \
  --license "$koda_root/ThirdPartyNotices/ModelLicenses/Apache-2.0.txt"
