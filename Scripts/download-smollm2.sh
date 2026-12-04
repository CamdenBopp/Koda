#!/bin/bash
set -euo pipefail
koda_root="$(cd "$(dirname "$0")/.." && pwd)"
koda_models="$koda_root/Models"
koda_target="$koda_models/smollm2-135m-instruct"
koda_revision=12fd25f77366fa6b3b4b768ec3050bf629380bac
if [[ -d "$koda_target" ]]; then
  (cd "$koda_target" && shasum -a 256 -c "$koda_root/Scripts/smollm2-sha256.txt")
  exit 0
fi
mkdir -p "$koda_models"
koda_staging="$(mktemp -d "$koda_models/.smollm2-download.XXXXXX")"
trap 'rm -rf "$koda_staging"' EXIT
while read -r koda_digest koda_file; do
  curl --fail --location --retry 2 \
    "https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/$koda_revision/$koda_file" \
    --output "$koda_staging/$koda_file"
done < "$koda_root/Scripts/smollm2-sha256.txt"
(cd "$koda_staging" && shasum -a 256 -c "$koda_root/Scripts/smollm2-sha256.txt")
if [[ -e "$koda_target" ]]; then
  echo "Another model cache appeared during download; refusing to overwrite it." >&2
  exit 1
fi
mv "$koda_staging" "$koda_target"
echo "Pinned model cached at $koda_target"
