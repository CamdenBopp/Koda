#!/bin/bash
set -euo pipefail
koda_root="$(cd "$(dirname "$0")/.." && pwd)"
koda_models="$koda_root/Models"
koda_target="$koda_models/qwen2.5-0.5b-instruct"
koda_revision=7ae557604adf67be50417f59c2c2f167def9a775
if [[ -d "$koda_target" ]]; then
  (cd "$koda_target" && shasum -a 256 -c "$koda_root/Scripts/qwen2-sha256.txt")
  exit 0
fi
mkdir -p "$koda_models"
koda_staging="$(mktemp -d "$koda_models/.qwen2-download.XXXXXX")"
trap 'rm -rf "$koda_staging"' EXIT
while read -r koda_digest koda_file; do
  curl --fail --location --retry 2 \
    "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/$koda_revision/$koda_file" \
    --output "$koda_staging/$koda_file"
done < "$koda_root/Scripts/qwen2-sha256.txt"
(cd "$koda_staging" && shasum -a 256 -c "$koda_root/Scripts/qwen2-sha256.txt")
if [[ -e "$koda_target" ]]; then
  echo "Another model cache appeared during download; refusing to overwrite it." >&2
  exit 1
fi
mv "$koda_staging" "$koda_target"
echo "Pinned model cached at $koda_target"
