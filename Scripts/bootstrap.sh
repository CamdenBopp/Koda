#!/bin/bash
set -euo pipefail
koda_root="$(cd "$(dirname "$0")/.." && pwd -P)"
koda_cache="${KODA_BUILD_SOURCE_CACHE:-$HOME/Library/Caches/KodaBuildSources}"
if [[ "$(uname -s)" != Darwin ]]; then
  echo "This setup script requires macOS; the native MLX workflow is tested on Apple silicon." >&2
  exit 1
fi
if [[ "$koda_cache" != /* ]]; then
  echo "KODA_BUILD_SOURCE_CACHE must be an absolute path." >&2
  exit 1
fi
mkdir -p "$koda_cache"
koda_cache="$(cd "$koda_cache" && pwd -P)"
if [[ "$koda_cache" == "$koda_root" || "$koda_cache" == "$koda_root/"* ]]; then
  echo "Dependency source storage must be outside this project." >&2
  exit 1
fi
xcodebuild -version
swift --version
for koda_variant in core native apple; do
  if [[ "$koda_variant" == core ]]; then
    koda_build="$koda_root/.build"
    koda_source="$koda_cache/core"
  elif [[ "$koda_variant" == apple ]]; then
    koda_build="$koda_root/Integrations/AppleEvaluations/.build"
    koda_source="$koda_cache/apple"
  else
    koda_build="$koda_root/Integrations/MLX/.build"
    koda_source="$koda_cache"
  fi
  mkdir -p "$koda_build" "$koda_source"
  for koda_kind in checkouts repositories; do
    koda_link="$koda_build/$koda_kind"
    koda_target="$koda_source/$koda_kind"
    mkdir -p "$koda_target"
    if [[ -L "$koda_link" ]]; then
      if [[ "$(readlink "$koda_link")" != "$koda_target" ]]; then
        echo "Existing $koda_link points elsewhere; refusing to replace it." >&2
        exit 1
      fi
    elif [[ -d "$koda_link" ]]; then
      if ! rmdir "$koda_link"; then
        echo "Existing $koda_link is not empty; move it outside the project before setup." >&2
        exit 1
      fi
      ln -s "$koda_target" "$koda_link"
    elif [[ -e "$koda_link" ]]; then
      echo "Unexpected file at $koda_link; refusing to replace it." >&2
      exit 1
    else
      ln -s "$koda_target" "$koda_link"
    fi
  done
done
echo "Dependency source storage: $koda_cache"
echo "Ready. Run swift test and swift test --package-path Integrations/MLX."
