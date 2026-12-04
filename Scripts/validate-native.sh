#!/bin/bash
set -euo pipefail
koda_root="$(cd "$(dirname "$0")/.." && pwd -P)"
cd "$koda_root"
koda_output="${KODA_VALIDATION_OUTPUT:-Runs/ci-${GITHUB_RUN_ID:-local}-${GITHUB_RUN_ATTEMPT:-1}}"
if [[ -e "$koda_output" ]]; then echo "Output exists: $koda_output" >&2; exit 1; fi
mkdir -p "$koda_output"
./Scripts/download-smollm2.sh
swift build --package-path Integrations/MLX
koda_cli="Integrations/MLX/.build/debug/koda-mlx"
"$koda_cli" benchmark --model Models/smollm2-135m-instruct --suite Examples/heldout-64.json --output "$koda_output/benchmark" --repetitions 2
"$koda_cli" trace --model Models/smollm2-135m-instruct --sites model.layers.1.self_attn.o_proj --prompt 'The capital of France is' --output "$koda_output/trace.json"
"$koda_cli" capture-semantic --model Models/smollm2-135m-instruct --quantity attention.context --layer 1 --prompt 'The capital of France is' --output "$koda_output/attention.json"
swift run --package-path Integrations/AppleEvaluations koda-apple-compare --output "$koda_output/apple" --native-suite "$koda_output/benchmark/run-1.json"

"$koda_cli" causal-sweep --model Models/smollm2-135m-instruct --config Examples/causal-preservation.json --output "$koda_output/causal"
"$koda_cli" check-causal-artifacts --run "$koda_output/causal"
"$koda_cli" evaluate-multiple-choice --model Models/smollm2-135m-instruct --benchmark Examples/Data/ARCChallenge/benchmark.json --output "$koda_output/arc.json"

set +e
"$koda_cli" causal-sweep --model Models/smollm2-135m-instruct --config Examples/causal-no-feasible.json --output "$koda_output/causal-rejected"
koda_policy_status=$?
set -e
if [[ "$koda_policy_status" != 2 ]]; then echo "Expected policy rejection exit 2; got $koda_policy_status" >&2; exit 1; fi
"$koda_cli" check-causal-artifacts --run "$koda_output/causal-rejected"
set +e
"$koda_cli" additive-experiment --model Models/smollm2-135m-instruct --config Examples/additive-small.json --output "$koda_output/additive"
koda_additive_status=$?
set -e
if [[ "$koda_additive_status" != 0 && "$koda_additive_status" != 2 ]]; then echo "Additive experiment failed: $koda_additive_status" >&2; exit 1; fi
"$koda_cli" check-additive-artifacts --run "$koda_output/additive"
swift run koda feature-demo --output "$koda_output/features-demo"
swift run koda check-feature-bundle --run "$koda_output/features-demo"
"$koda_cli" capture-features --model Models/smollm2-135m-instruct --model-id HuggingFaceTB/SmolLM2-135M-Instruct --source-id layer-1-post-attention-channels --quantity residual.post-attention --layer 1 --prompt 'The copper kettle stood beside a blue cup.' --features 0,1,2,3 --output "$koda_output/features-native"
swift run koda check-feature-bundle --run "$koda_output/features-native/bundle"
"$koda_cli" fit-jspace --model Models/smollm2-135m-instruct --model-id HuggingFaceTB/SmolLM2-135M-Instruct --config Examples/jspace-small.json --output "$koda_output/jspace"
"$koda_cli" check-jspace-artifacts --run "$koda_output/jspace"
"$koda_cli" verify-jspace --model Models/smollm2-135m-instruct --run "$koda_output/jspace" --output "$koda_output/jspace-verification.json"
mkdir "$koda_output/ARCDataNotice"
cp Examples/Data/ARCChallenge/NOTICE.md Examples/Data/ARCChallenge/LICENSE.txt Examples/Data/ARCChallenge/provenance.json "$koda_output/ARCDataNotice/"
