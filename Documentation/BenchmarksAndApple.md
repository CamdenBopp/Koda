# Repeatable native benchmarks and Apple comparison

Run from the Koda directory after bootstrap:

```sh
swift run --package-path Integrations/MLX koda-mlx benchmark \
  --model Models/smollm2-135m-instruct --suite Examples/heldout-64.json \
  --repetitions 3 --output Runs/my-benchmark
swift test --package-path Integrations/AppleEvaluations
swift run --package-path Integrations/AppleEvaluations koda-apple-compare \
  --output Runs/my-apple-comparison --native-suite Runs/my-benchmark/run-1.json
```

The benchmark excludes one warmup, then measures 2–10 sequential fresh-container runs. Every immutable suite result is retained with a file hash. The summary records suite/configuration/model identities, repeated per-token NLL differences and identical predictions/token IDs. Publication requires differences at most 1e-8. Timings separate model loading, tokenization, completed forward evaluation and probability scoring. Wall time includes artifact hashing and metric aggregation. Reported memory is the cumulative process/backend high-water mark, including warmup; it is not an allocation delta or a per-run reset. Measurements are raw observations on the recorded host, without confidence-interval or cross-machine performance claims.

`Examples/heldout-64.json` contains 64 independently invented arithmetic, letter-case, JSON-completion and sequence cases. It is separate from extraction/edit/search data and is never used for candidate selection. It exercises full-continuation scoring and aggregation, not a standardized capability benchmark. Different tokenizers produce different counts, so cross-model perplexity is not a direct quality ranking. Read-only likelihood scoring reduces one probability row at a time, without retaining corpus-wide vocabulary distributions. The current implementation still computes bounded full logits for one case (256 MiB maximum).

## Complete quantized checkpoint

```sh
./Scripts/download-qwen2.sh
swift run --package-path Integrations/MLX koda-mlx quantize \
  --model Models/qwen2.5-0.5b-instruct --output Models/my-qwen-4bit \
  --bits 4 --group-size 64
```

The initial converter accepts single-file dense Llama/Qwen2 checkpoints. It converts compatible ordinary Linear matrices, retains dense embeddings/output heads, saves **all** parameters including frozen packed arrays, copies tokenizer/license/model-card assets, marks local modifications and reopens the full directory before publication. It checks all positions of a short probe against the in-memory quantized model. That check measures serialization/reload fidelity; it does not establish equivalence to the dense original. The manifest's `outputArtifactSHA256` covers files **before the manifest itself is added**, avoiding a recursive self-hash. This is a complete checkpoint in MLX's quantization layout, not a universally compatible PyTorch quantization format. Behavioral acceptance for edited model exports remains a separate policy.

## Actual Apple Evaluations comparison

The separate package uses Apple's installed Evaluations framework on macOS 27 with Swift 6.4. It discovers the selected Xcode via `DEVELOPER_DIR` (default `/Applications/Xcode.app/Contents/Developer`) and supplies the framework search path and runtime paths. It imports no MLX and keeps Apple's SDK optional to KodaEvaluation.

Two live deterministic comparisons check pass/fail/numeric/ignored rows, subject errors and ordinary means. Apple's raw metric cells for a failed subject are ignored, while Koda records explicit errors; normalized comparisons map only subject-error rows and retain both raw exports. Subject failures remain distinct from failed scores and ordinary ignored cases.

With `--native-suite`, both metric engines consume **identical frozen Koda model outputs**. Apple independently aggregates case NLL/sequence accuracy and one row per target token for token NLL/accuracy; perplexity is exp(token mean NLL). This validates metric math on real outputs. It does not compare separate Apple inference, judges, tool trajectories, generation speed or overall platform competitiveness. The fixture/model comparisons actually ran locally; raw Apple JSON is retained.

The installed SDK exports JSON but its reloaded aggregate summary can crash when numeric columns return as strings. Normal comparison uses live summaries and never calls the problematic reloaded aggregate path. See [isolated API investigation](../Research/AppleEvaluationsAPI.md).

## CI and local reproduction

`.github/workflows/validate.yml` runs dependency-free core tests on hosted macOS. An explicitly dispatched native job targets a pre-provisioned self-hosted Apple silicon runner labeled `koda-metal`, with the tested OS27/Xcode27/Metal environment. It runs both optional test packages and `Scripts/validate-native.sh`, then uploads artifacts. Configure a disposable runner for the repository; native jobs are not enabled for arbitrary pull requests.

`KODA_VALIDATION_OUTPUT=Runs/my-validation ./Scripts/validate-native.sh` reproduces that model/benchmark/trace/semantic/Apple workflow locally. Bootstrap keeps core/native/Apple dependency source storage outside the project. Outputs never overwrite existing artifacts. The workflow has been validated through its local commands; no remote GitHub execution or runner registration was performed.

Read-only likelihood now defaults to bounded batched MLX Float32 reductions; `--scorer mlxFloat32` retains the earlier rowwise producer and `--scorer referenceDouble` preserves the host oracle. See [causal experiments and reduction checks](CausalExperiments.md) for distinct producer identities, public multiple-choice data and the extended local/native CI workflow.
