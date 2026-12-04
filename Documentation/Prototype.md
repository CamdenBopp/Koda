# First working prototype

The core package and the optional MLX integration are implemented. Koda-owned source is Swift, authored from requirements and isolated specifications. The coordinator did not inspect upstream implementations. SwiftPM source checkouts and repository caches are physically outside the project at `~/Library/Caches/KodaBuildSources`, reached through ignored build-directory symlinks. Research checkouts remain under `/tmp/koda-research`.

## Implemented boundaries

- **KodaCore:** validated matrices, SplitMix64 state, errors and canonical JSON output.
- **KodaNumerics:** contrast means, robust direction normalization, typed-axis linear edits with bias handling, stable log probabilities and forward KL.
- **KodaOptimization:** sequential continuous/categorical scalar TPE, uniform startup, explicit running/complete/failed/cancelled trials, versioned RNG state and checkpoint replay. It is independent of MLX and is not Optuna sequence parity.
- **KodaExperiment:** an independently authored untrained causal transformer fixture, content-disjoint extraction/validation/audit inputs, paired scores, immutable baseline, atomic run publication and JSON checkpoint export/reopen.
- **KodaSerialization:** independent validated Safetensors inspection, exact-byte streaming overlays and bounded hashing.
- **KodaMLX:** pinned local model/tokenizer loading, named dense/quantized Linear interposition, bounded capture, runtime contribution projection, fresh state for every evaluation, trial search and dense Safetensors parameter-patch export/reopen. Typed original modules are restored on success and thrown errors.

The CLI defaults to finite trial budgets and refuses existing output destinations. A model is never downloaded during inference. `Scripts/download-smollm2.sh` separately fetches seven pinned non-code artifacts, verifies their SHA-256 checksums and retains the model card. It is about 271 MB. Both scripts use shell/Swift without Python.

## Tested workflow

```sh
swift test
swift test --package-path Integrations/MLX
./Scripts/download-smollm2.sh
./Scripts/run-smollm2.sh
```

The original core had nine Swift Testing tests: analytic projection and bias cases; zero/nonfinite rejection; stable KL; density normalization and known values; TPE state replay and terminal-state errors; categorical search; runtime-versus-baked reference behavior; reproducible experiment/artifact publication; and cancellation without publication.

The native test exercises both dense and quantized identity projections using independently constructed matrices, checking disabled-wrapper parity, capture position, projection arithmetic, module identity restoration, thrown cancellation and invalid paths. The real-model smoke run separately validates nested module replacement, unchanged disabled-wrapper logits, search, restored logits, dense patch tensor names/shapes/dtypes/values after reload, and remeasured exported-patch behavior.

Recorded local runs are ignored experimental artifacts under `Runs/`. They are machine observations, not release benchmarks. Peak process RSS is lifetime high water, and MLX peak allocation does not include every host allocation; report them separately. Elapsed time includes model loading and file validation but excludes first package compilation.

## Interpretation and limits

The native fixture uses raw-text prompts, explicitly recorded token IDs, no shared KV cache and explicitly versioned first-token or full-continuation NLL. Boundary retokenization is checked and rejected when it would change the prefix. Three geography and three arithmetic prompts estimate a contrast. Two validation cases drive search; two separate audit cases are evaluated afterward. This is sufficient to exercise the pipeline, not establish a meaningful model-quality improvement. No statistical confidence claim is supported by this dataset.

A selected linear output is a contribution, not automatically the whole residual stream. The observed SmolLM2 path is `model.layers.0.mlp.down_proj`. The runtime projection applies at all prefix positions; capture uses only the last unpadded position. The report names this scope explicitly. No generic complete-residual hook, attention analysis, arbitrary-rank intervention or broad model compatibility is implemented.

Dense patch export uses Float64 reference algebra then casts to the original weight dtype. Runtime projection follows activation precision. Consequently their outputs can differ, even with algebraically equivalent edits. The report includes absolute logit drift, an explicit equivalence check and separately measured baked-patch validation/audit results. Preserve that distinction when choosing an artifact. Packed quantized edits are rejected rather than modifying scales or packed integers as though they were float weights. A parameter patch requires the exact matching base artifact; use the verified [materializer](Materialization.md) to build a complete standard model directory.

The experiment APIs check task cancellation and clean up scoped replacements/staging directories on thrown errors. Both CLIs now handle SIGINT/SIGTERM cooperatively; directory stages have locked leases and explicit recovery for inspection after process death. See [lifecycle behavior](Lifecycle.md). A configurable JSON dataset CLI, saved-patch policies and a standalone verifier are implemented; see [configuration documentation](ExperimentConfiguration.md). Complete-checkpoint materialization is implemented. No native resume command, model-generation UI or Kapitsa adapter is implemented. An optional Apple package now performs live metric comparisons on matched fixtures/frozen native outputs; it is not a general inference adapter. Swift sampler checkpoints support programmatic replay. Baked candidate optimization includes validation feasibility checks and search-journal replay. See [baked search validation](Validation-BakedSearch.md).

Full-continuation scoring and read-only evaluation are now implemented; see [definitions](ContinuationScoring.md) and [validation](Validation-Continuation.md). New reports use schema 4 while existing first-token snapshots remain verifiable.

Reusable activation snapshots and explicit token-aligned runtime patching are implemented; see [contracts and APIs](Activations.md) and [validation](Validation-Activations.md). Capture can select multiple rows instead of only the final row, and patching touches only explicitly mapped target-prefix positions. The direction-search workflow above retains its original final-row extraction/all-position projection semantics. Neither workflow is a general residual-stream hook.

`KodaEvaluation` is now an independent product with generic subjects/scorers/outcomes and validated artifacts. The continuation/case types moved there and remain re-exported for compatibility. `evaluate-suite` runs without an experiment configuration; identical 46-token outputs and fresh-process metric replay are verified. See [API documentation](EvaluationAPI.md) and [validation](Validation-EvaluationAPI.md). Lifecycle/recovery and fresh-setup auditing are complete for the initial local platform; see [the requirement audit](RequirementAudit.md).
