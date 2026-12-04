# Koda

**0.1.0-alpha · experimental research source release**

Swift-first model weight editing, behavioral analysis, and mechanistic interpretability. Koda runs a bounded capture → weight edit → search → evaluation → export experiment. No Python runtime is required.

[Expert pruning and teacher-guided healing](Documentation/ExpertPruning.md) adds an independent Swift foundation inspired by **Shears, by Everett Wilber (a1cd)**: MoE calibration/keep sets, explicit-axis Safetensors pruning and low-rank teacher-state fitting. `swift run koda pruning-demo --output Runs/my-pruning-demo` runs an untrained numerical fixture. Production model adapters and quality acceptance remain separate; original MIT license/notices and author credit are retained.

## Quickstart

Use macOS with a complete Xcode toolchain. The core manifest requires Swift 6.0; local validation used Swift 6.4/Xcode 27.1 on macOS 27.2. Native MLX requires Apple silicon and Swift 6.3 or newer. The optional Apple Evaluations comparison requires Swift 6.4 and the macOS 27 SDK. See [tested setup and requirements](Documentation/Setup.md).

```sh
git clone --branch v0.1.0-alpha https://github.com/CamdenBopp/Koda.git
cd Koda
./Scripts/bootstrap.sh
swift test
swift run koda --version
swift run koda pruning-demo --output Runs/my-pruning-demo
swift run koda check-pruning-demo --run Runs/my-pruning-demo
```

This path uses an untrained numerical fixture and downloads no model. Use a new output directory on each run. [Feature status](Documentation/FeatureStatus.md), [release notes](Documentation/Release-0.1.0-alpha.md) and [changelog](CHANGELOG.md) distinguish available components from experimental or unimplemented integrations. APIs and artifact compatibility can change during the alpha.

For a local language-model experiment, download the pinned SmolLM2-135M-Instruct checkpoint explicitly, then run the optional MLX integration:

```sh
./Scripts/download-smollm2.sh
./Scripts/run-smollm2.sh
```

The model download is about 271 MB, with pinned URLs and SHA-256 checks. A new directory in `Runs/` contains the report, frozen configuration, acceptance decision and Safetensors patch. Exit code 2 means policy rejection with diagnostic artifacts preserved. Source weights remain unchanged. The patch requires its exact base model; [accepted-model materialization](Documentation/Materialization.md) is a separate workflow.

### Use a Swift library

Add the tagged package and the product you need to a SwiftPM manifest:

```swift
.package(url: "https://github.com/CamdenBopp/Koda.git", exact: "0.1.0-alpha")
// In a target's dependencies:
.product(name: "KodaEvaluation", package: "koda")
```

Core products have no external package dependencies. Optional MLX and Apple SDK integrations live in separate packages and are not required to use the core libraries. The graphical explorer can be built with `swift build --product koda-explorer`; this release does not ship a notarized application.

Calibrated additive rank-one edits, seeded norm-matched controls and immutable paired generation ledgers are also available via `./Scripts/run-additive.sh`. See [additive editing](Documentation/AdditiveWeightEditing.md). Local BF16 runs serialize/reopen exactly but fail the declared runtime-versus-baked precision gate; they remain experimental patches.

The [native feature explorer](Documentation/FeatureExplorer.md) adds a SwiftUI browser for local feature catalogs, signed token heatmaps, explanation provenance and collections. `swift run koda-explorer` opens an explicitly synthetic demonstration; `koda-mlx capture-features` exports source-replayable observations from the cached models. The independent Neuronpedia-inspired implementation uses an isolated behavioral review, with no upstream code, assets or hosted data incorporated.

[Read-only J-space analysis](Documentation/JSpace.md) now fits actual corpus-averaged residual Jacobians with MLX VJPs, saves model-bound operators and per-prompt matrices, and displays layer/token readouts beside ordinary logit-lens and actual-output controls. `./Scripts/run-jspace.sh` runs the bounded cached-model fixture. Fresh-model derivative probes and exact readout replay pass; these tiny-corpus fits remain exploratory semantic evidence. Live J-space interventions are not enabled. The [held-out agreement benchmark](Documentation/JSpaceBenchmark.md) compares frozen fits against ordinary-lens controls with paired token ranks, exact repeated readouts and explicit timing/memory costs.

A dependency-free synthetic reference is also available:

```sh
swift run koda reference --output Runs/reference
swift test
```

It uses an explicitly untrained tiny causal transformer, Float64 math and JSON checkpoints. It is a correctness fixture, not a language-quality benchmark.

## Configurable data and verification

Use `Examples/smoke.json` or `Examples/geography-arithmetic.json`, or generate an editable configuration with `koda-mlx init-config`. New experiments optimize actual cast weight edits. Validation constraints govern candidate selection; policies then gate the reopened saved patch on separate validation and audit scores. `koda-mlx verify` replays a saved patch against the exact base artifact without changing base files. See [configuration and verification commands](Documentation/ExperimentConfiguration.md).

## Export a complete checkpoint

After a run is accepted and independently replayable:

```sh
./Scripts/materialize-smollm2.sh Runs/baked-expanded-001 Models/my-edited-smollm2
```

This creates a separate standard model directory, verifies every tensor, retains attribution and reloads the complete model before publication. See [usage](Documentation/Materialization.md) and [validation](Documentation/Validation-Materialization.md). Low-level tensor inspection also works without MLX:

```sh
swift run koda inspect-weights --file Models/smollm2-135m-instruct/model.safetensors
```

## Score full continuations without editing

Independent evaluation suites need no search configuration:

```sh
swift run --package-path Integrations/MLX koda-mlx evaluate-suite \
  --model Models/smollm2-135m-instruct --suite Examples/continuation-suite.json \
  --output Runs/my-suite.json
```

`KodaEvaluation` also supplies generic Swift subjects, composable async scorers, explicit outcomes, weighted aggregates and validated result artifacts without MLX or an optimizer. See [the API and suite format](Documentation/EvaluationAPI.md).

Existing experiment configurations remain usable:

```sh
swift run --package-path Integrations/MLX koda-mlx evaluate \
  --model Models/smollm2-135m-instruct --config Examples/continuation-phrases.json \
  --output Runs/my-evaluation.json
```

Full-continuation scoring is the default for new configurations. Token-level evidence, conditional NLL, KL, sequence/token accuracy and correctly weighted corpus perplexity are recorded. Historical first-token reports retain their semantics. See [metric definitions](Documentation/ContinuationScoring.md) and [validation](Documentation/Validation-Continuation.md).

## Inspect and patch activations

Save bounded token rows from a named linear output and explicitly map them into another prompt. The native adapter verifies checkpoint/tokenizer identity, recaptures source values, measures full-continuation effects and restores the original model. See [commands and Swift APIs](Documentation/Activations.md) and [real-model validation](Documentation/Validation-Activations.md). Self-patching was an exact no-op; a cross-prompt patch produced a reproducible effect.

## Native integration

Invocation-aware metadata tracing records repeated calls and shared registered aliases without retaining tensor payloads:

```sh
swift run --package-path Integrations/MLX koda-mlx trace \
  --model Models/smollm2-135m-instruct \
  --sites model.layers.0.self_attn.q_proj,model.layers.0.mlp.down_proj \
  --prompt 'The capital of France is' --output Runs/my-metadata-trace.json
```

The standalone `KodaTracing` library and native adapter keep coverage, completion and numerical parity separate. See [metadata tracing](Documentation/MetadataTracing.md) and [validation](Documentation/Validation-MetadataTracing.md).

The optional MLX package keeps the core and optimizer independently buildable:

```sh
swift test --package-path Integrations/MLX
swift run --package-path Integrations/MLX koda-mlx inspect --model Models/smollm2-135m-instruct
```

Koda code is Swift. MLX supplies C++/Metal computation; Tokenizers supplies local tokenization. Selected dependencies are pinned in the integration manifest and `Package.resolved`. Apple silicon with Xcode is the tested configuration; this prototype was exercised with Swift 6.4/Xcode 27.1 on a 16 GB Mac.

## Scope

The native experiment captures the final unpadded token from one selected linear projection and projects that contribution at every evaluated context position. It does not intercept a complete residual stream. The smoke fixture contrasts geography and arithmetic prompts; larger examples include full phrase continuations. New configurations score every target token; legacy first-token mode is explicit. It is not a refusal-removal benchmark or evidence of general capability preservation.

Runtime output projection and a cast weight patch can differ numerically. The report explicitly checks their agreement at an absolute logit tolerance and scores the baked patch separately. An exported patch is an experimental candidate, not an approved production model. Editing an existing packed quantized parameter remains unsupported; complete dense-to-quantized checkpoint conversion has a separate workflow. Runtime interposition has dense and quantized tests.

See [full-continuation validation](Documentation/Validation-Continuation.md), [complete-checkpoint validation](Documentation/Validation-Materialization.md), [baked-weight search validation](Documentation/Validation-BakedSearch.md), [policy and replay validation](Documentation/Validation-2026-11-08.md), [original validation](Documentation/Validation.md), [implementation and limitations](Documentation/Prototype.md), [research assessment](Research/Assessment.md), [provenance/notices](ThirdPartyNotices/README.md), and [working rules](AGENTS.md). An optional Apple Evaluations package now runs matched metric comparisons; a Kapitsa adapter remains future work.

Both CLIs support cooperative SIGINT/SIGTERM cancellation. Interrupted directory work has locked ownership, synced trial diagnostics and explicit recovery for inspection. See [lifecycle commands](Documentation/Lifecycle.md), [fresh-build validation](Documentation/Validation-Lifecycle.md) and [the requirement audit](Documentation/RequirementAudit.md).

## Expanded observation and reproducibility

[Invocation capture/patching and semantic observation](Documentation/InvocationAndSemanticCapture.md) add selected-call values, actual residual boundaries and rotated Q/K/V/attention-context snapshots. Semantic capture is observation-only and scoped to the pinned Llama/Qwen2 adapters.

[Benchmarks, complete quantization and Apple comparison](Documentation/BenchmarksAndApple.md) cover the pinned Qwen2.5-0.5B checkpoint, complete MLX-layout 4-bit conversion, 64 held-out invented cases, repeated measurements and optional CI. [Current validation](Documentation/PlatformExpansion-2026-11-09.md) records actual results and limits.

## Run a causal experiment

```sh
./Scripts/run-causal.sh
```

This loads the cached model once, sweeps Linear calls and real attention-context patches on paired prompts, applies declared discovery preservation limits, freezes a feasible site when available, and measures held-out recovery and unrelated-prompt preservation. The new run contains `report.html`, token-level JSON and verified source snapshots. See [commands and contracts](Documentation/CausalExperiments.md) and [results, speed and preservation costs](Documentation/Validation-Causal-2026-11-09.md).

Read-only evaluation now offers MLX Float32 reductions plus an explicit Double reference/oracle comparison. A separately licensed, pinned ARC-Challenge subset adds frozen validation/test scoring with uncertainty; its [data notice](Examples/Data/ARCChallenge/NOTICE.md) is separate from Koda's MIT code.

The default causal example now uses bounded batched reductions and worst-case preservation constraints. A run with no feasible discovery site retains its diagnostic report, skips audit inference and exits 2. [Current batching/policy results](Documentation/Validation-BatchingAndPolicy-2026-11-09.md) include exact compatibility checks and the limits of the selected sites.
