# Repeatable local setup

Koda 0.1.0-alpha is distributed as source. Install a complete Xcode toolchain and select it before building; Command Line Tools alone do not provide the optional Metal/Apple SDK environment.

| Component | Declared requirement | Recorded local validation |
|---|---|---|
| Core libraries/CLI/explorer | Swift 6.0 manifest, macOS 14 deployment | Swift 6.4, Xcode 27.1, macOS 27.2 |
| Optional native MLX | Swift 6.3+, Apple silicon, full Xcode/Metal | Same local toolchain, pinned MLX dependencies |
| Optional Apple Evaluations comparison | Swift 6.4, macOS 27 SDK/framework | Installed SDK on the recorded local machine |

Deployment declarations do not establish runtime validation of every older OS/compiler combination. The recorded machine has 16 GB memory; that is a test environment, not a universal memory requirement or guarantee. Koda-owned implementation is Swift; optional MLX supplies C++/Metal. No Python runtime is required by these commands.

From a fresh project directory:

```sh
git clone --branch v0.1.0-alpha https://github.com/CamdenBopp/Koda.git
cd Koda
./Scripts/bootstrap.sh
swift test
swift run koda --version
swift run koda pruning-demo --output Runs/my-pruning-demo
swift run koda check-pruning-demo --run Runs/my-pruning-demo
```

The model-free path downloads no checkpoint. To opt into local language-model execution:

```sh
swift test --package-path Integrations/MLX
./Scripts/download-smollm2.sh
./Scripts/run-smollm2.sh
```

That final command performs a bounded experiment. Exit 2 is a saved policy rejection with diagnostics, not a setup failure. Use a fresh output path when repeating a run. See [configuration](ExperimentConfiguration.md), [independent evaluation](EvaluationAPI.md), [activations](Activations.md) and [recovery](Lifecycle.md).

Bootstrap prints the selected toolchain and creates ignored SwiftPM checkout/repository symlinks to `~/Library/Caches/KodaBuildSources`. Core, native and optional Apple package storage are separate within that cache. This keeps upstream source physically outside the first-party project. It does not inspect or translate upstream source. `KODA_BUILD_SOURCE_CACHE` can select another absolute external location before first setup; paths inside the project are refused. Repeated bootstrap is safe. Unexpected links/files or populated real checkout directories are refused rather than replaced. Existing cache layouts require explicit migration outside the project.

The model downloader fetches seven pinned non-code artifacts (about 271 MB), retains the model card and verifies their SHA-256 values. An existing cache is verified and reused. Inference does not fetch a model. Model directory symlinks are resolved before enumeration/loading, and their contents keep the same artifact identities. Models and runs remain ignored local artifacts.

For a core-only workflow after bootstrap:

```sh
swift build --target KodaEvaluation
swift run koda reference --output Runs/my-reference
swift run koda inspect-weights --file Models/smollm2-135m-instruct/model.safetensors
```

The native adapter and model download are separate from the core package. The synthetic reference is explicitly untrained and provides correctness evidence rather than a language-quality benchmark. Distribution packaging has a separate notice/model-license inventory in [ThirdPartyNotices](../ThirdPartyNotices/README.md).

For Qwen2.5 and the optional OS27 Apple framework comparison, see [benchmarks and Apple setup](BenchmarksAndApple.md). The pinned Qwen downloader verifies nine assets (about 1 GB), including its original LICENSE.

The source-alpha release check is `./Scripts/validate-release.sh Runs/my-release-check`. It runs core tests, builds optimized CLI/explorer products and executes/replays the three pruning/healing workflows. GitHub hosted CI runs that same path. Native/Apple validation is a separate explicitly dispatched job on a provisioned runner; consult [release notes](Release-0.1.0-alpha.md) and [feature status](FeatureStatus.md).
