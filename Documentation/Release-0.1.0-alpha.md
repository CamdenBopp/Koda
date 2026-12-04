# Koda 0.1.0-alpha

Koda is a Swift-first research platform for model weight editing, evaluation and mechanistic interpretability. This initial public alpha shares reusable libraries, reproducible fixtures and optional native model integrations. APIs and schemas may change; component-specific numeric producers and compatibility rules remain authoritative.

## Installation

Clone the `v0.1.0-alpha` source tag from [CamdenBopp/Koda](https://github.com/CamdenBopp/Koda), select a complete Xcode toolchain, and follow [setup](Setup.md). The quickest model-free path is:

```sh
./Scripts/bootstrap.sh
swift test
swift run koda --version
swift run koda pruning-demo --output Runs/my-pruning-demo
swift run koda check-pruning-demo --run Runs/my-pruning-demo
```

The core manifest requires Swift 6.0 and declares macOS 14. Local validation used Swift 6.4, Xcode 27.1 and macOS 27.2 on Apple silicon; that deployment declaration does not establish runtime coverage for every older system. The optional MLX package requires Swift 6.3 or newer, Apple silicon and the Metal toolchain. The optional Apple comparison package requires Swift 6.4 and the installed macOS 27 SDK/framework. Model downloads are explicit and separate from inference. There is no required Python runtime.

## What to expect

The source includes independent evaluation/optimization/serialization libraries, selected native model editing and activation workflows, a local feature/J-space viewer, and Shears-inspired expert-pruning/healing foundations. See the [feature-status table](FeatureStatus.md) for exact coverage.

Numerical replay and source-byte fidelity are the strongest current evidence. They do not establish beneficial model edits. Tiny J-space fits have mixed agreement metrics, and the untrained MoE healing fixture worsens held-out error despite lower training loss. There is no production MoE adapter, QAT/GGUF, live J-space/feature steering or guaranteed capability-preservation claim.

## Validation and distribution

`Scripts/validate-release.sh` runs the core tests, builds optimized CLI/explorer products and exercises pruning, byte-level export and adapter fitting/replay without a downloaded model. GitHub Actions runs this path on hosted macOS. An explicitly dispatched native job requires a provisioned self-hosted Apple silicon runner; it is not enabled for arbitrary pull requests. Local native/Apple results must not be described as remote CI execution.

This tag/release distributes source only. Model weights, `Runs/`, build caches and notarized application binaries are excluded. The ARC example subset has its own CC BY-SA notice; models and dependency binaries retain separate rights and notices. [ThirdPartyNotices](../ThirdPartyNotices/README.md) records research provenance, adopted dependencies and retained legal texts.

Shears-inspired pruning/healing credits **Everett Wilber (a1cd)** at `2938a6903df24ed6f9550df221192408d659d03d`; its exact MIT license and third-party notices are retained. Isolated specifications informed Koda-owned implementation. No Heretic implementation was inspected. The Jacobian-lens review explicitly records the coordinator's exposure to its public README; this workflow is information separation, not a legal clean-room guarantee.

Changes are listed in [CHANGELOG](../CHANGELOG.md). Detailed numerical evidence is in the dated validation documents, including [Shears](Validation-Shears-2026-12-03.md) and [J-space agreement](Validation-JSpaceBenchmark-2026-11-28.md). Those records retain the source hashes of the experiments that produced them; later release metadata and CLI version additions do not retroactively change those historical records.
