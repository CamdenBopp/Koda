# Apple Evaluations comparison and integration direction

Reviewed 2026-11-07 from Apple's public documentation, not framework source. This is a product/API comparison, not a repository-derived implementation spec. Apple documentation is not an MIT implementation to port.

## Confirmed project direction

The user identified [Apple Evaluations](https://developer.apple.com/documentation/evaluations) as the comparison framework and approved as much Swift as practical with some C++ acceptable. Koda-owned algorithms, orchestration, APIs and tooling should use Swift. MLX's native backend is acceptable in principle; new native dependencies still need a concrete benefit and provenance review. No Python runtime should be required for Koda's core workflow.

Apple describes Evaluations as an app-feature quality framework, including custom metrics, model judges and tool-call evaluation. Its overview lists OS 27 and Xcode 27 availability. This review does not establish its weight-editing or activation-inspection capabilities, and Koda should not infer their absence from an overview.

## Comparison targets

| Area | Documented Apple surface | Proposed Koda requirement |
| --- | --- | --- |
| Evaluation definition | A Sendable Evaluation defines dataset, asynchronous subject production, evaluators and aggregation | Swift-native typed samples and outputs, with inference behind a replaceable adapter |
| Dataset input | Loader supports array, JSON/JSONL and asynchronous streams | Reproducible sample identities and split provenance, bounded streaming ingestion |
| Metric results | Metric supports pass, fail, numeric score and ignored result, with rationale; ignored results are excluded from aggregation | Explicit outcome states, eligibility counts and metric direction; distinguish unavailable/error from failure |
| Reporting | EvaluationResult exposes detailed and summary DataFrames, metadata, run errors, timing and JSON persistence | Portable per-sample records plus aggregates, errors, artifact identity and edit provenance |
| Development integration | EvaluationTrait runs evaluations in Swift Testing and attaches results | First-party Swift Testing support; optional bridge to Apple's reports when available |

Sources: [Evaluation](https://developer.apple.com/documentation/evaluations/evaluation), [Loader](https://developer.apple.com/documentation/evaluations/loader), [Metric](https://developer.apple.com/documentation/evaluations/metric), [EvaluationResult](https://developer.apple.com/documentation/evaluations/evaluationresult), [EvaluationTrait](https://developer.apple.com/documentation/evaluations/evaluationtrait).

Apple's [response evaluation guide](https://developer.apple.com/documentation/evaluations/evaluating-language-model-responses) documents model-judge scoring, transcript inspection and Xcode comparisons. Koda should eventually offer judge configuration and calibration records, paired baseline/candidate comparisons, and transcript-aware analysis. The [tool-call guide](https://developer.apple.com/documentation/evaluations/evaluating-tool-calling-behavior) provides a reference for trajectories and argument checks; Koda should keep tool correctness separate from final-answer correctness. These are desired capabilities, not implemented features.

## Koda-specific scope

Our proposed differentiation is a connected experiment: observe activations, apply a reversible intervention or validated weight edit, evaluate behavior and preservation, optimize controls, and export an auditable artifact. This is a Koda design objective, not a verified claim that Apple's framework cannot participate in such a workflow.

Keep KodaEvaluation usable without Apple's framework. Add a potential KodaAppleEvaluations integration target after verifying SDK access and API mappings. An adapter should carry Koda candidate identity into evaluation metadata, preserve skipped/error outcomes, and validate transcript/result mappings. Do not assume Apple's JSON schema or Xcode attachments can be reproduced merely by emitting similarly named fields.

## Validation status and first comparison

Local Xcode reports 27.1 (27A9275), SDK 27.0, Swift 6.4. A plain stdin `swiftc -typecheck` probe containing only `import Evaluations` failed with “no such module”. This establishes failure in that command-line context only; test-target search paths and supported Xcode integration were not investigated. No adapter, Apple sample, model inference or benchmark was run.

Start comparisons with identical invented datasets, deterministic subjects and exact numeric scorers. Check per-sample values, eligible counts, ignored cases, errors and aggregate math. Then compare a fixed real-model evaluation under matched prompts, tokenizer, decoding and precision. Report metric agreement, coverage, elapsed time and peak memory; do not publish a blanket competitiveness claim from API coverage alone.

## Follow-up — 2026-11-09

The plain-import failure above is historical. An isolated analyst established the required platform framework search path, OS27 deployment target and runtime paths, and executed independent probes. The optional `Integrations/AppleEvaluations` package now passes two tests and actually compares deterministic rows/errors/aggregates plus frozen native model metrics. See [public API investigation](AppleEvaluationsAPI.md) and [commands/scope](../Documentation/BenchmarksAndApple.md). No independent Apple model-inference or performance parity claim follows from metric agreement.
