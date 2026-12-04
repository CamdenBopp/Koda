# TorchLens assessment for Koda

Reviewed 2026-11-09 through a fresh analyst restricted to `johnmarktaylor91/torchlens`, pinned at `17ae0c1b2eb3932225ff961807ae8b3d83805a45`. The coordinator consumed only the [sanitized behavioral specification](Specs/torchlens.md) and first-party Koda documents. Upstream code was not copied, translated or added as a dependency. This was static research; upstream tests were inspected by the analyst and were not executed.

## Decision

Use TorchLens as a source of execution-provenance, snapshot and validation requirements. The reviewed work is particularly relevant to Koda's next instrumentation layer. Its operation-level trace describes a concrete execution, including functional operations and repeated module calls. The separate [TransformerLens specification](Specs/transformerlens.md) supplies transformer-specific semantic distinctions such as residual contributions, Q/K/V, normalization and attention. Those two sets of requirements are complementary.

The pinned root license is **Apache-2.0**. The analyst also recorded additional attribution/asset inventories and inconsistent license prose. Research does not adopt those components or settle their distribution requirements; preserve the pinned evidence before any future incorporation. No fixtures, assets, notices or implementation were imported in this review.

## Fit with the current platform

| Concern | Verified Koda scope | Requirement gained from this review |
| --- | --- | --- |
| Observation boundary | Named ordinary/quantized Linear outputs; one invocation per forward | Distinguish a selected site, an observed operation graph and an opaque region. Report actual coverage. |
| Identity | Model/tokenizer/backend, path, shape/dtype, tokens and positions | Separate run, module instance/address, invocation, operation occurrence and tensor-value version. A display path or shared weights cannot identify every call. |
| Snapshot lifetime | Copied selected CPU rows, recapture and explicit aligned replacement | Preserve call-time values despite later mutation, deferred execution, restoration and allocation release. Equal values do not establish aliasing. |
| Memory | Bounded selected rows/JSON/workspace plus separate backend-memory observations | Metadata, value retention, transfers and streaming need distinct budgets. Selection after full capture is not evidence of reduced peak memory. |
| Validation | Disabled-wrapper parity, source recapture, restoration, continuation effects and exported-weight replay | Report coverage, replay availability, numerical agreement and dependency evidence separately. An output match or graph drawing does not prove complete dependency capture. |
| Backend | MLX Swift integration with explicit model access | The reviewed TorchLens preview uses Python MLX. Its interception and execution behavior is not evidence that Swift exposes equivalent hooks. |

See the existing [activation contracts](../Documentation/Activations.md) and [requirement audit](../Documentation/RequirementAudit.md) for the implemented side of this comparison. The right-hand column is proposed work, not newly implemented capability.

## Recommended sequence

1. **Specify invocation-aware trace records.** Add an independent trace artifact contract with within-run occurrence identities, explicit selected-site coverage, and declared materialization/timing boundaries. Preserve activation snapshot schema 1 and its repeated-invocation rejection until an explicit call selector is supported and tested. Never infer which property alias was used merely from a shared module object.
2. **Prove a small native observation experiment.** Start with existing supported Linear sites and bounded metadata/selected values. Keep these records labeled as selected-site observations. A backend-wide operation graph needs separate isolated MLX public-capability research and a Swift/C++ experiment before it can be advertised. Treat fused/compiled interiors and unknown dependencies explicitly.
3. **Gate broader capture on independent fixtures.** The specification proposes fresh affine shared-call, branch/repetition, overlapping-storage, missing-dependency, lazy-failure and retention fixtures. Require the relevant evidence before enabling a capability. Extend the current no-op patch, baseline, cancellation/restoration and model-identity tests rather than weakening their contracts.
4. **Build graph inspection after provenance is dependable.** Dependency validation, graph reuse, alias-aware mutation, streaming and visual exports can follow verified native support. Backward/autograd capture, generation/KV-cache traces and arbitrary-rank editing retain their own prerequisites.

This sequence adds useful native analysis while retaining Koda's Swift-first runtime and existing memory/identity safeguards. It adopts requirements and independent tests; it does not propose translating Python instrumentation or importing TorchLens as a runtime dependency.

## Implemented native slice — 2026-11-09

`KodaTracing` and `NativeExperiment.trace` now implement bounded selected-Linear metadata records, run/module/invocation/output-occurrence IDs, registered shared aliases, reached/unobserved counts, explicit coverage and completion qualifiers, independent input fingerprints and numerical wrapper/restoration checks. Dense/quantized alias fixtures and a real SmolLM2 two-site trace are verified. See [API/limits](../Documentation/MetadataTracing.md) and [validation](../Documentation/Validation-MetadataTracing.md). This does not implement backend-wide operation interception, stored tensor values, alias/version analysis, dependency validation or call-specific patching; the remaining recommended sequence stays capability-gated.

## Evidence limits

The analyst found useful documented behavior and concrete test assertions, including negative assertions. Neither those tests nor the Python MLX preview were run in this review. The preview declares exclusions including true backward capture, streaming, structure-only capture, RNG replay and transformed entry points. Some selected-payload policies can run after a full capture. Dynamic traces describe the path taken, and compiled/opaque/stateful behavior limits validation conclusions. Performance, native Swift feasibility and universal graph completeness remain unestablished.

## Expanded native slice — 2026-11-09

The earlier paragraph describes the initial metadata-only slice. Separate invocation snapshots now retain bounded selected-call values and support selected-call patching with source recapture; native trace schema 2 checks all input positions. Actual residual and attention snapshots are scoped observation-only integrations. See [contracts](../Documentation/InvocationAndSemanticCapture.md) and [verified expansion](../Documentation/PlatformExpansion-2026-11-09.md). Dependency/storage/mutation graph analysis and replay remain unimplemented; no TorchLens code or dependency was adopted.
