# Jacobian-lens validation — 2026-11-09

The read-only native J-space path is implemented: actual MLX VJP fitting, exact-source model/decoder binding, retained per-prompt Jacobians, saved/reopened operators, vocabulary readouts and a native layer/token viewer. This is a numerical and artifact milestone. The tiny calibration cohorts produce mixed/noisy semantic readouts and do not establish recovery of a useful global workspace.

The coordinating agent implemented from first-party requirements and isolated math/public-API reviews. Repository implementation inspection was performed by fresh analysts. The coordinator received the public README while resolving Anthropic's official project link, and read the public paper; no implementation files were opened. No upstream code, fixtures, text corpora, lens weights, visual assets or extra dependencies were incorporated. See [method and commands](JSpace.md), [official-method specification](../Research/Specs/jacobian-lens.md), [repository provenance](../Research/Artifacts/jacobian-lens-repository.json), [MLX API contracts](../Research/Specs/mlx-jacobian-api.md), [model boundary contract](../Research/Specs/mlx-jacobian-model-api.md) and [machine-readable evidence](Validation-JSpace-2026-11-09.json). Research isolation is information separation, not a legal clean-room guarantee or complete blindness to public repository documentation.

## Tests and numerical oracles

On the existing 16 GB Apple silicon Mac, macOS 27.2, Xcode 27.1 and Swift 6.4:

| Command | Passing tests |
|---|---:|
| `swift test` | 82 |
| `swift test --package-path Integrations/MLX` | 48 |
| `swift test --package-path Integrations/AppleEvaluations` | 2 |
| Total | **132** |

Seven tests were added to the previous 125: four independent core tests and three native tests. The native oracles check connected observer gradients on a nonsymmetric matrix, causal cross-token transport whose correct estimator is `A + B/2` rather than pair normalization, and identity derivative of a true post-block perturbation with shared-alias/mode/frozen-state restoration. Thrown cancellation restores original modules. The core tests check transport orientation, equal-prompt versus token-weighted averaging on unequal-length inputs, exact masks, malformed/bounded matrices, serialization/no-overwrite behavior, full-vocabulary ranks with lowest-ID ties, complete readout census and invalid schemas/ranks.

Native package compilation and core/explorer builds pass. Helper/CI scripts pass `bash -n`. A build-system warning about a mutated MLX resource node was observed; tests completed. The optional native CI script now fits, checks and freshly verifies a bounded J-space fixture, but no remote CI execution is claimed.

## Actual-model derivative and decoder probes

Standalone probes used the same newly authored raw prompt on both cached models, two selected source layers, `skipFirst = 2`, nil caches and all source parameters promoted to Float32. Each probe checks every prompt-position vocabulary row for wrapper, decoder and restoration parity; compares analytic VJPs with central finite differences at steps 0.02 and 0.01; and checks that a later source position cannot influence an earlier target.

| Ignored local artifact | Model | Width | Sources → final target | Seconds | Maximum parity error | Causality error | Largest finite-difference discrepancy |
|---|---|---:|---|---:|---:|---:|---:|
| `Runs/jspace-smol-probe-001.json` | SmolLM2-135M | 576 | 0, 14 → 29 | 3.6376 | 0 | 0 | 0.0009370 |
| `Runs/jspace-qwen-probe-001.json` | Qwen2.5-0.5B | 896 | 0, 12 → 23 | 3.7968 | 0 | 0 | 0.0000781 |

Both pass the frozen tolerances in the usage document. Finite differences validate the derivative path; they are not used to fit the operators. A full Qwen operator fit was not run.

## Complete fitted SmolLM2 runs

Both runs use the exact cached checkpoint/tokenizer, true post-block sources, final pre-norm target 29, full Float32 parameter promotion, nil caches and `skipFirst = 16`. Calibration and inspection strings/token sequences are disjoint. Every matrix row was obtained from an actual model VJP. Matrices were averaged in Float32 with equal prompt weight, saved as data-only JSON, reopened and checked against retained per-prompt matrices. Original module identities and promoted-baseline logits restored, and source files remained unchanged.

| Local ignored directory | Cohort | Sources | Fitted matrix shapes | Reported seconds | Peak MLX MiB | Fresh matrix projection discrepancy | Exactly replayed inspections |
|---|---|---|---|---:|---:|---:|---:|
| `Runs/jspace-smol-fit-001` | 2 prompts | 0, 14 | two `[576,576]` | 84.1823 | 770.64 | 1.676×10⁻⁷ | 2 |
| `Runs/jspace-smol-six-001` | 6 prompts | 14 | one `[576,576]` | 305.0124 | 770.64 | 1.961×10⁻⁹ | 2 |

The initial cohort had token lengths 26/25 and valid-source counts 9/8. The larger cohort had token lengths 26/25/26/27/27/26 and valid counts 9/8/9/10/10/9. This unequal-length evidence is retained explicitly rather than silently token-weighting the mean. Two-prompt fit.json is 48,411,431 bytes; six-prompt fit.json is 57,584,787 bytes. These include full per-prompt matrices, not a statistical claim that the means are sufficiently calibrated.

The operators are nontrivial. Their Frobenius distances from identity are approximately 62.6259 (initial layer 0), 43.6412 (initial layer 14) and 35.8412 (six-prompt layer 14). Their respective Frobenius norms are 59.5809, 42.3415 and 34.3193. These are descriptive checks distinguishing the fit from identity transport, not semantic-quality metrics.

Each inspection selects six token positions and includes fitted-Jacobian, ordinary-logit-lens and actual-output cells. The initial run has 30 cells/inspection and 22/20 tracked token IDs; the six-prompt run has 18 cells/inspection. Reconstructed final-residual decoding matches actual model logits with maximum error zero. In the initial run every fitted source-position top-1 differs from its ordinary-lens counterpart. This demonstrates a different numerical transport, not a better interpretation.

Fresh `verify-jspace` invocations loaded the exact source model again, repeated numerical probes, checked fresh directional projections against the saved first-prompt matrices and replayed all four inspections. Every saved residual, token/display annotation, top/tracked Float32 logit, rank and cell matched exactly. Full matrix fitting was not repeated; the projection check samples directions rather than certifying all entries independently.

Elapsed figures are the native report's measurements, including probes, loading, fitting and artifact work up to report assembly. Initial admission hashing, compilation and final report validation/publication are outside some measured boundaries. MLX peak is a per-process high-water allocation measurement, not total RSS. The longer exploratory run overlapped ordinary development/UI work; these timings are not controlled throughput comparisons or general memory guarantees.

## Adversarial and cancellation behavior

Disposable copies of a real run supplied the following checks:

- Changing lens bytes fails file integrity validation.
- Removing a readout cell with an updated enclosing file hash still fails census validation.
- Changing the mean matrix with an updated file hash fails recomputation from retained prompt matrices.
- Changing frozen configuration bytes with an updated hash fails configuration binding.
- Applying the SmolLM2 lens to Qwen fails model/tokenizer/decoder/precision binding before readout inference.
- Changing a saved residual and updating its enclosing hash remains structurally self-consistent, so the non-inference checker accepts it. **Fresh replay rejects it.** This is the intended distinction between file/schema consistency and numerical model replay.
- A real SIGINT after at least 33 derivative rows exited 130, published no final output and left no matching staging lease. Cancellation waits for the current synchronous step, restores scoped modules and discards the unfinished fit. Progress is diagnostic, not resume state.

The exact errors, exit codes and cancellation progress are retained in the JSON record. No original run or model files were changed by these tests.

## Native viewer and asset audit

The SwiftUI viewer was built as a local ad hoc signed debug app. A separate debug bundle ID (`dev.koda.jspace-explorer`) kept the existing feature-explorer window separate. Native accessibility/screenshot checks verified actual readout import; fitted/ordinary mode changes with distinct labels; correct layer/token detail selection; the separately labeled actual-output row; pinning a token and updating full-vocabulary ranks/heatmap; and importing the six-prompt run directory with matched `6 calibration prompts · skip first 16` provenance. The final app at `Runs/KodaJSpaceExplorer-002.app` was left on that real-model analysis. These are observed UI checks, not repeatable automated UI or full VoiceOver coverage.

The isolated metadata-only audit of `neuronpedia/jacobian-lens` at `d2527c3cdbaa60dd4b65cbca1604921f044e989a` found no prefitted asset for the cached 135M/0.5B checkpoints or proposed Qwen3-0.6B. It cataloged 20 small-model `.pt` maps and their reported metadata/licenses, but did not download tensors or execute pickle. Exact base checkpoint/tokenizer binding is incomplete for supplied assets, so Koda did not claim compatibility or import them. See [the asset report](../Research/Specs/jacobian-lens-assets.md).

## Interpretation and remaining work

The initial two-prompt fit's top entries are mostly token fragments. The six-prompt follow-up yields some whole-word readouts and still many fragments or contextually unclear terms. It was a broader descriptive calibration with newly frozen inspection prompts, not a confirmatory test or a successful semantic-quality claim. No output token was used as an acceptance target and no numerical tolerance was loosened.

The delivered path is genuinely fitted and read-only, with validated local derivatives, decoding, artifact means, source binding and replay. It does not establish useful workspace recovery, hidden-thought access, causal necessity, improved reasoning, model welfare or consciousness. Larger and more varied calibration, held-out behavioral validation and stability studies remain necessary. Streaming/sharded large-corpus fitting, other model families, safe supplied-lens conversion and multi-token concepts are not implemented. Live J-space interventions and counterfactual generation remain separate work with their own mathematical, scope, preservation and restoration requirements. No accepted model or edited checkpoint is published by this workflow.
