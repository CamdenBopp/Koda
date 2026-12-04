# Additive editing validation — 2026-11-09

Implemented and exercised locally on the existing 16 GB Apple silicon Mac, macOS 27.2, Xcode 27.1 and Swift 6.4. Koda-owned implementation is Swift; existing MLX C++/Metal dependencies remain pinned. No upstream implementation was inspected by the coordinator. Paper mathematics, first-party requirements and an isolated public-generation-API specification informed the implementation. [Contracts and commands](AdditiveWeightEditing.md), [paper assessment](../Research/WeightSpaceProgrammingAssessment.md) and [machine-readable measurements](Validation-Additive-2026-11-09.json) accompany this record.

## Tests and failure handling

The following commands passed: `swift test` (69 tests), `swift test --package-path Integrations/MLX` (44), and `swift test --package-path Integrations/AppleEvaluations` (2), totaling **115 tests**. This slice adds 11 tests: two independent numerical operator tests, six generation/configuration tests and three native tests. The previous total was 104.

Operator tests use an independently calculated rectangular matrix example, arbitrary input response, unchanged bias, expected Frobenius norm, deterministic orthogonal controls, signed-zero identity and invalid scalars/axes. Native tests compare runtime/baked values to a hand-calculated oracle across Float32, Float16 and BF16, preserve mode/frozen state, independently remeasure rounded control norms, capture actual writer inputs/output norms, reject repeated capture calls and verify all-alias restoration on success, thrown error and actual task cancellation.

Generation tests partition marker/thinking/answer/unclassified/stop counts, keep absent boundaries unclassified, reject duplicate/missing/foreign/misordered samples and changed prompt tokens, detect lookahead and cache-census errors, count EOS on the last allowed candidate as a stop, reject mixed decoding/run identities, verify atomic no-overwrite artifacts and bootstrap whole problems rather than independent completions. Unknown nested configuration fields and overlapping prompts are rejected.

Live checker probes used disposable copies of an actual run. A duplicate sample with its enclosing file hash updated was rejected by census validation. Altered patch bytes, duplicate calibration evidence, a foreign control seed and missing fitted matrix evidence each exited 1 with their corresponding validation errors. Reusing the original output path exited 1 without changing its report. A real SIGINT during a SmolLM2 experiment exited 130, published no output and left no matching stage lease. The native unit test independently checks module restoration inside a cancelled task.

The helper and CI scripts pass `bash -n`. Native dispatch now includes the bounded additive experiment and artifact checker, accepting either a complete precision pass (0) or a complete recorded precision failure (2). The remote workflow was **not** executed. Existing Apple decoding/linker warnings and an Xcode build-system warning were observed; all tests completed successfully.

## Four complete local runs

Every run has base, fitted and two orthogonal control arms, with control seeds 11 and 22. The small fixture uses two MLP writers at layers 0 and 1, strength 0.02, two raw generation problems × two seeds, temperature 0.8 and a 12-candidate cap. The stop fixture uses one writer at layer 0, strength 0.002, an explicit ChatML `OK` prompt, greedy decoding and a 16-candidate cap. Calibration uses four independent first-party geography/arithmetic prompts, two per group, with last-token row selection. Full-continuation validation uses two separate prompts. There is no selection or audit claim.

| Local ignored run | Model | Writers | Seconds | Peak MLX MiB | Largest runtime/baked logit error | Largest control norm mismatch |
|---|---|---:|---:|---:|---:|---:|
| `Runs/additive-smol-001` | SmolLM2-135M BF16 | 2 | 36.67 | 279.46 | 0.694336 | 1.6344% |
| `Runs/additive-smol-stop-001` | SmolLM2-135M BF16 | 1 | 16.63 | 278.72 | 0.812500 | 1.2621% |
| `Runs/additive-qwen-001` | Qwen2.5-0.5B BF16 | 2 | 85.15 | 1021.52 | 0.781250 | 1.6506% |
| `Runs/additive-qwen-stop-001` | Qwen2.5-0.5B BF16 | 1 | 59.07 | 1008.31 | 0.515625 | 0.8642% |

All four runs failed the predeclared maximum absolute runtime/baked logit tolerance of **0.25** and exited 2 with `runtime-baked-tolerance-failed`. The threshold was not loosened after viewing results. Lower strength did not establish equivalence; different rounding paths remain material. Subsequent norm-search bookkeeping and validator hardening preserved existing reports and every saved run passes the strengthened artifact checker. This checker revalidates artifacts; it does not rerun inference.

All twelve candidate patches reopened with exact tensor names/shapes/dtypes/Float32 bit patterns. Reopened-versus-baked maximum logit error was **zero** at every validation position, and every reopened generated sample exactly matched its baked sample. Original logits restored after each scoped candidate, and base generation replayed exactly after all candidates. All calibration observation/restoration parity errors were zero. All controls met the unchanged 2% measured post-cast norm tolerance. Effective strengths and per-site norms are retained in both each native report and the JSON validation record.

The 16 arm ledgers contain **40 complete problem/seed samples**. Both small fixtures hit the 12-token cap in every arm; the SmolLM2 ChatML fixture hit its 16-token cap. Qwen's ChatML fixture generated `[3925, 151645]` (`OK`, EOS) in every arm: prefix length 16, two selected candidates, two forwards and final cache offset 17. There was no terminal/lookahead forward. All generation correctness and candidate-length deltas were zero across these comparisons. No thinking boundaries were declared, so thinking/answer counts are absent and non-stop candidates remain unclassified.

Artifact identities, report/ledger/patch SHA-256 values, source-file hashes, effective control strengths, dot products, measured norms, full paired aggregates, token/forward/cache counts and adversarial diagnostics are recorded in the JSON companion. Runs/models remain local ignored artifacts; the tracked validation summary is not a substitute for their numerical payloads. Elapsed time includes local load/hash/calibration/replay work and excludes compilation. MLX peak is a per-process high-water allocation measurement, not total process RSS or a strict memory cap.

## Interpretation

The result is a working independent additive operator, calibration/control pipeline, reversible native execution, exact serialization/reopening and complete paired generation accounting. The BF16 precision failures are retained evidence, not accepted models or infrastructure errors. Full checkpoint materialization remains behind its existing separate acceptance/replay contract.

These tiny, mostly capped first-party fixtures establish numerical and artifact behavior. Their literal graders, sample sizes, prompt formats and lack of thinking boundaries cannot establish reasoning efficiency, capability preservation or equality between random controls and baseline. There is no 27B model, Q8_0 conversion, advanced-rank method, energy measurement, long-cap confirmation or paper reproduction. A future thinking-model study needs a frozen protocol and adequate resources; these outcomes were not used to tune a purported behavioral success.
