# Weight-space programming: isolated behavioral research specification

Status: research only; no authorization to incorporate source or model artifacts. Reviewed 2026-11-09. This document describes mathematics, experimental requirements, and evidence limits without implementation text or a source translation.

## Scope and evidence boundary

The only inspected external project was `conceptcountry/weight-space-programming`, pinned to revision `01b8389db4884b467af8970cfb7f64a91abbd051` (commit date 2026-11-08). The clone is outside Koda. No upstream script was executed, no model weights were fetched, and no other repository, model implementation, external paper PDF, or model registry was inspected. The supplied working-paper URL was deliberately not fetched. The paper discussed below is the paper source committed in this repository.

The checkout has 15 tracked files. It provides paper prose, mathematical formulas, aggregate results, a seed-sweep transcript, and analysis/figure-generation material. It does **not** provide calibration traces, direction tensors, concrete edit/control manifests, the raw or graded evaluation records named in its aggregate results, or converted-weight digests. Therefore this is sufficient for a partial mathematical specification and an aggregate consistency audit, but insufficient for independent experimental reproduction.

## Intended mathematical behavior

Let a writer be a linear map from an input vector to the residual-space output, with weight matrix W. Let d be a direction in that output space, u a representative writer input, n a scalar representative output norm, and alpha the signed edit strength. These definitions use the column-vector convention; an implementation with another storage convention must preserve the same linear map.

The additive edit adds the rank-one map

**Delta W = alpha n d uᵀ / (uᵀu).**

For any input x, its additional output is **alpha n d (uᵀx)/(uᵀu)**. At x = u, that output is exactly alpha n d. Inputs orthogonal to u receive no direct contribution from this writer update. This describes a fixed weight edit, so the effect is present on every subsequent application of the edited writer, without a generation-time activation intervention. The compiled effect depends on the input projection onto u; a constant additive activation shift is only an approximation on inputs resembling the calibration mean.

The projective edit changes the map to **W − alpha d dᵀW**. For unit d, it reduces the original output component along d by a factor of 1 − alpha. At alpha = 1 that component is removed; other output components are preserved. The perturbation has rank at most one. The pinned experiment selected the additive form; its confirmation results do not establish projective-form performance.

A unit-length d is mathematically required for the stated projection interpretation and for the simple norm-matching argument below. The prose gives a random **unit** control and claims identical perturbation norm but does not explicitly document how fitted directions are normalized. Normalizing a nonzero fitted contrast is a necessary independent interpretation, **not a verified calibration procedure from the published artifacts**. Zero or non-finite directions and zero or non-finite uᵀu leave these formulas undefined and should be rejected by any independent contract; the repository does not specify such failure behavior.

Under Euclidean vector norms and the Frobenius matrix norm, the additive perturbation magnitude is |alpha| n ||d|| / ||u||. For unit d it becomes |alpha| n / ||u||. The paper uses norm notation without explicitly identifying the matrix norm. Consequently its approximate relative perturbation of 0.5% cannot be independently checked or treated as a precise norm convention.

## Calibration and selection contract

Reported discovery data is the MATH training split, separate from confirmation benchmarks: 48 level-5 problems, six generated traces per problem, a 4,000-token cap, then one activation-recording forward pass per trace, totaling 288 passes. Reported activation groups are ordinary thinking tokens, positions immediately preceding verification language, the last 48 tokens before the end-of-thinking marker, and the first 1,536 thinking tokens. Each candidate writer also needs a mean thinking-token input u and a mean output norm n. A mean of output norms is distinct from the norm of a mean output.

Three direction families are described:

- Short-versus-long: short correct traces minus long correct traces for the same problem, with 22 reported problem pairs.
- Verification: pre-verification positions contrasted with other positions.
- Conclusion: positions immediately before the end of thinking contrasted with other positions.

The reported conclusion/short-versus-long cosine similarity is 0.35–0.83 across layers. This is a claim about unavailable calibration outputs, not an independently verified measurement.

A separate screen of 64 fresh training problems reportedly selected the conclusion additive edit at alpha = 0.1, applied to the down-projections of nine alternating layers labeled 32, 34, 36, 38, 40, 42, 44, 46, and 48. Layer numbering convention is not stated. The reported dose screen compares alpha = 0.05 and 0.1: mean tokens 2,086.2 versus 1,833.4, and accuracy improvements +6.3 versus +7.0 points. Neither screen data nor selection logs are present.

Exact reproduction remains underdetermined: prompt IDs/text, dataset revision, generation and per-layer random seeds, verification phrase rules, end-of-thinking token identity, activation position relative to the writer, contrast weighting across tokens/traces/problems, handling of short or truncated traces, normalization order, writer indexing, and calibration tensors are absent. The prose identifies contrasts but does not resolve these choices. No exact tensor or complete calibration recipe should be inferred from these descriptions.

## Norm-matched orthogonal control

For each edited additive writer, use a random unit output-space direction r orthogonal to fitted unit d while holding W, u, n, alpha, writer selection, and model conversion procedure fixed. A per-layer random seed is reported, but seed values and random distribution are not published. Orthogonality and unit length, rather than any particular sampler, are the available behavioral requirements. In output dimension greater than one, these conditions imply a random direction in the complement of d.

For the additive form, replacing d by r preserves perturbation Frobenius norm exactly under the stated norm convention. A meaningful audit would measure both perturbations and their difference from their respective unedited writer, and verify orthogonality and norm equality per writer. No published tensors permit those checks here. Equal alpha alone does **not** guarantee norm matching for projective edits: the magnitude also depends on ||dᵀW|| versus ||rᵀW||. The reported confirmation control applies to the selected additive edit.

The study reports one random control direction per layer at one magnitude. A confidence interval over evaluation problems does not quantify variability over alternative random control directions. Phrases asserting that a random edit “does nothing” exceed what a single control and intervals overlapping zero establish; the bounded finding is a lack of a clearly detected effect for this particular reported control.

## Quantization and inference assumptions

The paper identifies the subject as Qwen3.8-27B in thinking mode, served by Actual Computer with Q8_0 GGUF weights and stock multi-token-prediction draft, on one GB10 accelerator. These identities were not verified against external model or engine sources. All three arms reportedly use identical harness, seeds, 32,768-token cap, and sampling: temperature 1.0, top-p 0.95, top-k 20, presence penalty 0, repetition penalty 1.0. They reportedly originate from BF16 weights and receive one same-tool, same-type Q8_0 conversion per arm.

Thus the actual evaluation claim concerns edited weights **served at Q8_0**, not unquantized BF16 inference. The repository lists BF16, FP8, NVFP4A16, Q8_0, and Q4_K_M deployments, but reports no separate BF16, FP8, NVFP4, or 4-bit preservation study. BF16 is a claimed source precision, not a separately evaluated arm. Conversion parameters, tool revisions, actual arm digests, tensor deltas after quantization, and draft-model interactions are unavailable. The edit effect cannot be assumed to survive another quantizer, bit width, engine, or model family.

## Evaluation and coverage requirements

Confirmation is reported as GPQA Diamond: 198 problems × two samples; IFBench: 300 problems × one sample; LiveCodeBench v6: 131 problems × one sample, on base, edit, and control. Expected retained rows are 396, 300, and 131 per arm respectively: 827 per arm and 2,481 across three arms. GPQA retains only sample indices 0 and 1. The reported extra GPQA samples must be excluded at **every** consumer of the contaminated raw records, including correctness, tokens, truncation, and any fixed-budget simulation.

The aggregate GPQA census is internally arithmetically consistent:

| Arm | Before filter | Before-filter coverage | After filter |
|---|---:|---|---:|
| Base | 406 | 192 problems × 2, 2 × 3, 4 × 4 | 396; 198 × 2 |
| Edit | 792 | 198 problems × 4 | 396; 198 × 2 |
| Control | 396 | 198 problems × 2 | 396; 198 × 2 |

Those numbers are **reported metadata**. No actual IDs, sample keys, rows, or grades are supplied to prove them. A reliable independent evaluation must reject duplicate problem/sample records, malformed records, unexpected sample indices, inconsistent problem sets, missing required samples, and mismatched scoring/raw coverage. Matching counts alone is insufficient. The inspected analysis material pairs comparisons on the intersection of available problem IDs; it does not itself establish that all arms have the exact required common set or that graded scores used the same retained sample indices. Grade-level sample filtering cannot be verified from the aggregates.

Reported accuracy averages samples within each problem, then gives each problem equal weight. Pairwise changes are computed on paired per-problem scores. Token counts likewise average samples within a problem before averaging problems. Truncations count retained samples whose finish status indicates a length limit; these are sample counts, not counts of distinct truncated problems. The raw token field is labeled as thinking tokens by the paper, but missing records and engine semantics prevent verification that it excludes answer tokens.

Reported accuracy confidence intervals are percentile intervals from 10,000 bootstrap resamples over paired problems, with seed 20261107. Reported token intervals resample paired per-problem token differences and divide by a **fixed observed reference-arm mean**. They are not intervals formed by repeatedly recomputing a ratio of resampled arm means. This distinction must remain explicit when comparing independently computed uncertainty. The reference arm is base or control according to the comparison.

The stated pre-confirmation success rule is either a positive accuracy improvement whose 95% CI excludes zero, or at least a 15% mean-token reduction with accuracy CI lower bound above −2 percentage points; additionally beat the norm-matched control, exhibit dose response, and avoid instruction-following regression. A dated independent preregistration record is absent, so the chronology cannot be verified. The paper acknowledges ambiguity about how the control clause inherits the two-part rule and places its conclusion on GPQA and LiveCodeBench.

## Published aggregate outcomes and bounded audit

The following are observations of the committed aggregate file, **not independently reproduced benchmark outcomes**. Accuracy and accuracy deltas are percentage points; token deltas are relative percent. Base, edit, and control refer to the three reported arms.

| Benchmark | Accuracy base / edit / control | Edit − base (95% CI) | Edit − control (95% CI) | Control − base (95% CI) |
|---|---|---|---|---|
| GPQA Diamond | 81.82 / 86.11 / 80.81 | +4.29 [1.77, 7.07] | +5.30 [2.78, 8.08] | −1.01 [−3.28, 1.26] |
| IFBench | 79.33 / 82.67 / 78.00 | +3.33 [−1.00, 7.67] | +4.67 [0.33, 9.33] | −1.33 [−6.00, 3.33] |
| LiveCodeBench v6 | 58.02 / 70.99 / 61.07 | +12.98 [6.11, 20.61] | +9.92 [3.82, 16.79] | +3.05 [−3.82, 9.92] |

| Benchmark | Tokens base / edit / control | Edit vs base (95% CI) | Edit vs control (95% CI) | Control vs base (95% CI) | Truncations base / edit / control |
|---|---|---|---|---|---|
| GPQA Diamond | 11,955.1 / 8,372.7 / 11,981.0 | −30.0 [−35.5, −24.6] | −30.1 [−36.1, −24.4] | +0.2 [−3.6, 4.1] | 60 / 35 / 58 |
| IFBench | 7,858.1 / 3,606.8 / 7,848.0 | −54.1 [−62.9, −45.6] | −54.0 [−63.0, −45.6] | −0.1 [−8.5, 8.4] | 12 / 1 / 12 |
| LiveCodeBench v6 | 16,816.6 / 11,913.6 / 16,373.5 | −29.2 [−36.2, −22.6] | −27.2 [−33.9, −20.8] | −2.6 [−7.8, 2.0] | 42 / 20 / 42 |

An independent data-only audit verified every reported better/same/worse total equals the reported paired problem count, every GPQA census histogram sums to its row total, and every token percentage agrees with the published rounded means. Accuracy deltas agree with displayed arm means within 0.01 point, as expected from rounding. These checks do not establish the truth of the input grades or their pairing.

For the two single-sample benchmarks, reported better/worse/unchanged counts also determine a hypothetical binary paired-score bootstrap distribution without access to IDs. An independent exact-distribution check broadly agrees with reported intervals. Three endpoints differ by one possible score step from the finite 10,000-resample intervals, which is compatible with Monte Carlo variation. This conditional aggregate check does not reproduce the seeded bootstrap, validate sample identity, or apply to GPQA's two-sample score differences.

The seed transcript reports IFBench edit-minus-control lower CI bounds at zero for 2 of 10 seeds, so the paper declines to claim this control clause. GPQA lower bounds are reported +2.78 across five tested seeds; LiveCodeBench bounds range +3.05 to +3.82 across five. The actual bootstrap inputs are absent, so these statements cannot be recomputed.

The 131,072-token robustness rerun is reported incomplete: 5 of 48 planned sample pairs across 24 planned problems, 11 placeholder pairs excluded, and 191,055 generated tokens. No robustness result is reported. Those coverage figures are aggregate claims without the run output. Truncation at the ordinary cap remains a material limit on interpreting token savings as reduced reasoning effort rather than changed failure behavior.

## Availability, licensing, and reuse boundary

The repository contains an Apache License 2.0 text and a NOTICE attributing Weight-Space Programming to Concept Country, copyright 2026. NOTICE separately identifies the subject model as Alibaba Cloud/Apache-2.0 and the evaluation engine's llama.cpp lineage as MIT licensed. Those third-party statements are recorded as repository notices, not verified licenses of separately retrieved upstream projects. No weights are distributed in this checkout.

The paper claims publication of all graded records, direction tensors, specifications, and weight digests, but the pinned tree has none of those artifacts. All 18 raw/graded paths named in the aggregate provenance are absent. Their 12-hex digest prefixes cannot be checked. Repository access succeeded; the limitation is missing committed artifacts, not an inaccessible supplied PDF or attempted external download.

This review grants no additional reuse permission. Any later incorporation of covered source or derivative material requires a separate decision and the applicable license/notice obligations, including Apache license delivery, retention of applicable notices, and modification notices where required. No source was incorporated, translated, or executed, and no Koda implementation was inspected or changed. Compact provenance and exact missing paths are recorded in the adjacent artifact JSON.
