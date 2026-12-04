# Causal experiment validation — 2026-11-09

The approved next milestone is implemented: one-command causal sweeps, MLX likelihood reductions checked against Double, a frozen public multiple-choice subset with uncertainty, and actual attention-context interventions. Koda-owned runtime remains Swift. Upstream API/data reviews were isolated; no upstream implementation was inspected by the coordinator. This is information separation, not a legal clean-room guarantee.

## Real causal runs

SmolLM2-135M BF16, Qwen2.5-0.5B BF16 and its complete local 4-bit checkpoint each completed `Examples/causal-geography.json`: six declared sites × four discovery pairs, then the selected site on four disjoint audit pairs, with two preservation probes per record. Each run made **one model load, 278 forwards and 28 records**, retaining 28 source artifacts. Every source recapture error, disabled-wrapper all-position difference and restoration difference was **zero**, including preservation restoration. Source model files were rehashed unchanged.

| Model | Selected site | Audit mean NLL gain | 95% audit case bootstrap | Discovery preservation ΔNLL / KL |
| --- | --- | ---: | --- | --- |
| SmolLM2 BF16 | `mlp-0` | 1.265944 | [0.374120, 2.211964] | +2.810687 / 2.575688 |
| Qwen BF16 | `mlp-0` | 1.365605 | [0.888080, 1.842776] | +2.731721 / 0.871540 |
| Qwen 4-bit | `mlp-0` | 0.997734 | [0.561706, 1.433762] | +2.970306 / 0.894250 |

Positive NLL gain means the transplanted activation improves likelihood of the declared clean answer in the corrupted prompt. The selection uses discovery recovery only. The **large positive preservation ΔNLL is a cost**, not an improvement: transplanting that source into unrelated arithmetic/antonym prompts worsens their declared answer likelihood. No weights changed and no production/quality acceptance is implied. Four invented audit cases and exploratory selection intervals cannot establish general preservation or population effects.

The sweep also executed actual attention-context patches at layers 0, 1 and 5, preserving real causal attention and grouped heads. Discovery mean gains were small and sometimes negative, which are retained as results rather than hidden. The highest-recovery MLP site was selected before audit inference. The report includes token IDs, explicit mappings, source values, per-token predictions/NLL/KL and restoration evidence, with separate HTML summaries and JSON detail.

The new attention contract edits pre-output-projection context through the existing cache delegate, across all query heads at selected prefix positions. It is not a full residual replacement. Generic semantic snapshot behavior remains read-only. Fresh unpadded append-only prefill is the validated execution scope.

## Reduction accuracy and timing

On the identical 64-case invented likelihood suite, each new producer was compared with the preserved host Double reference using exact model/configuration identity. Every target token and predicted token matched. Maximum per-target NLL differences:

| Model | Target tokens | Maximum absolute NLL difference |
| --- | ---: | ---: |
| SmolLM2 BF16 | 174 | 0.000000741323 |
| Qwen BF16 | 167 | 0.000001078834 |
| Qwen 4-bit | 167 | 0.000001021154 |

All rows pass the declared `5e-5 + 5e-6*abs(reference)` gate. Distinct adapter/reduction policies remain in specification fingerprints; old results are not rewritten. The common first-position Smol transplant KL was 5.350184312965302 in the older Double intervention and 5.350185394287109 with the new MLX reduction (difference 0.000001081322); this is one matched-prefix check, not full-corpus KL parity. Independent tests additionally cover the KL formula, huge common offsets, deterministic ties, 151,936-entry vocabularies, Float32/FP16/BF16 conversion and nonfinite rejection.

A fresh same-binary Qwen 4-bit reference benchmark used one excluded warmup plus two measured runs. On this development host:

| Scorer | Suite wall seconds, runs 1 / 2 | Probability scoring seconds, runs 1 / 2 |
| --- | --- | --- |
| Host Double reference | 19.30 / 19.27 | 16.32 / 16.27 |
| MLX centered Float32 | 8.08 / 8.05 | 5.30 / 5.31 |

That is approximately **2.4× lower wall time and 3.1× lower scoring time** for this short suite. Completed forward times were about 1.7–1.9 seconds. MLX and process memory peaks remained around 562 MB and 648 MB respectively; these are cumulative process high-water observations, not allocation deltas. The two measured runs within each producer reproduced every NLL exactly. These are development-machine teacher-forcing measurements, without controlled thermal/power conditions or a statistical performance claim; they do not measure generation throughput or Apple inference speed.

## Public benchmark coverage

The pinned ARC-Challenge derived subset was frozen **before model evaluation**: 16 validation and 64 test questions, original source indices/text/choice order/letter-or-numeric labels retained, with exact duplicate-question exclusions specified in advance. Source pin/hashes, conversion provenance, separate CC BY-SA data notice and full declared license text are checked in. No Python/Parquet runtime is needed to run the benchmark. No prompt tuning used these test results.

| Model | Validation correct | Fixed test subset correct | Test accuracy | 95% Wilson interval |
| --- | --- | --- | ---: | --- |
| SmolLM2 BF16 | 3 / 16 | 13 / 64 | 20.3125% | [12.2734%, 31.7136%] |
| Qwen BF16 | 9 / 16 | 29 / 64 | 45.3125% | [33.7294%, 57.4264%] |
| Qwen 4-bit | 9 / 16 | 31 / 64 | 48.4375% | [36.6336%, 60.4184%] |

These are scores for the documented raw label-completion prompt and fixed subset, **not full ARC or leaderboard-compatible scores**. Wilson intervals assume independent cases. Dataset rights beyond the repository declaration and model-training contamination were not independently verified. These small results, with overlapping intervals, do not establish that quantization improves quality.

## Checks and artifacts

Current tests: **98 passed** — 59 core (40 main, 7 evaluation, 7 tracing, 5 analysis), 37 native MLX, 2 optional Apple comparison. Independent fixtures cover head/token axis preservation, one cache append, future-row NaNs/signed zero, causal recovery with no positive clean gap, overflow rejection, Wilson edges, seeded case bootstraps, split leakage, ambiguous mappings, unknown configuration fields, numeric labels and the frozen public split. Existing invocation/restoration/cancellation and historical artifact tests continue passing.

The one-command `Scripts/run-causal.sh` wrapper also ran end to end and reproduced the original specification, selected site, and every target/preservation token score exactly. CLI checks verified every source-file hash and source/model/token/site provenance. Altering a source payload is rejected by the artifact checker. SIGINT during a sweep exits 130, cleans up and publishes no completed directory. The extended native validation script runs benchmark, metadata trace, semantic observation, live Apple frozen-output comparison, causal sweep/artifact validation and the public subset. Its commands ran locally; remote CI remains unexecuted. HTML structure/content links were checked; a browser visual preview was unavailable because the browser access host was unavailable.

Local ignored evidence:

- `Runs/causal-{smol,qwen-dense,qwen-4bit}-001/`: report.html, report.json, hashed source payloads.
- `Runs/reduced-{smol,qwen-dense,qwen-4bit}-benchmark-001/`: two immutable measured runs after warmup.
- `Runs/reference-qwen-4bit-benchmark-002/`: fresh host Double timing control.
- `Runs/reduction-{smol,qwen-dense,qwen-4bit}-001.json`: per-token oracle comparison identities and maxima.
- `Runs/arc-{smol,qwen-dense,qwen-4bit}-001.json`: all 80 public questions, label scores and per-split counts/intervals.
- `Runs/ci-local-causal-001/`: complete local workflow including live Apple metric agreement on new reduced outputs.

The checked-in [compact JSON evidence](Validation-Causal-2026-11-09.json) retains hashes and measurements without model weights or large run files. See [commands, contracts and limits](CausalExperiments.md).

## Subsequent extension

The default causal example now applies optional discovery preservation constraints, and read-only scoring defaults to a separately identified batched producer. Historical artifacts and `causal-geography.json` keep their original semantics. See [batching/policy validation](Validation-BatchingAndPolicy-2026-11-09.md) for current test counts, timings and no-feasible-site evidence.
