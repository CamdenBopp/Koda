# Batched scoring and discovery preservation limits — 2026-11-09

The continuation milestone is complete: read-only likelihood defaults to a bounded batched MLX producer, causal sweeps can enforce declared discovery preservation limits, and no-feasible-site results are complete diagnostic artifacts. The original Double/rowwise producers and historical causal artifacts remain usable. Koda-owned runtime remains Swift, with existing MLX C++/Metal dependencies. No additional upstream implementation was inspected or adopted.

## Real scoring checks

All three cached checkpoints completed one excluded warmup and two measured 64-case likelihood runs. Within each producer, every repeated token score was identical. Against the host Double reference, every target ID and predicted token matched, and maximum per-token NLL differences were unchanged from the original rowwise Float32 implementation:

| Model | Scored tokens | Maximum NLL difference from Double | Batched wall seconds, runs 1 / 2 | Scoring seconds, runs 1 / 2 |
| --- | ---: | ---: | --- | --- |
| SmolLM2 BF16 | 174 | 0.000000741323 | 2.713 / 2.715 | 0.700 / 0.704 |
| Qwen BF16 | 167 | 0.000001078834 | 5.295 / 5.275 | 1.965 / 1.960 |
| Qwen 4-bit | 167 | 0.000001021154 | 4.738 / 4.571 | 1.951 / 1.932 |

For Qwen 4-bit, the earlier same-host rowwise producer took 8.079 / 8.046 seconds overall and 5.302 / 5.308 seconds in scoring. Batching reduces mean scoring time by about **2.7×** and mean wall time by about **1.7×** from that implementation. Relative to the preserved Double control (19.297 / 19.273 seconds overall, 16.316 / 16.270 seconds scoring), the observed means are about **4.1× faster overall and 8.4× faster in scoring**. Completed forward time for the batched run was 1.714 / 1.577 seconds; scoring is now comparable to forward time on this short fixture.

Memory is reported independently: Qwen 4-bit peak MLX bytes were 535,415,416 and cumulative process RSS reached 645,660,672 bytes, including warmup. These are process high-water observations, not allocation deltas. Measurements are two-repeat development-host observations on the same 16 GB Apple silicon machine, without controlled thermal/power conditions. They do not establish generation throughput or performance versus Apple inference.

Suite adapter 3 / `mlx-centered-float32-batched-1` names the new policy. It admits at most 16 rows and 2,097,152 work elements per chunk (8 MiB per Float32 vocabulary-shaped work tensor), transfers compact results, and aggregates in target order on the host in Double. The aggregate work/process memory can exceed a single tensor's bound. Adapters 1 and 2 remain unchanged and selectable. Separate producer identities preserve historical fingerprints; causal schema 1 explicitly continues using rowwise Float32. Search/export scoring remains Double.

The frozen ARC subset also ran with the new separately identified multiple-choice producer. All three models retained their previous validation/test selections and counts: Smol 3/16 and 13/64, dense Qwen 9/16 and 29/64, 4-bit Qwen 9/16 and 31/64. Data, prompt, choice ordering and split selection did not change, and test scores were not used to tune the prompt. These remain fixed-subset scores, not full ARC results.

## Discovery policy and audit separation

`Examples/causal-preservation.json` declares minimum equal-case discovery NLL gain 0.01, maximum preservation NLL increase 0.25, and maximum preservation forward KL 0.1. These illustrative limits were chosen from discovery observations before the version-2 audit runs. Each preservation bound checks the maximum **case-level token mean** across all discovery donor/probe pairs; it is not a bound on every individual token. Full token evidence is retained.

| Model | Previous recovery-only choice | Feasible choice under declared limits | Maximum discovery preservation ΔNLL / KL | Audit mean NLL gain |
| --- | --- | --- | --- | ---: |
| SmolLM2 BF16 | `mlp-0` | `mlp-1` | 0.039663 / 0.020066 | 0.047134 |
| Qwen BF16 | `mlp-0` | `attention-0` | 0.148471 / 0.063012 | -0.003743 |
| Qwen 4-bit | `mlp-0` | none | not applicable | unavailable |

The old MLP-0 sites have worst discovery preservation NLL increases around 6–7 and fail these limits. The selected Smol site is less disruptive on the declared probes, but its four-case audit bootstrap interval is [-0.018232, 0.096518]. Dense Qwen's audit interval is [-0.022344, 0.009894], with a slightly negative mean. These results do **not** establish reliable general recovery or preservation. Passing discovery constraints is not an audit-quality or production-model acceptance decision. No weights were changed/exported.

The 4-bit run has no feasible site. It saves all 24 discovery records and 24 source payloads, records every candidate's observed values/bounds/pass flags, skips audit inference, records `auditCaseCount: 0`, omits selected-site/audit metrics and exits **2**. The strict zero-change Smol control in `Examples/causal-no-feasible.json` exercises the same path. Both rejected runs made exactly **230 forwards with one model load**, versus **278 forwards / 28 records** for selected-and-audited runs. The saved artifact is a complete policy-rejection diagnostic, not an accepted intervention or infrastructure failure.

Every real source recapture, disabled-wrapper parity and target/probe restoration difference was zero. Source model hashes were checked unchanged. The new native report validator reconstructs decisions solely from discovery, checks execution order and expected forward counts, and rejects fabricated audit values or changed feasibility flags.

## Verification and compatibility

**104 tests passed:** 61 core (40 main, 7 evaluation, 7 tracing, 7 analysis), 41 native MLX and 2 optional Apple comparison tests. New fixtures cover bounded chunk admission, target ordering through multiple chunks, large-vocabulary chunk boundaries, row-specific targets, Float32/FP16/BF16 ties, huge common offsets, nonfinite rejection, paired KL, worst-probe gating despite a benign average, stable feasible ties, no feasible candidate, audit exclusion, legacy optional-field encoding and diagnostic-report corruption.

The updated `Scripts/run-causal.sh` default ran end to end and selected Smol `mlp-1`. The extended `Scripts/validate-native.sh` ran locally: batched benchmark, metadata trace, semantic capture, live Apple comparison, constrained sweep/artifact checks, frozen public benchmark and expected policy-rejection control. Apple independently matched aggregates over the 64 cases / 174 scored tokens of the new frozen outputs. The workflow bundles ARC notices with its data-bearing reports. No remote CI was executed.

Historical schema-1 causal artifacts still load and validate; omitted `numerics`/`selectionPolicy` stay omitted. Their original fingerprints and recovery-only decisions are preserved. Generic semantic snapshots remain read-only; the separate attention-context intervention scope is unchanged, and full residual replacement remains unsupported. Generated HTML structure, status text, values and local links were checked; visual browser review is not claimed.

Local ignored evidence:

- `Runs/batched-{smol,qwen-dense,qwen-4bit}-benchmark-001/` and `*-oracle-001.json`: immutable timing runs and Double comparison.
- `Runs/batched-arc-{smol,qwen-dense,qwen-4bit}-001.json`: unchanged frozen public benchmark choices/counts.
- `Runs/preservation-{smol,qwen-dense,qwen-4bit}-001/`: selected or no-feasible reports and all source evidence.
- `Runs/preservation-strict-control-001/`: zero-change rejection with no audit.
- `Runs/preservation-wrapper-001/`: actual updated one-command entry point.
- `Runs/ci-batching-policy-001/`: complete local CI-equivalent workflow and data notices.

[Compact checked-in evidence](Validation-BatchingAndPolicy-2026-11-09.json) records hashes and measurements. [Commands and policy semantics](CausalExperiments.md) explain the default, legacy mode and exit codes.
