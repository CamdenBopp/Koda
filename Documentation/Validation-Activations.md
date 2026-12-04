# Activation validation — 2026-11-08

All Koda-owned code was implemented from requirements and isolated public-API specifications, without inspecting upstream source. Optional MLX dependencies and the local model remain pinned as recorded in prior validation. Commands run from `/Users/camden/Koda` on the same 16 GB Apple silicon machine with Swift 6.4/Xcode 27.1/macOS 27.2.

## Automated evidence

`swift test`: **36 passed**. `swift test --package-path Integrations/MLX`: **18 passed**. New activation coverage includes:

- Float32 JSON/file round-trips preserving finite bit patterns, including negative zero, a subnormal and an adjacent mantissa; canonical snapshot fingerprint stability.
- Exact mapped-row construction, source fan-out, untouched future gold rows, rejected duplicate targets/uncaptured sources/out-of-range positions and mismatched model/producer/site/axes/dtype/width.
- Checked dimensions and bounded capture, JSON and replacement memory; malformed values and excess decoded elements fail.
- Dense and 4-bit quantized identity-layer capture/patching, exact self-patches, untouched rows, original module identity restoration on success, thrown cancellation and shape errors.
- MLX selection preserving output Float32/FP16/BF16 dtype; observed Float32 unselected negative-zero and NaN payload bits preserved on this device.
- Repeated-site rejection, invalid capture rows, incompatible simultaneous direction edits, invalid output ranks and pre-inference token vocabulary checks.

These are independently authored fixtures. Quantized and FP16 patching are unit-tested; real full-model evidence below uses the BF16 checkpoint.

## Real-model observations

Base: `HuggingFaceTB/SmolLM2-135M-Instruct` revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`. Site: `model.layers.0.mlp.down_proj`. Snapshot output: BF16 `[1,position,576]`, stored losslessly as Float32.

`Runs/activation-france-002/{snapshot,report}.json` records all five tokens of `The capital of France is`: `[504,3575,282,4649,314]`. The snapshot contains 2,880 values / 11,520 CPU bytes. Disabled-wrapper and restored next-token maximum logit errors were both **0**. Capture took 0.608 seconds including load/hash checks before report creation; MLX peak 278,646,096 bytes and process lifetime peak RSS 360,005,632 bytes. Final model rehash is after report timing.

`Runs/activation-self-002.json` applies all five rows to the same prefix and scores ` Paris, the largest city in France.` (8 target tokens). Baseline and candidate case-mean NLL were both **0.9617357199805803**, KL **0**, maximum candidate logit change **0**, source recapture **0**, restoration error **0**. This verifies an actual no-op self-patch with a longer teacher-forced context.

`Runs/activation-france-to-germany-002.json` maps only source position 3 (`France`, ID 4649) to target position 3 (`Germany`, ID 4521). Target prefix IDs: `[504,3575,282,4521,314]`; continuation ` Berlin, the largest city in Germany.` (8 targets). Mean NLL changed **0.8216368961982031 → 1.9684263251867273**; mean forward KL **0.7278290809193075**; maximum candidate logit change **11.3125**. Source recapture, disabled wrapper and restoration errors were all **0**. Runtime 1.961 seconds before final rehash; MLX peak 288,688,112 bytes, process lifetime peak RSS 380,223,488 bytes. The intervention makes this target less likely; this is an effect fixture, not an improvement claim.

`Runs/activation-france-to-germany-replay-002.json` repeated the same command in a fresh process. An independent comparison found exact equality of the full `NativeRecord`, including all eight token comparisons, plus snapshot fingerprint, alignment, source recapture and restoration checks.

Four modified snapshots were then exercised through the real native CLI: out-of-vocabulary saved token, altered finite activation value, wrong model hash and wrong recorded dtype. Each exited **1** with its specific diagnostic, and no requested result file existed. Token bounds fail before saved tokens reach model inference. Source observation values are checked again before use. The original model hashes are checked at entry and after successful capture/patch calls.

The local snapshot/report schema is 1, separate from weight-experiment report schema 4. Reports explicitly record verification tolerance `1e-4`.

`Runs/continuation-baseline-post-activation-001.json` reran the existing twelve-case full-continuation evaluation after the internal scorer was factored for standalone cases. An independent comparison found exact equality with `Runs/continuation-baseline-001.json` for all 46 target-token records, validation/audit corpus summaries, configuration fingerprint and model artifact hashes.

## Reproduce

Use the [capture and patch commands](Activations.md), choosing fresh output paths. For a self-patch, use the France prefix, Paris continuation, and `--alignment 0:0,1:1,2:2,3:3,4:4`. Repeat the cross-prompt command in another process and compare its `result`, `snapshotSHA256` and `alignment` fields. Timings and lifetime memory peaks are observations, not performance guarantees. No extra model architecture or Apple Evaluations equivalence is established.
