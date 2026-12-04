# Held-out J-space agreement benchmark

This independent Swift workflow evaluates **fixed** fitted Jacobian lenses against their ordinary logit-lens controls. It does not choose a fit, change calibration, steer generation, or measure factual correctness. It uses existing Koda readout and numerical contracts; no Metalscope repository source, assets or dependency was inspected or incorporated. The public [Metalscope article](https://nanastassacos.github.io/posts/2026/11/metalscope/) motivated held-out agreement measurement and explicit instrumentation cost reporting.

The [local validation report](Validation-JSpaceBenchmark-2026-11-28.md) records the completed small-model comparison, fresh replay, numerical results, resources and limits.

## Run and verify

```sh
./Scripts/run-jspace-benchmark.sh Runs/my-jspace-benchmark
Integrations/MLX/.build/debug/koda-mlx check-jspace-benchmark --run Runs/my-jspace-benchmark
Integrations/MLX/.build/debug/koda-mlx verify-jspace-benchmark \
  --model Models/smollm2-135m-instruct --run Runs/my-jspace-benchmark
```

The script accepts output directory, local model directory, comma-separated fitted run directories, and configuration JSON, in that order. Defaults compare `Runs/jspace-smol-fit-001` and `Runs/jspace-smol-six-001`. Models and fits must already exist. Nothing downloads or refits. Use a fresh output path. CLI options use separate key/value arguments; paths containing commas cannot be expressed in `--runs`. The programmatic Swift API accepts `[URL]` directly.

The supplied [configuration](../Examples/jspace-benchmark.json) freezes 24 first-party paragraphs, eight explicit relative positions per paragraph (`-9` through `-2`), minimum position 16, maximum length 64, layer 14 and three repetitions. Its file SHA-256 before first inference was `a451bfa783dedbb07ade9c771bcc1595186c6beea79c3c5cdb2ff1a5b2f4cd45`. Frozen configuration identity also has a canonical JSON fingerprint saved in the report. No automatic prompt changes, truncation or skipping occur. Every requested position must resolve at or after the leading exclusion and before the final input token.

All supplied fit reports/archives are structurally checked before use. Selected layers must exist in every fit, numerical/model/tokenizer bindings must match exactly, and the benchmark leading exclusion must cover every fit's exclusion. A derived view of each lens selects the identical layer set without changing original fit files. Original lens artifacts, their fingerprints, source report/archive hashes and source configurations are retained. Source configurations include prior inspection prompts, which are excluded along with calibration. Case-insensitive whitespace-normalized containment, exact token-ID overlap with source prompts and token-identical benchmark duplicates are rejected. This is separation from the recorded supplied fits, not proof of absence from pretraining, other experiments or human knowledge.

## Measurement contract

For each selected position `p`, the target is the **final model's greedy next-token prediction from context through p**. Both lenses are scored against that same target at p. It is not the ground-truth next token present in the paragraph. Causal full-prefix execution cannot use future positions; actual token IDs and positions remain saved.

Each source layer reports top-1 agreement, hit@10, mean full-vocabulary rank and mean reciprocal rank. The native metric producer is versioned as `koda-jspace-agreement-1` alongside the exact J-space numerical producer. Higher agreement/hit/MRR and lower rank indicate closer agreement with the final model. Ranks are one-based and exact Float32 logit ties favor the lowest token ID. Top-10 scores are unfiltered; display text does not determine vocabulary inclusion.

Primary aggregates average each prompt's metrics equally. Separate token-weighted aggregates are also saved, since configurations can request different position counts. The default has eight positions everywhere, so those aggregates coincide. Only repetition zero contributes to agreement counts. Later repetitions must reproduce the complete readout exactly, including residuals, tokens, top/tracked scores and ranks. They are timing samples, not independent evidence. The structural checker recomputes all observations and aggregates from readout artifacts and rejects missing/extra captures or changed order. Across fitted sources, actual-model predictions and ordinary-lens top lists must match.

Fitting/readout remain the existing all-real-parameters-promoted Float32, raw text with special tokens, nil-cache, true post-block implementation. The two calibration sizes differ in corpus composition as well as size. This is a descriptive comparison, not evidence that adding calibration prompts caused any measured difference, a corpus learning curve, or a confirmatory audit. The fixture is short narrative prose with eight near-end positions per paragraph; it does not cover broad domains, code, dialogue, long contexts or autoregressive generation. No fit is selected using these results. Reusing the fixture for future tuning makes it development data; a later audit needs fresh frozen cases. No confidence interval treats correlated token positions or repeated captures as independent trials.

## Runtime, memory and publication

One exclusive loaded model serves the complete comparison. Each selected lens receives one discarded warm-up on the first benchmark prompt. Capture order rotates the source order by prompt and repetition. Each capture's monotonic elapsed time includes three full-prefix parity/restoration forwards, lens decoder work, GPU synchronization/host transfer, full-vocabulary sorting and labels. It excludes JSON writes, model loading, parameter promotion, agreement reduction and final artifact validation. The report retains per-capture durations, per-source repetition totals; the CLI computes their median. These are complete checked-readout timings, **not** bare lens overhead, incremental tracing cost, or generation tokens/second. There is no tracing-off throughput comparison in this first benchmark.

`modelLoadSeconds` covers container loading only. Total elapsed time also includes source validation and publication preparation; it is sampled before the final report write/revalidation. `peakMLXBytes` and macOS `peakProcessResidentBytes` are process-lifetime allocation/RSS watermarks sampled after captures. They include loading and host work, cannot assign cost to an individual fit, and do not establish a system-wide memory guarantee.

The directory contains frozen `configuration.json`, original `lens-N.json`, every `readout-source-prompt-repetition.json`, and `report.json` with exact file census/hashes, source provenance, per-position evidence, aggregates and resources. Publication is leased, atomic and no-overwrite. SIGINT/SIGTERM request cooperative cancellation, restore scoped wrappers and remove unfinished stages; completed publication is not undone.

`check-jspace-benchmark` verifies artifact structure and consistency without inference. It cannot authenticate self-consistent forged measurements or the producer. `verify-jspace-benchmark` then loads the exact model afresh, checks token separation/positions, replays every source/prompt from repetition zero and requires exact readout equality. Other repetitions were already required to equal those readouts. Fresh verification does not reproduce wall-clock timing, peak memory, all original derivative probes or fitting; use `verify-jspace` separately for a source fit's derivative checks.

The core `KodaJSpace` configuration, paired evidence and metric reducer remain independent of MLX, SwiftUI and Apple Evaluations. Native execution remains optional. Up to four supplied fits, four shared layers, 64 prompts, five repetitions and 256 total captures are admitted, within existing per-readout bounds. This is a bounded research fixture, not a general streaming evaluation service.
