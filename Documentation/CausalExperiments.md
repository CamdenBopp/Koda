# Repeatable causal experiments

Run one complete experiment on the cached SmolLM2 model:

```sh
./Scripts/run-causal.sh
```

The command prints a new `Runs/causal-<timestamp>` directory containing `report.html`, `report.json` and hashed source snapshots. Open `report.html` for site summaries; follow its JSON link for token-level scores, mappings, source values, preservation and restoration evidence. No weights are changed. Models are downloaded separately; the script bootstraps external dependency storage and builds Swift.

Explicit CLI/API use:

```sh
swift run --package-path Integrations/MLX koda-mlx causal-sweep \
  --model Models/qwen2.5-0.5b-koda-4bit \
  --config Examples/causal-preservation.json --output Runs/my-causal-experiment
swift run --package-path Integrations/MLX koda-mlx check-causal-artifacts \
  --run Runs/my-causal-experiment
```

`check-causal-artifacts` checks report consistency, source-file hashes and source/model/token/site provenance. It does **not** replay inference or authenticate authorship. Runtime source recapture and numerical restoration happen during the original sweep. Directory publication is atomic, leased and never overwrites existing output. SIGINT/SIGTERM cancel cooperatively; a cancelled run publishes no completed directory.

`KodaAnalysis` is independently importable, with only core/tracing/evaluation dependencies and no optimizer or MLX. `CausalSweepConfiguration` declares sites, paired prompts, explicit source-to-target token mappings, preservation probes, scoring bounds and bootstrap seed. `NativeExperiment.causalSweep` owns one model container for the entire sweep. Each source is captured twice and checked for identical invocation profile/values; wrappers are tested without a patch; every patched target and preservation probe is followed by fresh restored inference. Metadata/source snapshots retain exact model/tokenizer hashes, source token IDs and captured values. No corpus-sized probability cache or model reload per candidate is used.

## Discovery, audit and preservation

`Examples/causal-preservation.json` has four independently invented discovery pairs, four separate audit pairs and two unrelated preservation probes. Each pair declares a clean prompt, corrupted prompt, the **same expected clean continuation**, and explicit token alignment. Both prompts must preserve their continuation tokenization boundary and produce identical target IDs. Different tokenized prefixes across all pairs/probes are required before mutation. Token indices are zero-based; Linear invocation numbers start at one. The example maps source/target position 3 explicitly; inspect retained token IDs when designing other datasets rather than assuming words and tokens correspond.

The default wrapper now uses version 2: it evaluates every site on discovery, rejects candidates that fail declared recovery or preservation limits, then selects the greatest discovery NLL gain among feasible sites. Equal gains choose the first declared feasible site. The decision is frozen before audit inference. Only the selected site is audited; audit never ranks sites or changes thresholds. A selected site can still perform poorly on audit, so selection is not a production/quality acceptance decision.

The example declares the following additions to its full configuration:

```json
{
  "numerics": "batchedFloat32",
  "selectionPolicy": {
    "minimumDiscoveryMeanNLLGain": 0.01,
    "maximumPreservationNLLIncrease": 0.25,
    "maximumPreservationForwardKL": 0.1
  }
}
```

These are illustrative engineering limits, calibrated from discovery observations. Recovery uses an equal-case discovery mean. Each preservation limit uses the **worst individual donor/probe case** across discovery, not a mean that can hide damage to another probe. Bounds are inclusive. Reports retain the observed value, comparison, bound, pass/fail and each site's eligibility. Omitted bounds impose no constraint; an explicit policy must contain at least one finite bound, and preservation bounds must be nonnegative.

If no site is feasible, `selectionDecision.status` is `noFeasibleSite`, `selectedSiteID` and audit metrics are absent, `auditCaseCount` is zero, and no audit model calls occur. The complete discovery report and source payloads are still published; the CLI returns **2** for policy rejection. `Examples/causal-no-feasible.json` supplies a strict zero-change control. A selected-and-audited run returns 0, while invalid input/runtime verification failure returns 1. Recovery and preservation on audit remain visible and can contradict discovery results.

Historical `Examples/causal-geography.json` omits both new fields: it retains recovery-only selection, rowwise Float32 scoring, report schema 1 and its original fingerprints. The optional fields remain absent when re-encoded. New Swift configurations default to batched numerics; an omitted JSON `numerics` retains the historical rowwise interpretation, including when a policy alone is added. Version 2 reports use schema 2, independently reconstruct selection from discovery records, and validate record/forward counts. There is no weight export or model acceptance in either causal workflow.

For each pair/site:

- `nllGain = corruptedNLL - patchedNLL`; positive means better likelihood of the declared clean continuation.
- `cleanCorruptedGap = corruptedNLL - cleanNLL`.
- `recoveryFraction = nllGain / cleanCorruptedGap` only when the gap exceeds `1e-6`; otherwise it is unavailable. Values are not clipped to [0,1]. Raw gains are always reported and rank candidates that satisfy the declared policy.
- Preservation retains every target token's baseline/patched NLL, prediction and forward `KL(original || patched)`, along with separately checked restored logits.

NLL/KL are token means within a case; site aggregates weight cases equally. The 95% percentile bootstrap resamples complete paired cases with a fixed SplitMix64 seed and 2,000 repetitions. Discovery intervals are exploratory after selection, have no multiple-comparison correction, and do not prove population effects. Four audit examples provide engineering evidence, not a broad capability-preservation claim.

Bounds: at most 32 sites, 32 pairs, 256 declared site/pair combinations and eight preservation probes; at most 256 prefix/128 continuation tokens through shared scoring settings. A captured source is limited to 8 MiB Float32 values, a replacement to 32 MiB, a single logits tensor to 256 MiB, retained preservation logits to 128 MiB, total serialized sources to 256 MiB and the report to 80 MiB. Oversized inputs fail; there is no target truncation. Bounds do not imply a process-RSS ceiling.

## Attention-context intervention

A separate `AttentionContextSnapshot` / `AttentionContextPatchPlan` contract enables replacement of actual per-head attention context before head concatenation/output projection. It is implemented through the reviewed cache-attention API on exact native Llama/Qwen2 configurations, including the tested dense and locally quantized checkpoints. It delegates original attention once, preserving causal masking, Q/K rotation, grouped heads and cache offsets. The resulting context continues through the real output projection and residual addition.

Only explicitly mapped prefix positions are replaced, across all query heads. Future teacher-forced rows are unchanged through conditional selection, preserving unselected bits. Source head count, feature width, dtype, layer, checkpoint/tokenizer identity and producer must match. Each invocation uses fresh unpadded append-only caches; scopes reject missing/repeated observations and cross-thread callbacks. Tests verify grouped-head math, one cache append and untouched future NaNs/signed zero.

Generic semantic observations retain their original read-only schema. The new attention envelope is a distinct opt-in contract and producer; it does not upgrade arbitrary semantic snapshots into editable sites. Full residual replacement remains unsupported: it must change the branch input **and** corresponding residual bypass. A norm-input change or a projection-output patch is not that operation. Incremental/padded generation, arbitrary architectures, backward tracing and graph replay remain outside the adapter.

## Faster likelihood reductions and reference checks

Read-only suite evaluation now defaults to versioned `mlxBatchedFloat32` reductions: cast selected vocabulary rows to Float32, center by its maximum, compute stable log-normalization/NLL on MLX, and choose the lowest-index equal maximum explicitly. It checks all entries of selected rows for nonfinite values and transfers only compact scores/predictions. Batched execution processes at most 16 rows and 2,097,152 work elements per chunk (8 MiB per Float32 vocabulary-shaped work tensor), with row-specific target gathers and one completion barrier per chunk. This is a per-tensor bound, not a process-memory ceiling. Paired causal scores also reduce forward KL on MLX, with the historical nonnegative reporting clamp and a negative-roundoff admission limit. Ordered host aggregation remains Double. The ordinary experiment/search/export scorer retains its historical Double semantics.

Suite adapters 1 (host Double), 2 (`mlxFloat32`, rowwise) and 3 (`mlxBatchedFloat32`) remain readable. Each has a distinct numeric identity/fingerprint; historical results are not rewritten. Causal version 1 keeps adapter-2 math; version 2 records its explicitly resolved numerics. Multiple-choice results likewise distinguish the original and batched producers while retaining the same frozen prompt and data.

```sh
swift run --package-path Integrations/MLX koda-mlx evaluate-suite \
  --model Models/qwen2.5-0.5b-koda-4bit --suite Examples/heldout-64.json \
  --scorer referenceDouble --output Runs/my-reference.json
swift run --package-path Integrations/MLX koda-mlx evaluate-suite \
  --model Models/qwen2.5-0.5b-koda-4bit --suite Examples/heldout-64.json \
  --scorer mlxBatchedFloat32 --output Runs/my-reduced.json
swift run --package-path Integrations/MLX koda-mlx compare-reductions \
  --actual Runs/my-reduced.json --reference Runs/my-reference.json \
  --output Runs/my-reduction-check.json
```

The comparison requires identical models/configurations, exact token IDs/predictions, and every NLL difference within `5e-5 + 5e-6*abs(reference)`. Independent numerical tests cover large common offsets, ties, 151,936-entry vocabularies, Float32/FP16/BF16 inputs, nonfinite rejection and KL. The benchmark command accepts the same `--scorer` option so both paths can be measured with an excluded warmup. These remain teacher-forced evaluation timings, not autoregressive generation throughput.

## Frozen public multiple-choice benchmark

```sh
swift run --package-path Integrations/MLX koda-mlx evaluate-multiple-choice \
  --model Models/qwen2.5-0.5b-koda-4bit \
  --benchmark Examples/Data/ARCChallenge/benchmark.json --output Runs/my-arc-subset.json
```

The source is pinned ARC-Challenge through `allenai/ai2_arc`. An isolated analyst inspected only dataset data/metadata; no upstream executable code was used. The checked-in derived subset freezes the first 16 validation and 64 test records, excluding only exact question strings already selected (validation first). Original question/choice text, order, letter **or numeric** labels, answer key, split and zero-based source index are retained. The card declares CC BY-SA 4.0 with incomplete detailed licensing prose; data have their own [notice/license/provenance](../Examples/Data/ARCChallenge/NOTICE.md), separate from Koda's MIT code. Underlying question ownership and training contamination were not independently verified.

Prompt version `koda-arc-label-completion-1` renders raw Question/Options/Answer text, completes each supplied label with a leading space, and chooses the lowest **total** continuation NLL. Ties choose declared choice order. Multi-token labels are scored fully; one-token alternatives share prompt logits. There is no answer-text normalization, length normalization, few-shot prompting or calibration. Maximum prefix is 512 tokens, label continuation eight tokens, logits 256 MiB; any violation fails the run without truncation or silent exclusions.

Validation and test have separate accuracy/counts and 95% Wilson intervals over questions, under the interval's case-independence assumption. This fixed 80-question prompt variant is not the full ARC benchmark or a leaderboard-compatible score. Prompt/subset choices were frozen before reporting test results; results were not used to tune the prompt. A known-answer test set still cannot establish that model training excluded these questions.

[Validation results](Validation-Causal-2026-11-09.md) record real runs, uncertainty, speed and preservation costs. The native CI script includes the full causal command, artifact check and public subset scoring; remote execution still requires a provisioned runner and explicit dispatch.

[Batching and preservation-policy validation](Validation-BatchingAndPolicy-2026-11-09.md) records current timing, selection changes, rejected runs and compatibility evidence.
