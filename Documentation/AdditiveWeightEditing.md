# Calibrated additive weight editing

Koda implements an independently authored, dense rank-one editing experiment inspired by the mathematical description in [the paper assessment](../Research/WeightSpaceProgrammingAssessment.md). The coordinator did not inspect its implementation repository. This is an experimental operator and measurement harness; it is not a reproduction of the paper's 27B reasoning results.

```sh
./Scripts/run-additive.sh Runs/my-additive
# Exit 2 preserves a completed run that failed the runtime/baked precision gate.
Integrations/MLX/.build/debug/koda-mlx check-additive-artifacts --run Runs/my-additive
```

The script defaults to the cached SmolLM2 model and [two-writer example](../Examples/additive-small.json). Optional arguments are output directory, local model directory and configuration JSON, in that order. Outputs must be new paths. No network model fetch is part of inference. The direct command is `koda-mlx additive-experiment --model DIRECTORY --config FILE --output DIRECTORY`.

## Operator and calibration

For a linear writer `y = W x + b`, with `W[out,in]`, calibration records the pooled mean selected input `u`, mean selected output L2 norm `n`, and a unit output direction `d`. The update is:

```text
ΔW = α n d uᵀ / (uᵀu)
Δy(x) = α n d (uᵀx) / (uᵀu)
||ΔW||F = |α| n / ||u||2
```

Bias stays unchanged. At `x = u`, the output change is `α n d`; other inputs have different changes. The runtime implementation computes this input-dependent addition in Float32 and casts to the original output dtype. Baking applies independent Double reference algebra to original dense weights, converts through Float32 and casts to their original storage dtype. These have different rounding paths. They are measured separately, including every validation logit position.

Each declared writer is `model.layers.L.mlp.down_proj`. Its direction is the normalized difference between positive and negative means of a declared **true residual** boundary at layer L. Pre-attention and post-attention use the inputs to the corresponding norms; post-MLP uses the next layer's input norm. Final-layer post-MLP is unsupported. A writer output is never substituted for the complete residual stream. Zero/degenerate means and contrast directions are rejected.

Calibration positions are explicit, sorted, unique prefix indices, or the last prefix token when omitted. Means weight every selected row equally; group residual means are computed separately. Writer output norms include its bias. The report retains sufficient statistics, group/total row counts, exact source token IDs/positions, declared prompts and boundaries, disabled-observer parity and restored-forward parity. Source values are streamed into means. Calibration, validation and generation prompts must be disjoint as raw strings and token sequences.

`AdditiveRankOne` in `KodaNumerics` implements the independently testable operator. `WriterCalibration`, `AdditiveExperimentConfiguration`, generation settings, ledgers and paired comparisons live in `KodaAnalysis` without MLX or Apple Evaluations dependencies. Swift constructors support programmatic use; JSON loading rejects unknown configuration fields, including nested fields.

## Controls and stored weights

A run contains base, fitted and 2–4 seeded orthogonal random arms. Random output vectors are projected twice into the fitted direction's orthogonal complement and normalized using Koda's versioned seeded generator. The input vector and normalization statistics remain fixed. For site index `i` (declaration order), the generator seed is `armSeed &+ UInt64(i) * 0x9e3779b9`. The report stores each actual vector, arm seed, effective strength, dot product and analytical norm.

Equal analytical norms can become unequal after storage rounding. A control's strength is therefore adjusted using **only** its measured post-cast matrix norm, before any behavioral evaluation. The bounded search uses at most 24 candidates and a positive scale factor no greater than 8 relative to the configured strength. The effective control strength can exceed the configuration's absolute strength bound; the factor bound is enforced and recorded. A control is rejected if it cannot match the fitted arm's realized norm within the declared relative tolerance. The example uses 2%. Post-cast matrix deltas need not remain perfectly orthogonal; the recorded orthogonality concerns the generating direction vectors.

Every candidate starts from the original matrices. Scoped replacements cover registered aliases, preserve training/frozen state, and restore original objects on normal completion, failure or cancellation. Each experimental Safetensors patch contains only the selected weight tensors. It requires the exact hashed base checkpoint and its unchanged biases; it is not a complete model. Baked weights are reopened, tensor names/shapes/dtypes/Float32 bit patterns are checked, and reopened forwards and generated samples must match the baked arm exactly. Base logits are checked after every arm and base generation after all arms. Source artifacts are rehashed before publication.

`verified-experimental-patches` means the structural, reopened and configured runtime precision checks passed. It does not mean a quality or preservation policy accepted the edit. `runtime-baked-tolerance-failed` retains the same complete diagnostic artifacts with CLI exit 2. Existing accepted-model materialization is separate and does not accept these patches.

## Generation census and comparisons

Generation uses explicit **raw prompt strings**; there is no implicit chat template. EOS identities are recorded from the local tokenizer/model/generation configuration. Each problem and declared seed gets a fresh append-only, full-precision KV cache in every arm. Decoding is either lowest-index greedy (`temperature: 0`) or Koda's SplitMix64 host-Double categorical sampler with temperature. No top-k/top-p, repetition penalty or paper-decoder compatibility is implied.

The first forward consumes the prefix. Subsequent forwards consume the previous selected token and preserve the model's output state. Selecting K candidates requires exactly K forwards and cache offset `prefixCount + K - 1`. The terminal stop candidate is counted and saved, excluded from response text, and never fed back. A stop on the last allowed candidate is still a stop. There is no lookahead/terminal extra forward. A non-stop termination must exactly hit the configured token cap.

Each immutable `ARM-generation.json` records the complete ordered problem × seed census, prompt/generated token IDs, response and graded text, exact configured grading rule, correctness, stop/cap reason, token phase counts, forward/cache census, base artifact hashes and sampler producer. Repeated samples of one problem must have identical prompt tokens. Missing, duplicated, foreign or misordered samples are rejected.

Optional thinking boundaries must each resolve to one exact known token, distinct from EOS and each other. An initially open thinking state must be evidenced by the prompt. Thinking, answer, boundary-marker, stop and unclassified counts form a partition. Without declared boundaries, thinking/answer counts are absent and visible candidates remain unclassified. There is no heuristic detection of reasoning. Answer extraction after declared thinking uses tokens after its closing marker. The built-in graders are literal whitespace-trimmed exact or prefix matching, not semantic judges; prefix matching can count a longer numeral beginning with the expected numeral. Callers should choose fixtures accordingly.

Comparisons require matching run/specification, model/tokenizer artifacts, producer, problems, prompts, decoding settings, stops and boundary identities. They average paired samples **within each problem**, then compute equal-problem mean deltas and exploratory problem-level bootstrap intervals for correctness and candidate-token length; optional thinking deltas and cap-hit counts are separate. Repeated completions do not become independent problems. Stops count toward candidate-token length. A capped trace is censored; shorter output alone does not demonstrate more efficient successful reasoning.

`check-additive-artifacts` verifies schema/contracts, source census, calibration reconstruction, seeded control identity/norm evidence, patch hashes/headers, ledger hashes/provenance and recomputed paired aggregates. It performs no inference, source recapture or independent parameter-delta remeasurement. Hash consistency is integrity evidence, not a signature or proof of honest measurements. The initial experiment performs the numerical replay before publication.

## Supported scope and bounds

The reviewed adapter is limited to pinned Llama/Qwen2 ordinary dense Linear writers with Float32, Float16 or BF16 weights. Packed quantized weights, custom specialized linears, MoE/hybrid architectures, arbitrary-rank edits, compressed/shared caches and automatic model conversion are unsupported.

Configurations allow 1–4 writers, 2–32 calibration prompts with both groups, 1–16 validation cases, 1–16 generation problems and 1–4 unique sample seeds. Generation has at most 256 prefix and 256 new tokens; the whole run is capped at 8,192 candidate tokens. Selected capture values are bounded to 8 MiB in Float32, each prepared matrix to 16,777,216 elements, aggregate Double matrices to 256 MiB, baseline logits to a conservative 128 MiB, each logits tensor to 256 MiB and generation KV cache to 128 MiB. These component limits are not a total host/GPU memory guarantee. Cancellation follows the existing [staging lifecycle](Lifecycle.md).

The cached small non-thinking models are numerical and serialization fixtures. No ARC test data participates in calibration, and no dose/threshold is selected from these outcomes. A genuine reasoning study still needs a compatible thinking model within memory, frozen calibration/discovery and confirmation data, declared thinking markers, a suitable grader, adequate uncapped completion lengths and a preservation policy. There is no energy measurement or empirical paper-reproduction claim. See [local validation](Validation-Additive-2026-11-09.md).
