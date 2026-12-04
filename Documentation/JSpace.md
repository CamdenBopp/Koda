# Read-only J-space and Jacobian lenses

Koda fits real corpus-averaged residual Jacobians on cached SmolLM2 and decodes their readouts in the native explorer. The Qwen2.5 backend also passes derivative/decoder probes; a full Qwen fit has not been run. This is an independently authored Swift implementation of the reviewed mathematical method, backed by MLX differentiation. It is distinct from the ordinary logit lens, a residual-channel heatmap and an SAE. There is no Python runtime, downloaded lens tensor, pickle import or live J-space steering in this workflow.

The official implementation was reviewed by a fresh isolated analyst at `anthropics/jacobian-lens` revision `581d398613e5602a5af361e1c34d3a92ea82ba8e`; see [the mathematical specification](../Research/Specs/jacobian-lens.md) and [provenance](../Research/Artifacts/jacobian-lens-repository.json). Separate fresh analysts reviewed the pinned public [MLX differentiation API](../Research/Specs/mlx-jacobian-api.md) and [model integration contract](../Research/Specs/mlx-jacobian-model-api.md). The coordinator received the official repository's public README while resolving the link and read the public research paper, but did not open implementation files. No upstream code, fixtures, prompt datasets, assets or additional dependencies were adopted. This is information separation, not a legal clean-room guarantee or a claim that the coordinator saw no public repository documentation.

## Fit and inspect

Use a new output directory:

```sh
./Scripts/run-jspace.sh Runs/my-jspace
Integrations/MLX/.build/debug/koda-mlx check-jspace-artifacts --run Runs/my-jspace
Integrations/MLX/.build/debug/koda-mlx verify-jspace \
  --model Models/smollm2-135m-instruct --run Runs/my-jspace \
  --output Runs/my-jspace-verification.json
swift run koda-explorer --catalog Runs/my-jspace/readout-0.json
```

The helper defaults to cached SmolLM2-135M, [the two-prompt example](../Examples/jspace-small.json) and layers 0 and 14. Arguments are output directory, local model directory, configuration JSON and descriptive model ID, in that order. It builds the pinned optional MLX integration and performs local inference; it does not download a model. The [six-prompt example](../Examples/jspace-six-prompt.json) fits layer 14 with a broader first-party fixture and separate inspection prompts. Both are exploratory calibration cohorts, far smaller than a semantic validation corpus.

Direct fit and additional readout commands:

```sh
Integrations/MLX/.build/debug/koda-mlx fit-jspace \
  --model Models/smollm2-135m-instruct \
  --model-id HuggingFaceTB/SmolLM2-135M-Instruct \
  --config Examples/jspace-six-prompt.json --output Runs/my-six-prompt-fit

Integrations/MLX/.build/debug/koda-mlx read-jspace \
  --model Models/smollm2-135m-instruct --lens Runs/my-jspace/lens.json \
  --prompt 'The country shaped like a boot has a capital named' \
  --positions '-6,-5,-4,-3,-2,-1' --top-k 8 --output Runs/my-inspection.json
```

Native CLI options use separate key/value arguments; `--positions=-6,...` is not supported. A negative position counts back from the actual prefix length. Positions retain request order, must resolve to unique in-range indices and are never silently clamped. Omitted inspection positions select the last token. Prompts are explicit raw text encoded with special tokens; no chat template is injected. Fitting and its configured inspections reject prefixes exceeding the frozen maximum. A separate `read-jspace` call permits up to 64 tokens, independently of the calibration length.

The explorer opens a `readout-N.json` file, or a fit directory to select its first inspection. It displays a layer × token table, selectable cells with top vocabulary scores, pinned-token ranks, an ordinary-lens control mode and an actual-model-output final row. When a neighboring `lens.json` matches the readout's exact fingerprint and binding, the UI shows its calibration count and leading-position exclusion; an exported standalone copy without that context explicitly has unavailable calibration metadata. Importing a file validates its data, not fresh model inference or all neighboring run files. The CLI checks below provide those separate guarantees.

## What is fitted

The reviewed mathematical method transports a post-block residual into the final pre-normalization residual basis, then applies the model's own final decoder. It averages local derivatives across contexts; it is not a Jacobian of vocabulary logits. [Primary research](https://transformer-circuits.pub/2026/workspace/index.html).

For prompt x with T tokens and configured leading exclusion s:

```text
V = {s, …, T−2}
B(q,p)[a,b] = ∂ finalResidual[q,a] / ∂ sourceResidual[p,b]
J_prompt[a,b] = (1/|V|) Σ_p∈V Σ_q∈V B(q,p)[a,b]
J = equal-prompt mean(J_prompt)
```

The same V applies to both axes. Causality removes q<p; self q=p is included. Valid target derivatives are **summed**, valid source positions are averaged, and prompt matrices receive equal weight even when token counts differ. There is no pair-count normalization, target averaging, activation centering, intercept regression, identity subtraction or low-rank approximation. Default s is 16. The last token and first s tokens are excluded during fitting only. Empty/too-short calibration inputs are rejected rather than silently skipped in this native version.

For each target coordinate a, the native fitter seeds a Float32 cotangent of 1 at that coordinate in every valid target position. One VJP yields gradients with respect to all selected source perturbations; their valid source rows are averaged. It repeats over every target coordinate, producing a dense `[targetCoordinate, sourceCoordinate]` matrix. Several source sites share the same reverse graph. Accumulation of prompt matrices and their final mean uses Float32 in declaration order. Finite differences are used only as an independent validation probe, not to fit J.

For a column residual h, Jacobian-lens readout is `U(Jh)`; ordinary logit lens is `U(h)`. A row tensor uses `h Jᵀ`. U calls the **loaded final RMSNorm and loaded output head/tied embedding**, once, with the actual epsilon, gains and weights. Actual model output is `U(finalResidual)`, shown separately. The operator is not an orthogonal projector, an SAE dictionary or a guarantee that transporting h reconstructs the actual final residual.

## Native differentiable bridge

The pinned Llama/Qwen2 packages have no public residual-input tail. Koda uses the reviewed true block relation:

```text
postBlock = postAttentionResidual + MLPDownProjectionOutput
```

During a probe/VJP, a private temporary wrapper adds the differentiable perturbation to the actual MLP branch output consumed by the model. The true post-block sum therefore changes by that perturbation, and subsequent computation remains owned by the original model. Connected norm **inputs** and branch **outputs** reconstruct selected post-block states and the final pre-norm target. No intermediate is converted to host values and rebuilt during differentiation. Only the perturbation arrays are differentiation primals; weights remain fixed.

Each forward resets connected capture slots and guards owner thread, shape, Float32 dtype and one call per site. Full-prefix execution is unpadded, evaluation mode and `cache: nil`; no detached historical KV state changes the derivative. Scoped alias-wide module replacement preserves original mode/frozen state and restores original objects on normal completion, failure or cancellation. The final target is always the last block. Generic semantic snapshots remain observation-only, including their existing final-layer limitation; this dedicated reconstructed-sum bridge does not make them writable.

Supported source parameters are Float16, BF16 or Float32; all are promoted to Float32 in a newly loaded private model before fitting/readout. This is an explicit numerical variant of the hashed source checkpoint, **not** the original BF16 execution path. Source files never change. The binding records source hashes, architecture, dimensions, decoder, parameter-cast policy and pinned numerical producer. Original named parameter dtypes are retained in the native report. It does not claim that an in-memory promotion recovers precision absent from the original weights.

Initial admission is limited to ordinary unquantized dense Llama/Qwen2, width up to 1,024, at most 128 layers, normal RoPE without scaling, ordinary RMSNorm and tied Embedding/dense Linear output heads. Quantization, softcaps, unsupported modifiers, custom specialized layers and other families are rejected. The ordinary head-decoder parity probe is mandatory. Shape/name similarity alone is not compatibility evidence.

## Gates and artifacts

`probe-jspace` provides a fast diagnostic before full fitting:

```sh
Integrations/MLX/.build/debug/koda-mlx probe-jspace \
  --model Models/smollm2-135m-instruct \
  --model-id HuggingFaceTB/SmolLM2-135M-Instruct --layers 0,14 --skip-first 2 \
  --prompt 'A copper kettle stood beside a blue cup while the quiet room filled with morning light.' \
  --output Runs/my-jspace-probe.json
```

Fit requires a passing probe on its first calibration prompt. Gates are maximum absolute wrapper/decoder/restoration logit error ≤1e−5; future-source/earlier-target gradient magnitude ≤1e−7; and directional central differences at steps 0.02 and 0.01 within `0.005 + 0.03 × abs(analyticDerivative)`. Source/target random probe directions are versioned by seed. Probe exit 2 means a completed failed numerical gate; diagnostic evidence is saved by the standalone command. Thresholds were frozen before the reported runs and were not loosened to admit them.

A fit directory contains:

- `configuration.json`: frozen prompts, source layers, token bounds, fit exclusions and inspection/ranking settings.
- `lens.json`: schema-1 native data-only artifact, exact binding, estimator, target, prompt count and dense Float32 operator values.
- `fit.json`: complete per-prompt token IDs, masks and operators, plus the lens/configuration; its equal-prompt mean must reproduce the saved lens exactly.
- `readout-N.json`: source/final residual rows, token IDs/display annotations, explicit positions, all Jacobian/ordinary/actual cells and full-vocabulary top/tracked scores/ranks.
- `report.json`: source/producer binding, original parameter dtypes, derivative probe evidence, file hashes, elapsed time and peak MLX allocation.
- `progress.json`: advisory completed-row diagnostics, explicitly **not** resumable state.

`check-jspace-artifacts` verifies known file census/hashes, schemas, binding, prompt/mask census, exact Float32 equal-prompt mean, inspection positions, score/rank consistency and readout provenance. It does not run inference or prove that arbitrary self-consistent supplied values were honestly measured.

`verify-jspace` loads the exact source model afresh, promotes it to the same precision, repeats derivative/finite-difference/causality/decoder checks, compares a fresh directional projection with each saved first-prompt matrix, and replays every inspection. Stored residual values, token labels, top/tracked logits, ranks and cell census must match exactly. Directional matrix tolerance is `0.0001 + 0.0001 × abs(freshAnalytic)`. This checks sampled projections; it does not refit or independently verify every Jacobian entry. It does not authenticate the producer or establish semantic validity. Corrupted displayed residuals with updated file hashes can pass structural checks but fail this fresh replay, as validated locally.

## Ranking, resource and lifecycle contracts

Ranks are **one-based over the entire vocabulary**, sorted by descending Float32 logit with the lower token ID winning exact ties. No word-like display filtering changes those ranks. Saved tracked IDs include configured IDs and every cell's top-1 ID across Jacobian, ordinary and actual-output controls, so a top-1 token can be pinned across the full table. Up to 128 tracked IDs are retained. Scores are logits, not calibrated confidence or truth probabilities. Individual token decoding can differ from original byte spans; raw prompts and exact token IDs remain separate.

`KodaJSpace` is an independent Swift data/math product depending only on KodaCore and KodaNumerics. It has no MLX, SwiftUI, network or Apple Evaluations dependency. Native fitting belongs to the optional MLX package; the browser links only the core products. Public types include `JSpaceConfiguration`, `JSpaceBinding`, `JSpaceOperator`, `JSpaceLens`, `JSpaceFitArchive` and `JSpaceReadout`.

Configurations permit 1–4 source layers, 1–8 calibration prompts, 1–4 inspections, up to 64 tokens and 16 selected inspection positions. Native admission conservatively estimates at most 600 million parameters (2.4 GB in Float32), with a checked intermediate-width bound and a second loaded-parameter check. Operators and the complete calibration matrix cohort are each limited to 2,097,152 coefficients. Lens JSON is capped at 64 MiB, fit archive at 80 MiB, readouts at 16 MiB and retained readout-score workspace at 64 MiB. Key nested arrays are bounded during decoding. These are component limits, not total RSS guarantees; per-prompt retention makes this a bounded research fitter rather than a large-corpus training service.

Publication uses leased staging and fresh output paths. Cancellation is checked between derivative rows and after synchronous evaluation; an already submitted kernel may finish before cancellation is observed. Scoped modules restore and an interrupted fit publishes no final directory. There is no automatic resume or promotion of unfinished stages. Native report checks, source hashes and readout replay preserve the distinction between numerical artifacts and accepted behavioral edits.

## What remains unproven

The separate [held-out agreement benchmark](JSpaceBenchmark.md) compares frozen fitted sources against ordinary-lens controls, retains paired full-vocabulary rank evidence and measures checked-readout cost. It does not refit or select a lens, and its agreement target is the final model's prediction rather than the corpus next token.

The two- and six-prompt SmolLM2 fits are genuine derivatives with validated numerics, but their readouts are mixed/noisy and often word fragments. They do not demonstrate recovery of a useful global workspace, hidden thoughts, causal concepts, reasoning efficiency or consciousness. A broader frozen corpus, calibration stability and independent behavioral/causal studies remain necessary. The six-prompt run was a descriptive follow-up to the initial exploratory result, with separately frozen inspection prompts; neither cohort is a confirmatory audit.

A separate [data-asset review](../Research/Specs/jacobian-lens-assets.md) pinned `neuronpedia/jacobian-lens` at `d2527c3cdbaa60dd4b65cbca1604921f044e989a`. It found no prefit asset for cached SmolLM2-135M, Qwen2.5-0.5B or proposed Qwen3-0.6B. Other small-model `.pt` files have separate artifact licenses and incomplete exact checkpoint/tokenizer binding. No tensor was downloaded or deserialized. Koda does not infer compatibility from a model name, width or code license.

Live J-space coordinate swaps, ablation/steering and counterfactual generation remain a separate intervention contract. No UI control pretends those operations exist. The present native perturbations are local derivative/finite-difference probes that are restored, not published model edits. Large-corpus streaming/sharded fitting, resume, supplied-lens conversion, other model families and multi-token concept readouts also remain future work. See [local validation](Validation-JSpace-2026-11-09.md).
