# Activation snapshots and aligned patching

Koda can save selected rows from a named ordinary or quantized `Linear` output and replay them into explicitly aligned positions of another prompt. This is a runtime intervention: it writes no model weights. The current adapter supports the public vocabulary contracts of Llama, Qwen2 and Qwen3. Only SmolLM2's Llama implementation has been exercised end to end; the other two are integration contracts, not tested architecture coverage.

## Capture

From the project root, after the [normal setup](../README.md):

```sh
swift run --package-path Integrations/MLX koda-mlx capture \
  --model Models/smollm2-135m-instruct \
  --site model.layers.0.mlp.down_proj \
  --prompt 'The capital of France is' \
  --output Runs/my-france-capture
```

The new directory contains `snapshot.json` and `report.json`. Capture defaults to all prompt positions; `--positions 0,3` saves only those rows. Positions must be unique and within the actual tokenized prompt. They are saved in ascending order. Text is tokenized with `addSpecialTokens=true`; there is no chat-template insertion or truncation. Use `inspect --model DIRECTORY` to discover supported projection paths.

Snapshot schema 1 records checkpoint/config/tokenizer artifact hashes, pinned producer identity, site path, role `linear-output`, axes `[batch,position,feature]`, feature width, observed output dtype, singleton batch, complete input token IDs, source text, selected absolute positions and flattened CPU Float32 values in `[selectedPosition,feature]` order. Conversion of FP16/BF16 values to Float32 is lossless. The report names the canonical snapshot SHA-256 and records wrapper parity, restoration, memory and environment.

The observed output of a projection is not necessarily a complete residual stream. In this example, it is the first layer's MLP output contribution. Q/K/V projection outputs have different meanings; the exact path and axes are the contract. Capture/patch rejects a site invoked multiple times in one forward rather than choosing an ambiguous call.

## Apply an explicit alignment

```sh
swift run --package-path Integrations/MLX koda-mlx patch-activation \
  --model Models/smollm2-135m-instruct \
  --snapshot Runs/my-france-capture/snapshot.json \
  --prompt 'The capital of Germany is' \
  --continuation ' Berlin, the largest city in Germany.' \
  --alignment 3:3 \
  --output Runs/my-france-to-germany.json
```

`--alignment` lists `sourcePosition:targetPosition` pairs. Here index 3 is the country token in each saved/tokenized prompt. Inspect the saved token IDs; positions are token indices, not word indices. Source and target tokens may differ because that is the purpose of a cross-prompt intervention. There is no implicit positional matching. Each source must have been captured, every target must be inside the target prompt, and target positions must be unique. A source may feed multiple targets. Future gold continuation positions cannot be targets.

Before patching, the adapter checks exact checkpoint/tokenizer/producer identity, validates token IDs against the model vocabulary before inference, verifies source text/token identity when text is present, and recaptures the saved rows. Edited or stale values are rejected when the maximum absolute recapture error exceeds the reported tolerance, currently `1e-4`. Feature width and actual output dtype must match. Cross-model and cross-backend transfers are not supported.

The adapter casts saved rows back to the observed output dtype and selects them with MLX `which`; all other rows select the original tensor. This avoids arithmetic masking and its NaN/zero behavior. Full-continuation teacher forcing measures paired NLL/KL and predictions at every target token. The report retains the target case, scoring settings, source/target IDs, alignment, snapshot fingerprint, source recapture error, disabled-wrapper error, maximum candidate logit change and restored baseline error. See [scoring semantics](ContinuationScoring.md). A changed score demonstrates an intervention effect at this site; it does not establish a complete causal explanation or general behavioral improvement.

## Swift API and limits

`NativeExperiment.capture(directory:sitePath:prompt:positions:maximumTokens:)` returns `ActivationCapture`, containing a backend-independent `ActivationSnapshot` and a small `ActivationCaptureReport`. `ActivationSnapshot.load(from:)` performs bounded reading and validation. `NativeExperiment.patchActivation(directory:snapshot:target:alignment:settings:)` returns `ActivationPatchReport`. The programmatic API accepts independent `EvaluationCase` and `ScoringSettings` values and needs no search configuration. Backend arrays never escape the model container's exclusive closure.

The core snapshot/alignment types are available through `import Koda` without MLX. They validate identities, site/axis contracts, captured positions, alignments and replacement dimensions. `ActivationPatchPlan` builds the mapped rows; it does not run inference by itself.

Bounds are 256 prompt tokens, 128 continuation tokens (up to 383 input positions during teacher forcing), 8 MiB of captured Float32 values, 64 MiB of snapshot JSON and 32 MiB of CPU replacement values. Decoding rejects oversized value arrays before accumulating them. The JSON input, decoder bookkeeping, temporary arrays and MLX tensors require additional memory; these bounds are not a process-RSS guarantee. Existing 256 MiB logit and probability-cache guards also apply. CLI patching uses 64 prefix tokens and 32 continuation tokens by default; the Swift scoring settings can raise these within their bounds. Every forward uses a fresh nil cache. Scoped module restoration runs after success or thrown failure/cancellation; process termination remains outside this guarantee.

Both commands refuse existing output destinations. Capture publishes its directory only after both JSON files are complete; patching atomically publishes one report. Invalid input exits 1 without publishing a result. Neither command is an acceptance-gated weight search.
