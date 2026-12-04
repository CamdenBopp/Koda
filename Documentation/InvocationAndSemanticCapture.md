# Invocation values and semantic observation

These are separate contracts layered on KodaTracing. Existing activation snapshot schema 1 keeps its single-call guard. New invocation snapshot schema 1 binds the exact call, registered aliases, input/output shapes and dtype, observed call count, source text/token IDs, model/tokenizer file hashes and producer. Metadata native report schema 2 measures every prompt-position vocabulary row; historical report schema 1 retains final-position semantics.

## Capture and replace one invocation

```sh
swift run --package-path Integrations/MLX koda-mlx capture-invocation \
  --model Models/smollm2-135m-instruct --site model.layers.0.self_attn.o_proj \
  --invocation 1 --prompt 'The capital of France is' --positions 3 \
  --output Runs/my-invocation
swift run --package-path Integrations/MLX koda-mlx patch-invocation \
  --model Models/smollm2-135m-instruct --snapshot Runs/my-invocation/snapshot.json \
  --site model.layers.0.self_attn.o_proj --invocation 1 \
  --prompt 'The capital of Germany is' --continuation ' Berlin is a major city in Europe.' \
  --alignment 3:3 --output Runs/my-invocation-effect.json
```

Invocation numbers start at **1**; token positions start at **0**. Capture writes snapshot.json, trace.json and manifest.json into one published directory. A snapshot holds at most 8 MiB Float32 values, with bounded decoding and at most 256 source tokens. It records one selected invocation even when the same object executes repeatedly. Alias-wide module replacement preserves one shared call counter. Cross-thread construction is rejected.

Patching recaptures the original prompt on the same artifact and checks source values and invocation profile. Explicit source-to-target mappings replace only selected target-prefix rows using conditional selection. Source rows may fan out; target positions must be unique. Teacher-forced continuation rows remain untouched. Kind, aliases, mode, feature widths and output dtype must match; mismatched identities and missing selected calls fail. One model container owns source recapture, unmodified scoring, patch scoring and restoration. Reports retain full-continuation token evidence, all-position wrapper/restoration/effect differences and the target metadata trace. This is a selected Linear-output intervention, not a complete residual-stream replacement.

Swift entry points are `NativeExperiment.captureInvocation` and `patchInvocation`. Core types are `InvocationSelection`, `InvocationSnapshot`, `InvocationTokenAlignment` and `InvocationPatchPlan`. Serialized reports establish consistency and provenance, not authenticated authorship.

## Observe real semantic quantities

```sh
swift run --package-path Integrations/MLX koda-mlx capture-semantic \
  --model Models/qwen2.5-0.5b-instruct --quantity attention.context --layer 1 \
  --prompt 'The capital of France is' --output Runs/my-attention.json
```

`captureSemantic` supports pinned native Llama and Qwen2 implementations, single unpadded prefill, layers indexed from zero, at most 256 tokens and 8 MiB captured Float32 values. Available quantities:

| Quantity | Observed value | Original axes |
| --- | --- | --- |
| `residual.pre-attention` | Input to this layer's attention RMSNorm | batch, position, feature |
| `residual.post-attention` | Residual sum before feed-forward RMSNorm | batch, position, feature |
| `residual.post-mlp` | Next layer's pre-attention residual | batch, position, feature |
| `attention.rotated-queries` | Actual queries after positional rotation | batch, query head, position, head feature |
| `attention.rotated-keys` | Actual keys after positional rotation | batch, KV head, position, head feature |
| `attention.values` | Actual value vectors | batch, KV head, position, head feature |
| `attention.context` | Attention result before head concatenation/output projection | batch, query head, position, head feature |

Norm wrappers observe their **input**, preserving gain, epsilon, training/frozen settings. The next layer's norm supplies the previous layer's post-MLP value. The last layer's post-MLP capture is explicitly unsupported because the final norm is not replaceable through the reviewed public API. A norm observer does not support full residual replacement: the bypass operand must also change for that operation.

Attention observation forwards the complete public cache contract and delegates once to the original cache. It retains causal masks, positional handling and grouped heads, verifies fresh append-only cache offsets, and checks full logits against nil-cache inference and restored inference. It neither reconstructs attention probabilities nor replaces model attention math. Padded batches, incremental decoding, sliding/quantized caches, hybrid/MoE/multimodal models, backward tracing and arbitrary graph replay are outside this adapter's validation. Snapshots are explicitly marked **observation-only**.

Payloads preserve original shape/dtype plus selected positions; stored values are Float32. Residual values flatten selected-position × feature; attention values flatten head × selected-position × feature. Semantic decoding checks dimensions and arithmetic before admitting values. Successful reports require all-position wrapper/restoration error at most 1e-4. See [validation](PlatformExpansion-2026-11-09.md).

A later, separate [attention-context intervention contract](CausalExperiments.md) now enables causal sweeps on real per-head context. It preserves generic semantic snapshot schema/capabilities and does not enable residual replacement.
