# Pinned MLX Swift LM model integration contract

Audited repository: `ml-explore/mlx-swift-lm`, commit `4ab267996c83a1ae60789850cddfe646043cc36d`, external checkout `/Users/camden/Library/Caches/KodaBuildSources/checkouts/mlx-swift-lm`.

Scope: dense, unquantized `LlamaModel` and `Qwen2Model`, ordinary RoPE with absent/null scaling, targeting a separately pinned SmolLM2-135M or Qwen2.5-0.5B checkpoint. This note contains mathematical observations and integration declarations, not model implementation or a source translation. No MLX Swift implementation or Koda source was inspected. Exact checkpoint/tokenizer files were outside this audit; model names alone do not certify those assets.

## Feasibility and access boundary

The LM package exposes no public method on these families that accepts a supplied post-block residual and executes only the remaining blocks. Their block types and block forward methods are inaccessible to an external consumer, even when a method inside an internal type is marked public. Public `loraLayers: [Module]` provides block objects, not a public block-call protocol.

`LanguageModel.callAsFunction(_:cache:)` accepts token IDs and returns vocabulary logits. `LMOutput` contains `logits` and optional state, not residual/hidden outputs. The `HiddenStateLanguageModel` capability is **package**, not public; it also specifies normalized hidden states, which are the wrong Jacobian target here.

`LlamaModel.model: LlamaModelInner` is public, but its forward is internal. `Qwen2Model.model: Qwen2ModelInner` and that inner model's token-input forward are public; its result is final **normalized** hidden states. Neither inner model is a residual-input tail API. The public config structs are Codable, but their stored fields are internal: validate a separately decoded raw `config.json`, rather than expecting getters on `model.configuration`.

A first-party forward can still supply the desired Jacobian if a separately audited MLX facility can both (a) replace the output of the selected dense `Linear` call with an expression containing a differentiable perturbation and (b) retain the required connected tensors from norm inputs/down-projection outputs. This is conditional on the observer/replacement and autodiff contracts in the MLX API audit; this LM audit does not claim such an observer exists.

## Mathematical sites

Use zero-based block indices `ell` in `0 ..< L`. Define `r_ell` as the residual immediately after block `ell`, before the next block or the final model norm. For either audited family, let `h_ell` be the tensor supplied to that block's post-attention RMS norm, and let `d_ell` be the output of its MLP down-projection. The exact boundary relation is

`r_ell = h_ell + d_ell`.

There is no model-level scaling, cast, normalization, or nonlinear operation between the down-projection output and that residual sum, or between the last residual sum and the final RMS norm. A down-projection bias, when configured in Llama, is already included in `d_ell`. The down-projection is the complete MLP branch output.

Replace only the chosen call's output with `d_ell + S(delta)`, where `S` injects a `[D]` perturbation into the selected `[batch, token, :]` site of a `[B,T,D]` tensor. Then the true post-block state changes by `S(delta)`. All subsequent computation remains owned by the original model. At `delta = 0`, the derivative of the selected final pre-norm state with respect to `delta` is exactly the corresponding post-block-to-final-pre-norm tail Jacobian, subject to MLX's differentiation/finite-precision behavior.

The output function for VJP must return connected final pre-norm residual, not detached host values and not model logits. If `y(delta) = select(r_(L-1)(delta))`, a VJP seeded by `v` returns `J^T v` for `J = d y / d delta`; the fitting artifact must state that orientation. Differentiating a logit or normalized-hidden objective instead includes the final norm/head Jacobian and describes a different fit.

If all sequence positions are perturbed, the independent variable is `[B,T,D]` and the derivative includes cross-token effects. A `[D,D]` per-token claim requires an explicit source/target token selector. At the last block with the same source/target token, the mathematical residual Jacobian is identity; this is a strong boundary check.

## Capturing residuals without a tail implementation

The preferred direct observation, if supported, is the **input** of final `model.norm`: this is exactly `r_(L-1)` and avoids reconstruction. An observer on the next block's `input_layernorm` input similarly observes the preceding post-block residual. Do not confuse a norm's output with its input.

The requested reconstruction is also mathematically valid: capture the input `h_(L-1)` of final block `post_attention_layernorm`, capture its effective down-projection output `d_(L-1)` (including any intentional replacement), and return their connected sum. The same construction records any source residual needed as fitting data. The two observations must belong to the same forward invocation, batch, sequence, and block. The replacement at the source must be used by the first-party forward itself, not only by a parallel recording expression.

This reconstruction does not invert RMSNorm. Inversion from normalized hidden states is unnecessary and, due to normalization, does not recover the desired residual boundary in general. A direct final norm-input observation is preferable when available because it also avoids re-performing a floating-point add. If reconstruction is used, establish numerical parity against direct observation or equivalent independent boundary evidence.

## Registered integration keys and expected public types

These are module/parameter names declared by the pinned LM families. The separate MLX API audit must establish public traversal/lookup access and actual runtime registration; do not bypass Swift access control or depend on reflection of private storage.

| Purpose | Root-relative key | Expected type/shape |
| --- | --- | --- |
| source intervention | `model.layers.<ell>.mlp.down_proj` | unquantized `MLXNN.Linear`; output `[B,T,D]` |
| post-attention residual observation | `model.layers.<ell>.post_attention_layernorm` | `MLXNN.RMSNorm`; observe input `[B,T,D]` |
| next-block direct residual observation | `model.layers.<ell+1>.input_layernorm` | `MLXNN.RMSNorm`; observe input |
| final pre-norm direct observation | `model.norm` | `MLXNN.RMSNorm`; observe input |
| final normalization | `model.norm` | call actual loaded norm on supplied residual |
| tied vocabulary projection | `model.embed_tokens` | `MLXNN.Embedding`; use its public `asLinear` if verified |
| untied vocabulary projection | `lm_head` | unquantized `MLXNN.Linear`, bias absent |

The typed properties `norm`, `embedTokens`, `lmHead`, and block fields are not public on these families. Their public enclosing `model` property does not make these properties accessible. Recover actual loaded norm/head/embedding through documented public Module APIs, contingent on the separate MLX audit, and validate exact dynamic types. Finding arrays with matching names/shapes alone does not prove executable module parity.

## Final norm and unembedding

For both families, the observable mathematical map from final pre-norm residual `r` to logits is `head(finalRMSNorm(r))`. If embeddings are tied, `head` is the model's embedding `asLinear` operation; otherwise it is the loaded `lm_head` Linear. Neither audited family applies a final logit softcap, logit scale, or other head transformation. Scope this assertion to these exact classes at this pin, not other registry families.

Call the loaded norm and head/embedding public operations when possible, preserving their epsilon, weights, dtypes, and backend semantics. A numerical reconstruction must bind `rms_norm_eps` from the exact config plus loaded norm weight. Do not assume weight-matrix orientation from filenames: verify Linear/Embedding public contracts in the separate MLX audit and record it in the artifact. The expected conceptual projection has one row per vocabulary item and `D` hidden coordinates; the expected dense checkpoint matrix shape is `[V,D]`. Calling `asLinear` or the loaded Linear avoids inventing transpose/bias conventions.

The native lens artifact's output decoder must use the **same loaded final norm and head** as the model whose residual/Jacobian data it fits. A fit to final pre-norm residual should apply final norm once during decoding. Applying the norm during fitting and again during decoding changes the meaning.

## Dtype, forward state, and cache contract

The LM-level residual equations introduce no explicit dtype conversion. This is not a guarantee of FP32 accumulation or promotion semantics inside imported MLX operators. Record observed dtypes at source branch, source residual, final residual, norm output, and logits; bind parameter dtype policy and device/backend. Match perturbation dtype to the branch being replaced. A Float32 perturbation added to a half-precision branch may promote the forward and no longer evaluate the original model's numerical contract. Any explicit cast policy belongs in the artifact and the numerical validation.

Use a full, unpadded token forward with `cache: nil` for the initial fit. Both families accept nil cache, and the public common attention helper has an explicit no-cache path. This removes mutable KV state from repeated primal/VJP evaluations and makes token-position semantics simplest. Record the full token prefix and selected position, and avoid generation prefill/chunking wrappers when collecting a single full-prefix graph. `LMInput.Text.mask` is not consumed by the simplified token-array forward; the model constructs its own causal mask. Padded/ragged batches need their own validated cache/masking policy.

With caches, model calls update them. `KVCache` publicly exposes `offset`, `ropeOffset`, `state`, `metaState`, and independent `copy()`. Repeated differentiation/primal calls must begin with identical immutable historical state or fresh independent copies, with the same token offsets; reusing a mutated cache changes the function. Historical cache tensors held fixed define a conditional tail Jacobian and may differ from a full-prefix derivative. Quantized/rotating/sliding caches and chunked prefill are outside the initial contract.

`ModelContext` exposes public `model`, `tokenizer`, `processor`, and configuration, and establishes evaluation mode. Keep observation setup, connected forward, VJP, and final materialization in one exclusive `ModelContainer.perform` closure or equivalent owned isolation domain. Its public contract requires evaluation before returning; return Sendable host/artifact data after differentiation. Do not take connected `MLXArray`s across concurrency boundaries for a later VJP.

## Strict model and artifact admission

1. Bind LM commit, separate MLX commit, build toolchain/backend, checkpoint repository plus immutable revision or local asset hashes, all selected safetensor shards/index, `config.json`, tokenizer files and tokenizer implementation/version. Bind any explicit tokenizer override separately.
2. Require runtime concrete `LlamaModel` for a checkpoint whose raw `model_type` is `llama`, or `Qwen2Model` for `qwen2`. The registry also maps `mistral` to Llama; reject that alias for this initial allowlist. A model display name does not prove architecture.
3. Check exact target checkpoint identity, not merely the labels SmolLM2-135M or Qwen2.5-0.5B. Independently validate raw config dimensions, layer count, attention/KV heads, head dimension, norm epsilon, vocabulary size, tying, bias flags, ordinary RoPE parameters, absence/null of `rope_scaling`, and absence of quantization/adapters or unsupported architectural features. Unknown config fields that imply altered math require explicit review; Codable may ignore them.
4. Require `L` matching registered block/down-projection count, `kvHeads.count`, and declared `num_hidden_layers`; validate contiguous zero-based keys, single unambiguous call per observed site, expected dense types, and all source/target tensor shapes. Bind layer index semantics as post-block.
5. Require actual loaded norm weight dimension `D`, embedding vocabulary/hidden dimensions `[V,D]`, the correct tied/untied head choice, and expected head absence/presence. Bind sanitized loaded parameter identity as well as source file hashes. Both families discard unused rotary-frequency tensors and remove `lm_head` checkpoint entries when tied; raw files alone do not describe the resulting parameter tree.
6. Persist selected tokenization mode (raw encoding versus chat template, special-token settings), exact token IDs, prefix length, source/target position, batch/mask/cache policy, probe/cotangent construction and seeds, perturbation dtype, Jacobian orientation, fitting objective/regularization, and final norm/head decoder identity.

The pinned loader performs strict parameter update verification, but this does not replace admission checks for mathematical/model-family compatibility. This audit did not load the two named checkpoints or run observer/VJP numerical validation.

## Required evidence before declaring implementation feasible

The separate MLX API audit must confirm documented public Module key traversal; callable loaded RMSNorm/Linear/Embedding; replacement of the exact down-projection output consumed by the caller; observation of RMSNorm inputs or an equivalent connected residual capture; and autodiff support through the actual no-cache attention forward. If any one is unavailable, the LM package alone does not provide the required bridge, and this method remains unproven.

Numerical acceptance should establish zero-perturbation logits parity, residual-boundary parity, final norm/head decoding parity with the ordinary model, source-final identity, VJP directional finite-difference agreement at a suitable precision/tolerance, and repeated-call isolation. Tests must use the exact checkpoint, dtypes, tokenizer, and pin intended for the native artifact.

## Pinned source evidence

All links below refer to the audited local checkout and can also be resolved at the commit above in `https://github.com/ml-explore/mlx-swift-lm`.

- [LanguageModel and output declarations](/Users/camden/Library/Caches/KodaBuildSources/checkouts/mlx-swift-lm/Libraries/MLXLMCommon/LanguageModel.swift:257); [package hidden-state capability](/Users/camden/Library/Caches/KodaBuildSources/checkouts/mlx-swift-lm/Libraries/MLXLMCommon/LanguageModel.swift:480).
- [Llama public model declarations](/Users/camden/Library/Caches/KodaBuildSources/checkouts/mlx-swift-lm/Libraries/MLXLLM/Models/Llama.swift:122); [Qwen2 public model declarations](/Users/camden/Library/Caches/KodaBuildSources/checkouts/mlx-swift-lm/Libraries/MLXLLM/Models/Qwen2.swift:135). Mathematical boundary observations were checked in these same pinned family files; no implementation is reproduced here.
- [Registry family mappings](/Users/camden/Library/Caches/KodaBuildSources/checkouts/mlx-swift-lm/Libraries/MLXLLM/LLMModelFactory.swift:48).
- [ModelContext public ownership boundary](/Users/camden/Library/Caches/KodaBuildSources/checkouts/mlx-swift-lm/Libraries/MLXLMCommon/ModelFactory.swift:76); [ModelContainer.perform](/Users/camden/Library/Caches/KodaBuildSources/checkouts/mlx-swift-lm/Libraries/MLXLMCommon/ModelContainer.swift:89).
- [Public loadWeights contract](/Users/camden/Library/Caches/KodaBuildSources/checkouts/mlx-swift-lm/Libraries/MLXLMCommon/Load.swift:410); [no-cache attention helper](/Users/camden/Library/Caches/KodaBuildSources/checkouts/mlx-swift-lm/Libraries/MLXLMCommon/AttentionUtils.swift:111).
- [Public KVCache state/copy declarations](/Users/camden/Library/Caches/KodaBuildSources/checkouts/mlx-swift-lm/Libraries/MLXLMCommon/KVCache.swift:46); [Tokenizer protocol](/Users/camden/Library/Caches/KodaBuildSources/checkouts/mlx-swift-lm/Libraries/MLXLMCommon/Tokenizer.swift:6).
