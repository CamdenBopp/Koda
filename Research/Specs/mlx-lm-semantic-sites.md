# MLX Swift LM semantic integration contract

Reviewed source: **ml-explore/mlx-swift-lm**, commit **4ab267996c83a1ae60789850cddfe646043cc36d**. Scope is the dense `LlamaModel` and `Qwen2Model` supplied at this commit. This is a public-integration and independently stated mathematical specification, not implementation source or a translation. No dependencies were fetched, imported, or executed. No other repository was reviewed for this document. Proposed fixtures below are newly designed, not upstream tests.

## Feasibility and boundaries

There is **no public residual-stream/block callback API** on either scoped model. Their attention and transformer-block implementation types are internal, so a consuming module cannot name or subclass them. `public` members inside an internal type do not make the type externally usable. The exposed model and inner-model classes are `public`, not `open`, and therefore do not permit external subclass interception. The model's typed layer collection and normalization children are not public properties. Do not advertise generic block or residual hooks on the strength of module enumeration alone. [Llama public surface](https://github.com/ml-explore/mlx-swift-lm/blob/4ab267996c83a1ae60789850cddfe646043cc36d/Libraries/MLXLLM/Models/Llama.swift#L122), [Qwen2 public surface](https://github.com/ml-explore/mlx-swift-lm/blob/4ab267996c83a1ae60789850cddfe646043cc36d/Libraries/MLXLLM/Models/Qwen2.swift#L135).

There **is a usable public attention integration point through a caller-supplied cache**. Both scoped families supply already rotated queries and keys, and unrotated values, to the public `attentionWithCacheUpdate` helper. The helper dispatches to a cache conforming to `KVCacheAttentionProtocol`. That protocol can be implemented in a consuming Swift module; no attention-type subclassing is required. An observing wrapper can delegate attention to the original cache using the same public helper and return the result. A transforming wrapper can pass modified Q/K/V to that delegate or return a modified attention result. This is actual model execution because the returned result continues through the model's output projection and residual addition. [Public cache attention protocol](https://github.com/ml-explore/mlx-swift-lm/blob/4ab267996c83a1ae60789850cddfe646043cc36d/Libraries/MLXLMCommon/KVCache.swift#L215), [public dispatch helper](https://github.com/ml-explore/mlx-swift-lm/blob/4ab267996c83a1ae60789850cddfe646043cc36d/Libraries/MLXLMCommon/AttentionUtils.swift#L111).

This cache route exposes the per-head attention result **before concatenation and before the output projection**. It does not expose the attention branch's projected contribution, a residual sum, an RMS-normalized residual input, raw pre-RoPE Q/K, or attention probabilities as an existing callback. Probabilities can be independently computed for a deliberately limited materialized-cache adapter, but doing so is additional computation and must be identified as such.

Public `loraLayers: [Module]` gives each model's blocks as erased modules. This supports public module/parameter traversal and the separately established MLX child-replacement APIs; it does not expose a callable block interface or a typed replaceable layer collection. Existing ordinary/quantized `Linear` observation can identify checkpoint projection sites, with these semantic limits: Q/K projection output precedes head splitting and RoPE; Q/K/V projection input is already RMS normalized; output-projection input is concatenated attention context; output-projection output is the attention contribution, not the residual sum; MLP down-projection output is the MLP contribution, not the block output. [LoRA module interface](https://github.com/ml-explore/mlx-swift-lm/blob/4ab267996c83a1ae60789850cddfe646043cc36d/Libraries/MLXLMCommon/Adapters/LoRA/LoRAModel.swift#L42).

**An additional observation-only route exists if the separately reviewed public MLX RMSNorm replacement API supports the required children:** inputs to these families' normalization modules coincide with true residual boundaries. The checkpoint-path mapping below is exact for the pinned families. This can supply actual residual snapshots without a replacement block implementation. Replacement feasibility, especially the final normalization child, must be established by the MLX API review; checkpoint/module discovery does not by itself prove a child is replaceable.

| Registered checkpoint/module path | Input tensor's residual meaning |
| --- | --- |
| `model.layers.i.input_layernorm` | Layer `i` residual before attention |
| `model.layers.i.post_attention_layernorm` | Layer `i` residual after attention addition, before feed-forward normalization |
| `model.layers.(i+1).input_layernorm` | Layer `i` residual after feed-forward addition, also layer `i+1` residual before attention |
| `model.norm` | Last layer residual after feed-forward addition, before final normalization |

The two per-layer norm sites must be separately registered and labeled; the second site's name does not mean its input has already been normalized. Intermediate post-block snapshots can be aliased to the next layer's pre-attention input with clear layer attribution. Last-block coverage requires observing the final norm input. The final norm **output** is a separate final-normalized hidden-state site. If public child replacement does not support the final norm, report the last post-block residual site as unsupported rather than substituting the last pre-feed-forward residual.

**Norm-input observation does not establish residual intervention support.** Replacing the input inside a norm wrapper changes the normalized branch computation, while the surrounding block may still retain the original residual as its addition operand. A residual replacement must alter both subsequent normalization/branch use and the matching residual bypass operand. Norm-output edits are normalized-activation interventions. Full residual interventions therefore require an explicitly selected first-party dense-family execution adapter under the mathematical contract below, or an upstream supported hook. Do not relabel projection outputs or logits as residual observations. Successful projection instrumentation on another architecture does not establish that architecture's residual or attention semantics.

For a first observation adapter, require checkpoint `model_type` exactly `llama` or `qwen2` and validate runtime type against the corresponding public model class at the pin. Do not implicitly include `mistral` merely because the factory shares a class, or MoE/multimodal/hybrid variants merely because their names overlap. The scoped model paths have two additive residual branches, pre-branch RMS normalization, and no configurable residual/branch scaling, residual gates, or post-branch output normalization. Bias settings, tied versus untied embeddings, GQA counts, and valid positional settings do not move these norm-input boundaries. Llama's supported attention/MLP bias flags and tied/untied output are therefore compatible with the residual observation mapping; Qwen2 uses the fixed bias rules below. Preserve existing model math rather than adding unsupported residual-scale or postnorm configuration fields. Reject invalid/unsupported model configurations before execution; the pin's RoPE caveats below still apply. A minimal own-execution adapter may be stricter (for example absent RoPE scaling only); publish that narrower limit.

## Public declarations useful to integration

The following are public API declarations only. Full definitions and documentation remain in the linked pinned sources.

```swift
public protocol KVCacheAttentionProtocol: KVCache {
    func updateAndAttend(
        queries: MLXArray,
        keys: MLXArray,
        values: MLXArray,
        scale: Float,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray
}

public func attentionWithCacheUpdate(
    queries: MLXArray,
    keys: MLXArray,
    values: MLXArray,
    cache: KVCache?,
    scale: Float,
    mask: MLXFast.ScaledDotProductAttentionMaskMode = .none
) -> MLXArray
```

See the protocol/helper links above. `BaseKVCache` is an **open** base class, with open cache update, state, mask, copying, trimming, preparation/finalization, and RoPE-offset customization. Its `maxSize` is public non-open and its `offset` is a public stored variable, so do not assume every property can be overridden for forwarding. Directly conforming a forwarding wrapper to `KVCache` avoids that limitation. A subclass of the non-open concrete simple cache is not a valid external integration strategy. [Open cache base](https://github.com/ml-explore/mlx-swift-lm/blob/4ab267996c83a1ae60789850cddfe646043cc36d/Libraries/MLXLMCommon/KVCache.swift#L239).

Both public model classes expose these members, with their respective public configuration and inner-model types:

- `public let vocabularySize: Int`
- `public let kvHeads: [Int]`
- `public let model: LlamaModelInner` / `public let model: Qwen2ModelInner`
- `public init(_ args: LlamaConfiguration)` / `public init(_ args: Qwen2Configuration)`
- `public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray`
- `public var loraLayers: [Module]`

Those model entry points take token IDs shaped `[batch, sequence]`, return logits `[batch, sequence, vocabulary]`, and accept one cache per transformer layer. A non-nil cache array must have sufficient entries; an empty array is not interchangeable with nil. `kvHeads.count` is the layer count for these models. `LlamaModelInner` has no public callable/initializer. `Qwen2ModelInner` does have a public initializer and callable; its callable returns the final **RMS-normalized** hidden states, not the last unnormalized residual stream. Public configuration structs are Codable, but their stored architecture properties are not public getters. `LlamaConfiguration` has a public value initializer; `Qwen2Configuration` must be publicly decoded from configuration data (no public convenience/memberwise initializer). [Llama declarations](https://github.com/ml-explore/mlx-swift-lm/blob/4ab267996c83a1ae60789850cddfe646043cc36d/Libraries/MLXLLM/Models/Llama.swift#L153), [Qwen2 declarations](https://github.com/ml-explore/mlx-swift-lm/blob/4ab267996c83a1ae60789850cddfe646043cc36d/Libraries/MLXLLM/Models/Qwen2.swift#L167).

Public `LanguageModel` additionally supplies `newCache(parameters: GenerateParameters?) throws -> [KVCache]`, the `LMInput.Text`/`LMOutput` entry point with optional state, and preparation APIs. The default text entry point forwards token IDs to the simplified model call. These scoped calls do not consume an externally supplied padding mask as a model attention mask. Do not claim arbitrary padded-batch support merely because `LMInput.Text` has a public `mask` property. [Language model protocol](https://github.com/ml-explore/mlx-swift-lm/blob/4ab267996c83a1ae60789850cddfe646043cc36d/Libraries/MLXLMCommon/LanguageModel.swift#L336).

`TokenIterator` publicly accepts an optional caller-provided cache, so this route is usable beyond manually invoking the model. Its low-level `LMInput` initializers begin at [Evaluate.swift line 974](https://github.com/ml-explore/mlx-swift-lm/blob/4ab267996c83a1ae60789850cddfe646043cc36d/Libraries/MLXLMCommon/Evaluate.swift#L974). Verify the chosen high-level generation path actually receives these wrappers; allocation of fresh unwrapped caches would bypass observation.

## Cache wrapper requirements

The complete `KVCache` requirements declared in the pinned public protocol are listed here for forwarding completeness. These are declarations, not a wrapper implementation:

```swift
var offset: Int { get }
var ropeOffset: RoPEOffset { get }
var maxSize: Int? { get }
var evictedTokenCount: Int { get }
func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray)
var state: [MLXArray] { get set }
var metaState: [String] { get set }
static var serializedClassName: String? { get }
static func restore(state: [MLXArray], metaState: [String]) throws -> any KVCache
var isTrimmable: Bool { get }
var maxTrimCount: Int { get }
func isTrimmable(after positions: Int) -> Bool
@discardableResult func trim(_ n: Int) -> Int
func makeMask(
    n: Int, windowSize: Int?, returnArray: Bool
) -> MLXFast.ScaledDotProductAttentionMaskMode
func copy() -> any KVCache
func prepare(lengths: [Int]?)
func prepare(lengths: MLXArray?)
func finalize()
```

`KVCache` also inherits MLX `Evaluatable`; the public open cache base supplies `open func innerState() -> [MLXArray]`. Forward evaluated storage through the applicable MLX evaluation interface, verified by the separate MLX review. Several listed requirements have default implementations, but a transparent wrapper must preserve delegate behavior where those defaults differ. For unsupported persistence, retain the default nil serialization class name and throwing restoration behavior instead of claiming to serialize/restore the wrapped attention instrumentation.

Both scoped models provide `kvHeads: [Int]` with one entry per layer in forward order. The default `newCache(parameters:)` produces one attention cache per entry. Wrap each returned cache one-to-one with the same zero-based index; supply the complete array to the public model call. Layer `i` consumes cache array entry `i`. These models derive their mask from the **first** cache before applying the same mask across layers, so all wrappers/delegates must agree on timeline and mask policy. Assert layer count and aligned offsets; no cache may be skipped or shared between layers. A newly wrapped cache must not reset an already populated delegate's offset.

A wrapper must preserve the delegate's offset, RoPE offset, maximum size, eviction count, mask behavior, state/metadata, evaluated storage, trimming limits, prepare/finalize behavior, and independent-copy semantics. It must append each incoming K/V exactly once. The RoPE offset is read **before** the append; advancing it early changes model positions. Provide one stable layer identity per wrapper and avoid passing the wrapper back to itself as its own attention delegate.

Forwarding through `attentionWithCacheUpdate` with the original underlying cache preserves that cache's native, quantized, or ordinary attention route. The dispatch gives the public cache-attention protocol precedence over the public quantized-cache protocol (a special concrete compressed-cache route is checked earlier). A transparent observer should retain the actual underlying cache instance, rather than pretending that every cache's serialized `state` is a pair of dense temporal K/V arrays. Model-weight quantization is independent of KV-cache quantization.

For the first supported version, ordinary append-only caches, unpadded inputs, fixed scalar offsets, and direct calls are a defensible scope. Do not claim rotating-cache, compressed-cache, per-row offset, speculative rewind, cache persistence, or automatic dynamic-cache-replacement support until the whole wrapper lifecycle is validated. The public protocols make several of these extensions possible, but possibility is not test coverage. The cache protocol includes `RoPEOffset.scalar(Int)` and `.batch(MLXArray)`; its default offset is scalar. [Cache requirements](https://github.com/ml-explore/mlx-swift-lm/blob/4ab267996c83a1ae60789850cddfe646043cc36d/Libraries/MLXLMCommon/KVCache.swift#L46), [batched offset interface](https://github.com/ml-explore/mlx-swift-lm/blob/4ab267996c83a1ae60789850cddfe646043cc36d/Libraries/MLXLMCommon/RoPEApplication.swift#L13).

## Minimal dense-family mathematical contract

This contract describes a deliberately small standard decoder family compatible with unscaled dense Llama and Qwen2 checkpoint semantics. It is mathematical, independent of a source-code organization. It applies only after validating all shapes/configuration and rejecting unsupported variants.

Let hidden width be `d`, feed-forward width `f`, query-head count `H`, KV-head count `J`, and head width `r`. Require `H > 0`, `J > 0`, `H` divisible by `J`, and even positive `r`. Qwen2 uses `r = d/H` with divisibility required. Llama uses `head_dim` if present, otherwise `d/H`; its query width can therefore be `H*r` rather than `d`. Tensors use token-major residual layout `[B,T,d]` and head-major attention layout `[B,heads,T,r]`.

For any last-axis vector `u`, define RMS normalization with learned gain `g` and checkpoint epsilon `e` as

`N_g(u) = g ⊙ u / sqrt(mean(u ⊙ u) + e)`.

For an affine checkpoint projection with output-by-input weight `W`, define `P(u) = u Wᵀ + b`, with absent bias interpreted as zero. In a quantized layer, `P` means the public quantized layer's numerical operation using its packed representation and declared quantization settings; packed `weight` is not a floating matrix to multiply directly.

One block is specified by the following simultaneous mathematical relationships:

`n = N_input(x)`

`q = R_position(P_query(n))`, `k = R_position(P_key(n))`, `v = P_value(n)`

`p[b,h,t,s] = softmax_s( dot(q[b,h,t,:], K[b,floor(h/(H/J)),s,:]) / sqrt(r) + m[b,h,t,s] )`

`c[b,h,t,:] = Σ_s p[b,h,t,s] V[b,floor(h/(H/J)),s,:]`

`a = P_output(concat_heads(c))`

`y = x + a`

`z = N_feedforward(y)`

`u = P_down( SiLU(P_gate(z)) ⊙ P_up(z) )`, with `SiLU(w) = w / (1 + exp(-w))`

`x_next = y + u`.

`K,V` contain cached history followed by this call's incoming K/V. With no cache they contain only this call. The key cache stores **rotated** keys; values receive no rotary transform. The causal mask allows key position `s` only when its absolute position is no greater than the query position; disallowed scores have mathematical value negative infinity. Single-token continuation sees all retained causal history. This contract includes grouped-query attention with contiguous groups of `H/J` query heads sharing one KV head. It includes no Q/K normalization, attention dropout, branch scaling, residual gating, sliding window, or mixture of experts.

The unscaled rotary transform uses angle `position * theta^(-2i/r)` for pair index `i`. In nontraditional layout the pair consists of coordinates `i` and `i+r/2`; traditional layout pairs adjacent coordinates `2i,2i+1`. Each pair undergoes the standard planar rotation `(a cos(angle) - b sin(angle), a sin(angle) + b cos(angle))`. Offset zero is the no-cache start; continuation position starts at the cache's prior RoPE offset. Only Q and K receive this transform, across their full head width.

The model begins with token embedding lookup. Blocks apply the above relationships in layer order. Final hidden state is `N_final(last_block_residual)`. Logits use an untied bias-free output matrix when configured, otherwise the embedding table transposed as the output projection.

### Semantic site definitions for an optional adapter

These site labels are a proposed adapter vocabulary, not upstream API names:

| Proposed semantic site | Exact quantity | Shape |
| --- | --- | --- |
| residual before attention | `x` | `[B,T,d]` |
| normalized attention input | `n` | `[B,T,d]` |
| query/key before rotary | head-shaped `P_query(n)` / `P_key(n)` | `[B,H,T,r]` / `[B,J,T,r]` |
| query/key after rotary | `q` / incoming `k` | `[B,H,T,r]` / `[B,J,T,r]` |
| value before cache append | incoming `v` | `[B,J,T,r]` |
| per-head attention context | `c` | `[B,H,T,r]` |
| attention contribution | `a` | `[B,T,d]` |
| residual after attention | `y` | `[B,T,d]` |
| normalized feed-forward input | `z` | `[B,T,d]` |
| feed-forward contribution | `u` | `[B,T,d]` |
| residual after block | `x_next` | `[B,T,d]` |
| final normalized hidden state | `N_final(...)` | `[B,T,d]` |

The public cache route directly supplies the after-rotary Q/K, incoming V, and per-head attention-context sites. Full adapter execution can supply all sites. A callback replacement must become the quantity used in subsequent mathematical relationships; retaining a detached modified copy is observation only. Last block residual and final normalized hidden state must be separate sites. `post_attention_layernorm` is a checkpoint name for the normalization of `y` before feed-forward processing, not an output normalization of the attention branch or of the final block.

### RoPE scope beyond the minimal contract

The public `initializeRope(dims:base:traditional:scalingConfig:maxPositionEmbeddings:) -> RoPELayer` and `applyRotaryPosition(_:to:offset:)` permit an adapter to reuse library RoPE without reproducing implementation. [Public initializer](https://github.com/ml-explore/mlx-swift-lm/blob/4ab267996c83a1ae60789850cddfe646043cc36d/Libraries/MLXLMCommon/RoPEUtils.swift#L444), [offset application](https://github.com/ml-explore/mlx-swift-lm/blob/4ab267996c83a1ae60789850cddfe646043cc36d/Libraries/MLXLMCommon/RoPEApplication.swift#L58).

At this pin Llama configuration decoding accepts `linear`, `dynamic`, and `llama3` scaling declarations, requires `factor`, and recognizes either `type` or `rope_type`. However, the shared public initializer does not dispatch a `dynamic` type. Do not equate successful config decoding with working forward support; a first adapter should reject it. Qwen2's scoped behavior applies reciprocal-factor position scaling only for `rope_scaling.type == "linear"`; it does not use `rope_type` as that alias. Other Qwen2 scaling declarations are not an established semantic extension of this contract. Start with absent scaling, or separately validate a narrowly documented linear option. A first-party adapter must not silently interpret an unsupported variant as ordinary RoPE.

## Checkpoint/configuration schema

These strings describe the public checkpoint compatibility schema, not Swift private property names. Read configuration data directly into adapter-owned values; the public configuration types' internal stored properties do not supply external getters.

| JSON key | Llama behavior at this pin | Qwen2 behavior at this pin |
| --- | --- | --- |
| `model_type` | standard factory value `llama` | standard factory value `qwen2` |
| `hidden_size`, `num_hidden_layers`, `intermediate_size`, `num_attention_heads`, `rms_norm_eps`, `vocab_size` | required | required |
| `num_key_value_heads` | defaults to query-head count | required |
| `head_dim` | optional explicit head width | no head-width override in scoped model |
| `rope_theta` | default 10000 | default 1000000 |
| `rope_traditional` | default false | default false |
| `rope_scaling` | optional; see scope above | optional; see scope above |
| `max_position_embeddings` | optional RoPE metadata | not used by this scoped dense path |
| `tie_word_embeddings` | default true | default false |
| `attention_bias` | default false; affects Q/K/V/output projections | scoped Q/K/V have bias; output has no bias |
| `mlp_bias` | default false; affects all three MLP projections | scoped MLP projections have no bias |

For each zero-based layer index `i`, standard dense parameter keys and unquantized shapes are:

| Tensor path | Shape |
| --- | --- |
| `model.embed_tokens.weight` | `[vocab_size,d]` |
| `model.layers.i.input_layernorm.weight` | `[d]` |
| `model.layers.i.post_attention_layernorm.weight` | `[d]` |
| `model.layers.i.self_attn.q_proj.weight` | `[H*r,d]` |
| `model.layers.i.self_attn.k_proj.weight`, `.v_proj.weight` | `[J*r,d]` each |
| `model.layers.i.self_attn.o_proj.weight` | `[d,H*r]` |
| `model.layers.i.mlp.gate_proj.weight`, `.up_proj.weight` | `[f,d]` each |
| `model.layers.i.mlp.down_proj.weight` | `[d,f]` |
| `model.norm.weight` | `[d]` |
| `lm_head.weight` when untied | `[vocab_size,d]` |

Present projection bias tensors use the same module path plus `.bias`, with the output width as their length. A tied head uses the embedding as output projection; the model sanitizer discards `lm_head` tensors in that case, including quantization auxiliaries. Both sanitizers discard unused checkpoint entries containing the standard precomputed rotary inverse-frequency name. This does not authorize accepting arbitrary missing or extra tensors. [Llama configuration/schema](https://github.com/ml-explore/mlx-swift-lm/blob/4ab267996c83a1ae60789850cddfe646043cc36d/Libraries/MLXLLM/Models/Llama.swift#L210), [Qwen2 configuration/schema](https://github.com/ml-explore/mlx-swift-lm/blob/4ab267996c83a1ae60789850cddfe646043cc36d/Libraries/MLXLLM/Models/Qwen2.swift#L210).

## Standard local loading and quantized checkpoints

`LLMTypeRegistry.shared` already registers `qwen2` with `Qwen2Configuration` and `Qwen2Model`; a custom Qwen2 registration is unnecessary. It registers `llama` with the corresponding Llama types. A private adapter should prefer a separate registry/factory instance over globally overwriting built-in registration. The public `ModelTypeRegistry` actor supports registering creators and creating a model from configuration `Data` plus its model-type string. [Built-in mapping](https://github.com/ml-explore/mlx-swift-lm/blob/4ab267996c83a1ae60789850cddfe646043cc36d/Libraries/MLXLLM/LLMModelFactory.swift#L48), [registry API](https://github.com/ml-explore/mlx-swift-lm/blob/4ab267996c83a1ae60789850cddfe646043cc36d/Libraries/MLXLMCommon/Registries/ModelTypeRegistry.swift#L6).

Public local loading is `LLMModelFactory.shared.load(from: URL, using: any TokenizerLoader, progress: LoadProgressHandlers)` or its `loadContainer` counterpart. This reads `config.json`, uses `model_type` to instantiate the model, loads local tokenizer assets through the supplied tokenizer loader, and loads weights. It requires no downloader. Standard safetensors selection uses a valid `model.safetensors.index.json`, otherwise conventional `model*.safetensors`, then `weight*.safetensors`, with a remaining-file fallback. A bare checkpoint test can instantiate a decoded public model and use public `loadWeights` without a tokenizer; a true factory test must provide tokenizer assets or a deliberate fixture tokenizer loader. [Local factory API](https://github.com/ml-explore/mlx-swift-lm/blob/4ab267996c83a1ae60789850cddfe646043cc36d/Libraries/MLXLMCommon/ModelFactory.swift#L238), [weight loading API](https://github.com/ml-explore/mlx-swift-lm/blob/4ab267996c83a1ae60789850cddfe646043cc36d/Libraries/MLXLMCommon/Load.swift#L409).

At this pin the standard factory decodes **`config.json.quantization`** through `BaseConfiguration.perLayerQuantization`. It does **not** decode `quantization_config` as an alternative key. The block requires `group_size` and `bits`; absent `mode` means affine. It may contain full module-path overrides, each with its own quantization object, and module-path values `false` to skip quantization. Public `BaseConfiguration.Quantization(groupSize:bits:)` constructs affine settings; Codable decoding can obtain a declared mode. [Base configuration](https://github.com/ml-explore/mlx-swift-lm/blob/4ab267996c83a1ae60789850cddfe646043cc36d/Libraries/MLXLMCommon/BaseConfiguration.swift#L13).

For standard affine quantized linear/embedding modules, save the actual packed `.weight` and auxiliary `.scales` and `.biases` tensors produced by MLX quantization, plus any ordinary projection `.bias`. The plural quantization `.biases` and singular neural projection `.bias` are different parameters. Shapes/dtypes/packing follow the public MLX layer API already separately reviewed; this review did not inspect that dependency. Do not infer original input width from packed weight's last dimension without the quantization metadata.

The loader replaces eligible model modules using the resolved quantization settings **only when their checkpoint path has `.scales`**, then strictly verifies all parameters. Therefore merely adding a quantization JSON block to a float checkpoint does not quantize its saved tensors; conversely packed tensors without the corresponding settings do not form a supported standard load. The public `convert(modelDirectory:tokenizerDirectory:model:to:options:progressHandler:perLayerQuantization:)` helper produces a standard quantized local directory, including safetensors/index, sidecars, and `quantization` metadata (it also writes `quantization_config`). Do not invent a custom quantized persistence schema for this test. [Loading behavior](https://github.com/ml-explore/mlx-swift-lm/blob/4ab267996c83a1ae60789850cddfe646043cc36d/Libraries/MLXLMCommon/Load.swift#L409), [conversion API](https://github.com/ml-explore/mlx-swift-lm/blob/4ab267996c83a1ae60789850cddfe646043cc36d/Libraries/MLXLMCommon/ModelConversion.swift#L218).

The minimal semantic adapter may support quantized **model weights** while explicitly declining quantized **KV caches**. Preserve the public quantized projection operation or use its public dequantization semantics with validated numerical tolerance; never treat packed weight storage as dense floating weights. Quantization support does not make a different architecture semantically supported.

## Independently designed acceptance fixtures

These are proposed tests, not claims that tests were executed during this review.

1. **Small analytic residual fixture.** One block, hidden width 4, two query heads, one KV head, head width 2, feed-forward width 8, no biases, unscaled RoPE, unit normalization gains. Choose one nonzero token embedding and a nonzero output projection; choose zero feed-forward weights. Verify `residual_after_attention = residual_before_attention + attention_contribution`, `residual_after_block = residual_after_attention`, and final normalized hidden differs from that residual for a non-unit RMS. This catches fake residual sites and mislabeled postnorm output.
2. **Position/GQA fixture.** Two distinct input positions, four query heads, two KV heads, head width 2. Choose distinguishable query-head projections and two distinct value-head constants. At position zero RoPE is identity; at position one at least one Q/K pair changes while preserving pair norm. Verify the first two query heads use the first value head and the next two use the second. Compare a two-token no-history forward against one-token prefill followed by one-token continuation at the second-token logits and recorded sites. New K/V sequence length must be 1 during continuation, even when total cache length is 2.
3. **Real public cache interception.** Run the public Llama or Qwen2 model using ordinary model-created caches, then fresh forwarding wrappers on equivalent caches. Materialize both runs. A no-op observer must preserve logits and cache offsets; wrapper calls must occur once per layer per forward. Zeroing the returned per-head attention context must change that model's downstream projected attention contribution/logits for a nondegenerate fixture. This proves connection to real model execution without a block hook.
4. **First-party residual intervention.** In the optional semantic adapter, replace an early-layer residual by a distinct finite same-shaped tensor. Verify downstream normalized inputs and logits respond. Separately alter only the callback's detached copy and verify that this is not reported as an intervention. Verify edited tensors at each site have validated shape and floating dtype before further model math.
5. **Qwen2 standard local checkpoint.** Create a two-layer fixture with hidden width 64, feed-forward width 128, four query heads, two KV heads, vocabulary size 96, required Q/K/V biases, untied head, unscaled nontraditional RoPE. Use deterministic asymmetric small finite weights (for example an independently selected modular arithmetic sequence varying by tensor and index). Serialize normal standard checkpoint keys/config. Load via the built-in `qwen2` registry and local factory using deliberate fixture tokenizer assets/loader. Compare logits with the independently constructed public-model baseline. This catches omission of Q/K/V biases and Qwen2's default untied head.
6. **Quantized directory round trip.** Convert that fixture through the public standard conversion API with affine 4-bit, group size 32. Reload from disk through the standard factory. Assert actual quantized projection modules and auxiliary parameters exist; run prompt and continuation calls; observe ordinary projection and cache attention sites. Compare adapter execution against the same reloaded quantized public model, not against unquantized weights as an exact equality test. A float baseline measures quantization error separately. Include a per-layer float override and a differing valid per-layer quantization setting to catch silent global-default assumptions.
7. **Unsupported boundary fixture.** An unrelated `model_type`, an incompatible head count, a dense checkpoint with unsupported positional scaling, and an unimplemented cache strategy must produce a specific unsupported/invalid-configuration result before semantic execution. Generic projection instrumentation may remain available, but these cases must not receive claimed residual/attention semantics.

Use exact equality for integer offsets, shapes, identity of site boundaries, and counts. Establish small explicit numeric tolerances for floating results according to dtype/kernel; a reasonable initial FP32 acceptance target is relative/absolute error on the order of `1e-4`, tightened when the actual execution route permits it. Compare like precision and identical quantized representations. Do not hide a wrong semantic boundary behind a loose tolerance. Every recorded tensor must be materialized before exporting host values or crossing an isolation boundary; `ModelContainer.perform` provides exclusive model access and requires evaluation before returning arrays as host data. [Container API](https://github.com/ml-explore/mlx-swift-lm/blob/4ab267996c83a1ae60789850cddfe646043cc36d/Libraries/MLXLMCommon/ModelContainer.swift#L96).
