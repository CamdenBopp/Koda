# mlx-swift-lm bounded generation API contract

Status: clean-room API and observable-behavior analysis, 2026-11-09.

Source scope: **only** `ml-explore/mlx-swift-lm`, revision `4ab267996c83a1ae60789850cddfe646043cc36d`. The checkout at `/Users/camden/Library/Caches/KodaBuildSources/checkouts/mlx-swift-lm` was verified with `git rev-parse HEAD`; its working tree was clean. No upstream code was executed, no models were downloaded, and no other repository or Koda implementation was inspected. The declaration excerpts below omit bodies and unrelated members; protocol requirements inherit their protocol's public accessibility. All application policies below are new requirements, not upstream implementation translations.

## Finding and supported scope

A first-party token loop is supported by public APIs: allocate fresh caches for an already loaded, exclusively owned `ModelContext`, forward a nonempty single prompt, select its final next-token logit row, select a token, and forward one token at a time with the same caches and the preceding `LMOutput.state`.

This contract targets small dense causal text models using the public `LlamaModel` and `Qwen2Model` runtime families. It does not establish support for every model registered by the package, VLM input preparation, recurrent/hybrid models, speculative decoding, tools, or framed response protocols. A checkpoint name alone is not a runtime-family check. Qualify each exact checkpoint/configuration/tokenizer combination separately.

The raw prompt is the authoritative input. Do not silently apply a chat template, inject BOS, strip a thinking opener, or retokenize between arms. If a chat template is desired, render it once before freezing the prompt token IDs and record the rendering inputs and resulting IDs.

## Public input, context, and forward declarations

Sources: [LanguageModel.swift](https://github.com/ml-explore/mlx-swift-lm/blob/4ab267996c83a1ae60789850cddfe646043cc36d/Libraries/MLXLMCommon/LanguageModel.swift), [ModelFactory.swift](https://github.com/ml-explore/mlx-swift-lm/blob/4ab267996c83a1ae60789850cddfe646043cc36d/Libraries/MLXLMCommon/ModelFactory.swift).

```swift
// ModelContext
public var configuration: ModelConfiguration
public var model: any LanguageModel
public var processor: any UserInputProcessor
public var tokenizer: Tokenizer

// LMInput.Text
public let tokens: MLXArray
public let mask: MLXArray?
public init(tokens: MLXArray, mask: MLXArray? = nil)
public var sequenceLengths: [Int]?

// LMInput
public init(tokens: MLXArray, mask: MLXArray? = nil)
public init(
    text: LMInput.Text,
    image: LMInput.ProcessedImage? = nil,
    video: LMInput.ProcessedVideo? = nil,
    audio: LMInput.ProcessedAudio? = nil
)

// LanguageModel requirements
func prepare() throws
func prepare(
    _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
) throws -> PrepareResult
func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?)
    -> LMOutput
func nextTokenLogits(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?)
    -> LMOutput
func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray
func newCache(parameters: GenerateParameters?) throws -> [KVCache]
func cacheStatus(parameters: GenerateParameters?) throws -> KVCacheStatus

// LMOutput
public let logits: MLXArray
public let state: State?
public init(logits: MLXArray, state: LMOutput.State? = nil)

// LMOutput.State
public init()
public subscript<T>(_ key: Key<T>) -> T?

// PrepareResult
case tokens(LMInput.Text)
case logits(LMOutput)
```

`ModelContext` is not a Sendable inference handle. Preserve exclusive model access over the entire arm, including outstanding GPU work and cleanup. Its initialization establishes inference/evaluation mode. `LanguageModel.prepare()` is the derived-state lifecycle hook for checkpoint/adapter topology changes; it is different from prompt `prepare(_:cache:state:prefill:)`. Do not call lifecycle preparation concurrently with inference or assume it is needed for every token.

For the scoped dense families the public full forward accepts batch-by-sequence token arrays and produces batch-by-sequence-by-vocabulary logits. Use `[1, P]` for a nonempty prompt and `[1, 1]` for a decode input. Check rank, batch size, finite selected logits, and vocabulary dimension at the boundary rather than assuming every `LanguageModel` has this layout. The simpler `MLXArray` forward is also public on both `LlamaModel` and `Qwen2Model`, with `public let vocabularySize: Int` and `public let kvHeads: [Int]`.

`LMOutput.state` is optional model-owned continuation state. Begin a cold arm with nil and replace the carried state with each output's state, including nil. Do not synthesize keys, introspect its contents, serialize it by reflection, or share it across arms. State and cache form one continuation pair. The full typed forward is the appropriate stable interface even when these dense models currently need no additional state.

`nextTokenLogits` may omit earlier position rows, while preserving cache updates and output state. Its documented contract therefore permits a final-row optimization. Use the regular typed forward when recording logits for several prompt positions. There is no public selected-hidden-position projection capability required by this contract; do not depend on package-only capabilities.

Prompt preparation returns either residual tokens or a next-token `LMOutput`. A general iterator must handle both. The scoped first-party dense loop can directly forward the whole short raw text prompt, which avoids architecture-specific prompt preparation and makes its exact sequence of forwards explicit. This choice requires a strict prompt-length bound because full prompt logits and attention workspace can be large.

## Exact bounded forward census (application policy)

Let the frozen prompt have P > 0 IDs, let G >= 0 be the maximum number of **selected generated token candidates**, and let K be the number actually selected. A stop candidate counts toward K even when excluded from visible content. The application must define this candidate cap explicitly, since emitted-content counts can differ.

For G = 0, select no candidates and perform no inference forwards. For G > 0, the prompt forward obtains the distribution for candidate 0. Each additional selected candidate requires exactly one forward of its preceding selected token. Stop immediately after selecting a terminal candidate, reaching G, or observing cancellation. Never forward a terminal candidate or submit an additional decode merely to discover that the cap has been met.

Thus an uninterrupted run with K > 0 performs one prompt forward plus K - 1 one-token forwards, processes P + K - 1 positions, and leaves the final selected candidate absent from its cache. For K = 0, it performs zero forwards. This cache endpoint is intentional: a completed immutable ledger is not a resumable chat session. Record it, rather than claiming all recorded tokens are cached. With cancellation, additionally record forwards submitted/completed and selected-row evaluations: cancellation may arrive during an indivisible forward.

Before each permitted forward and before each selection, observe cancellation. A synchronous model call has no public cancellation argument; a short prompt bound limits the uninterruptible prefill. Cancellation cannot retroactively undo submitted GPU work. Settle outstanding work on the execution stream before releasing exclusive access or changing model weights; the exact MLX evaluation/synchronization primitives must be verified separately against the pinned MLX dependency.

Use a fresh `newCache(parameters:)` result and nil state for every base/edit/random arm and every prompt/sample. Cache arrays contain reference-owned mutable storage: assigning an array of cache references is not cache isolation. No arm may reuse another arm's prompt cache, sampler object, processor, decoder, or carried state.

## Tokenizer and stop identity

Source: [Tokenizer.swift](https://github.com/ml-explore/mlx-swift-lm/blob/4ab267996c83a1ae60789850cddfe646043cc36d/Libraries/MLXLMCommon/Tokenizer.swift).

```swift
// Tokenizer requirements
func encode(text: String, addSpecialTokens: Bool) -> [Int]
func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String
func convertTokenToId(_ token: String) -> Int?
func convertIdToToken(_ id: Int) -> String?
func makeStreamingDetokenizer() -> any StreamingDetokenizer
var bosToken: String? { get }
var eosToken: String? { get }
var unknownToken: String? { get }

// Public extension members
public func encode(text: String) -> [Int]
public func decode(tokenIds: [Int]) -> String
public var eosTokenId: Int?
public var unknownTokenId: Int?

// StreamingDetokenizer requirements
mutating func append(token: Int)
mutating func finish() -> String?
```

`StreamingDetokenizer` is also an `IteratorProtocol<String>`; its inherited `next()` provides stable available text. Create one decoder per sequence and flush `finish()` once after the final token. The no-argument encode convenience adds special tokens; the decode convenience preserves them. For reproducible raw prompts, use pretokenized IDs or explicitly set `addSpecialTokens`. For audit text, explicitly use `skipSpecialTokens: false`.

The token-level EOS set used by upstream raw generation is the union of `ModelConfiguration.eosTokenIds`, the tokenizer's optional `eosTokenId`, and IDs successfully resolved from `ModelConfiguration.extraEOSTokens`. An unknown-token ID is also a terminal condition. Record all input sources, resolved IDs, unresolved strings, and the selected terminal ID. Do not classify an unresolved marker as an EOS ID or substitute an encoding of several tokens for a single ID.

Relevant public configuration fields are `public var extraEOSTokens: Set<String>`, `public var eosTokenIds: Set<Int> = []`, `public var stopStrings: Set<String>?`, and `public var effectiveStopStrings: Set<String>`. Decoded stop strings and token stops are different policies: raw token generation does not supply the text parser's decoded stop-string behavior. The initial bounded ledger should use explicit token stops only. If text-stop matching is added later, version it separately and record its match range and token-boundary ambiguity.

Store both selected candidate IDs (including a terminal stop candidate) and visible content IDs (excluding terminal EOS/unknown under the selected policy), with independent counts. `decode([a]) + decode([b])` need not equal `decode([a,b])`; full-sequence decode is the canonical textual rendering, not concatenated single-token strings.

## Greedy and reproducible sampling

Source: [Evaluate.swift](https://github.com/ml-explore/mlx-swift-lm/blob/4ab267996c83a1ae60789850cddfe646043cc36d/Libraries/MLXLMCommon/Evaluate.swift).

```swift
// LogitSampler requirement
func sample(logits: MLXArray) -> MLXArray

// ArgMaxSampler
public init()
public func sample(logits: MLXArray) -> MLXArray

// TopPSampler
public init(
    temperature: Float, topP: Float = 1.0, topK: Int = 0, minP: Float = 0.0,
    seed: UInt64? = nil
)

// CategoricalSampler
public init(temperature: Float, seed: UInt64? = nil)

// GenerateParameters
public var maxTokens: Int?
public var temperature: Float
public var topP: Float
public var topK: Int
public var minP: Float
public var seed: UInt64?
public var logProbabilities: Int?
public func sampler() -> LogitSampler
public func processor() -> LogitProcessor?
```

At temperature zero, parameter-driven sampling uses argmax and the seed is inert. This is the preferred first baseline. Record dtype, device/runtime, numerical policy, and a deterministically defined tie policy; a fixed seed does not establish cross-device or cross-version bitwise equality.

For sampled runs, instantiate a fresh sampler per arm/sample using an explicit seed. The seeded first-party samplers own an independent random state; they do not require reseeding a global generator. Reusing a sampler consumes its random sequence and breaks paired initialization. Upstream documents reproducibility for equal seed, prompt, and parameters; edited logits are intentionally different inputs, so equal seeds pair stochastic conditions but do not promise equal generated IDs or equal effective randomness after divergent paths.

If penalties or a custom processor are enabled, freeze all parameters and create a fresh processor per arm. A first-party loop must explicitly own its processor lifecycle (prompt, per-step processing, selection notification, emission notification, finalization). Merely constructing `GenerateParameters` does not apply processing to a direct model forward. The simplest initial contract disables penalties, filters, custom processors, thinking-budget forcing, and speculative decoding.

## Bounded logits observations

`LMOutput.logits` is a public `MLXArray`; the language-model API does not require a separate hook to read selected output rows. For each decision record the final sequence row for batch 0, with candidate position, preceding input position, vocabulary ID ordering, dtype and normalization stage. With P prompt positions, row j predicts the token after prompt position j, not prompt position j itself. Generated candidate i uses the distribution conditioned on the full prompt and candidates before i.

Persist only predeclared bounded observations: a bounded list of row positions and vocabulary IDs, chosen token logit/log probability, and optionally bounded top-k candidates. A full P-by-vocabulary host dump is not required. Full regular forward may still materialize all prompt logits on device; selecting rows afterward does not eliminate that allocation. Use short prompt caps or separately qualify a chunked scheme before increasing bounds.

Mathematical reporting convention: for raw logits z, log p(v) = z(v) - log(sum(exp(z))). Temperature-scaled or filtered sampling probabilities must be labeled separately. Upstream `GenerateTokenLogProbabilities` reports the post-processor distribution **before** temperature and sampler filters; that is not necessarily raw-model log probability.

Public reporting types include `GenerateTokenLogProbability` (`public let token: Int`, `public let logProbability: Float`), `GenerateTokenLogProbabilities` (`public let chosen: GenerateTokenLogProbability`, `public let topLogProbabilities: [GenerateTokenLogProbability]`), and `DeferredTokenLogProbabilities` with `public func materialize() -> GenerateTokenLogProbabilities`. These deferred values must be materialized on the generation worker before passing Sendable records outward. A direct full-forward observation can retain its own bounded raw values; upstream token probability reporting is an alternative, not a raw-logit hook.

## Optional upstream raw stream and completion semantics

The same Evaluate.swift exposes these exact overloads:

```swift
public func generateTokensTask(
    input: LMInput,
    cache: [KVCache]? = nil,
    state: LMOutput.State? = nil,
    parameters: GenerateParameters,
    context: ModelContext,
    includeStopToken: Bool = false,
    components: GenerationComponents = .init(),
    wiredMemoryTicket: WiredMemoryTicket? = nil
) throws -> (AsyncStream<TokenGeneration>, Task<Void, Never>)

public func generateTokens(
    input: LMInput,
    cache: [KVCache]? = nil,
    state: LMOutput.State? = nil,
    parameters: GenerateParameters,
    context: ModelContext,
    includeStopToken: Bool = false,
    components: GenerationComponents = .init(),
    wiredMemoryTicket: WiredMemoryTicket? = nil
) throws -> AsyncStream<TokenGeneration>

// TokenGeneration cases
case token(Int)
case info(GenerateCompletionInfo)

// GenerateStopReason cases
case stop
case length
case steered
case cancelled

// TokenIterator
public init(
    input: LMInput, model: any LanguageModel, cache: [KVCache]? = nil,
    state: LMOutput.State? = nil,
    parameters: GenerateParameters, components: GenerationComponents = .init()
) throws
mutating public func next() -> Int?
```

`TokenIterator` exposes `state`, `tokenCount`, `maxTokens`, `promptPrefillTime`, `lastLogProbabilities`, `evictedTokenCount`, and `reasoningTokenCount`. It is a token generator, not an EOS-aware complete response parser: stop policy is supplied by the outer loop. Its preparation occurs during initialization. Its documented asynchronous evaluation and observable lookahead mean cap zero can still incur prefill/selection work at construction, and returning a token can already have submitted later work. Do not claim its forward count equals its emitted-token count or use it for the exact census above without separately documenting lookahead.

Prefer the task-returning raw overload when using upstream streaming. Explicitly cancel the returned task on cancellation/early exit and await its value before releasing exclusive model access. Breaking iteration alone is not a dependable ownership boundary. The worker reports final info, settles execution-stream work and finishes the stream; an info event can precede full cleanup. A cancelled consumer may not receive final info, so application cancellation records must not depend on receiving it.

`includeStopToken: true` yields the terminating EOS/unknown token and includes it in `generationTokenCount`; false excludes it. The selected stop candidate still consumes iterator token budget. Consequently, emitted count can be one less than the candidate cap. EOS/unknown on the final allowed candidate is a stop, while natural cap exhaustion is length. `GenerateCompletionInfo` publicly provides `promptTokenCount`, `generationTokenCount`, `evictedTokenCount`, optional reasoning/answer counts, times, and `stopReason`; `.stop` alone does not reveal the precise stop ID. Use included stop tokens or application-owned selection to preserve identity.

`generateLoopTask` and `TokenLoopHandler` support a custom raw handler. `LogProbabilityTokenLoopHandler<Base: TokenLoopHandler>` can wrap `RawTokenLoopHandler` to emit bounded probability records when `GenerateParameters.logProbabilities` is configured. The plain `TokenGeneration` stream does not itself include logits/probabilities or return final `LMOutput.state`.

The decoded `Generation` stream can separate `.reasoning(String)` from `.chunk(String)` and remove protocol delimiters. It is unsuitable as the sole token identity ledger.

## Thinking-boundary recording

`ModelConfiguration.reasoningConfig` is a public optional `ReasoningConfig`. Public fields include `startDelimiter`, `endDelimiter`, `implicitEndDelimiters`, `promptStrategy`, `isSpecialToken`, `channel`, and `budgetTransition`. These describe a model-specific output protocol, not a universal reasoning taxonomy.

Freeze the boundary policy with the prompt, including whether the prompt ends inside an already opened reasoning span. Keep raw generated IDs and canonical special-token-preserving decoded text. Store boundary events as token positions when markers resolve exactly; otherwise record text ranges plus ambiguity. Do not assume `<think>` or `</think>` is one token, count every token before the closer as a special “thinking token,” or infer no reasoning merely because no opener was generated. Record truncated/open/unmatched spans at cap or cancellation. Nil configuration means unclassified, not proof of no reasoning. Any plain-delimiter detector should reject unsupported labeled-channel protocols rather than silently misclassify them.

## Context, cache capacity, and memory

Sources: [KVCache.swift](https://github.com/ml-explore/mlx-swift-lm/blob/4ab267996c83a1ae60789850cddfe646043cc36d/Libraries/MLXLMCommon/KVCache.swift), [KVCacheConfiguration.swift](https://github.com/ml-explore/mlx-swift-lm/blob/4ab267996c83a1ae60789850cddfe646043cc36d/Libraries/MLXLMCommon/KVCacheConfiguration.swift), [CacheConfiguration.swift](https://github.com/ml-explore/mlx-swift-lm/blob/4ab267996c83a1ae60789850cddfe646043cc36d/Libraries/MLXLMCommon/CacheConfiguration.swift), [PrefillParameters.swift](https://github.com/ml-explore/mlx-swift-lm/blob/4ab267996c83a1ae60789850cddfe646043cc36d/Libraries/MLXLMCommon/PrefillParameters.swift).

```swift
// GenerateParameters
public var maxKVSize: Int?
public var kvCache: KVCacheConfiguration?
public var kvBits: Int?
public var kvGroupSize: Int
public var quantizedKVStart: Int
public var kvScheme: String?
public var prefill: PrefillParameters

// KVCache requirements
var offset: Int { get }
var maxSize: Int? { get }
var evictedTokenCount: Int { get }
var state: [MLXArray] { get set }
func copy() -> any KVCache
func finalize()

public func withPreparedCache<Result>(
    _ cache: [any KVCache],
    lengths: [Int]?,
    _ body: () throws -> Result
) rethrows -> Result

// KVCacheStatus
public init(
    cache: [KVCache],
    configuration: KVCacheConfiguration? = nil,
    phase: Phase = .realized,
    processedTokenCount: Int? = nil
)
public var memoryBytes: Int
public var attentionMaxSizes: [Int?]
```

`maxTokens` bounds generated output, `maxKVSize`/typed capacity bounds retained attention history, and the model's usable context is a separate checkpoint qualification. Cache windowing is not a context-limit stop reason. Do not silently rotate context when an experiment requires identical full history. Enforce an application prompt-plus-generation limit from recorded checkpoint metadata/qualification; there is no universal public context-limit property on `LanguageModel` or `ModelContext` established here.

`newCache` rejects invalid capacity requests. `cacheStatus(parameters:)` is the authoritative planned status, including topology and capacity disposition; inspect it before running. Typed `kvCache` configuration must not be combined with legacy KV fields. `KVCacheConfiguration.Capacity.init(maxTokens:preservedPrefixTokens:) throws` requires positive capacity and a nonnegative preserved prefix smaller than capacity. Record the resolved status, not only the requested number.

Initial exact experiments should use full-precision caches, no rewinds, and no dynamic KV quantization. Direct model forwards do not automatically execute the iterator's dynamic cache-plan lifecycle, so merely setting a compression field does not establish equivalent quantization behavior. Introducing compression requires a separately qualified first-party policy or the upstream managed iterator.

For a full-history run, provision/qualify at least P + G positions conservatively, and reject or explicitly report any eviction. The exact completed direct-loop cache has P + K - 1 processed positions when K > 0; attention-cache allocation may round above retained positions. The approximate dense KV payload is 2 × layers × retained positions × KV heads × head dimension × bytes per element, excluding alignment, temporary attention workspace, logits, weights and allocator pooling. The formula is an estimate, not a hard resident-memory cap.

`KVCacheStatus.memoryBytes` reports allocated cache bytes; `BaseLanguageModel.memory() throws -> ModelMemory` reports model tensor buffers separately. Neither includes every transient or total process allocation. Wired-memory tickets are optional coordination for supported devices/platforms, not a universal total-memory ceiling. Do not alter global memory policy as an incidental step of an experiment.

`PrefillParameters` exposes `stepSize`, `chunking` (`.balanced`, `.remainder`, `.unchunked`), progress and prefix callbacks. Progress reports submission ahead of GPU completion. Full unchunked prefill is documented as a short-length reference; chunking can change floating-point results. Freeze the strategy across paired arms and record it. For direct full-prompt forwarding, these iterator/preparation parameters are not applied implicitly.

## Immutable paired-ledger requirements

The public API supplies model/token behavior; it does not define experiment identity or persistence. The application should create its own append-only completed records, with no mutation after publication:

- An immutable run manifest: package revision, exact model/checkpoint/config/tokenizer identity, qualified runtime family, prompt token IDs and hash, explicit context/candidate/prompt/logit-observation bounds, tokenizer/special-token policy, stop ID resolution, boundary policy, numerical environment, full parameter values, cache policy/status, intervention identity and construction seed.
- Stable pair/sample identity derived from canonical manifest identity plus prompt identity and sample ordinal. Define serialization, hash algorithm and integer encoding; avoid randomized Swift `Hasher` or process-dependent object identities. Arm identity is separate (`base`, a specified edit, a specified random control), so pairing remains visible without colliding records.
- Independent sampling seed derived by a documented domain-separated rule. Use the same sampling seed for paired arms where common initialization is intended; use a distinct seed domain for random-control construction. Arm ordering, scheduling and unrelated samples must not influence either seed.
- Per-arm immutable evidence: start/end status, selected candidate IDs, visible IDs, terminal ID and source, application finish reason, P/G/K counts, submitted/completed forwards, processed positions, bounded logit observations and their stage, decoded rendering, boundary events/ambiguity, cache byte/eviction observations, elapsed timings and any failure.
- Distinguish EOS, unknown token, candidate cap, explicit cancellation, context rejection and error. An application ledger may preserve this richer taxonomy even when an upstream stop reason collapses several cases. Record partial results and incomplete observations explicitly; never publish a cancelled/error arm as a completed pair.

A successful paired comparison requires all requested arms under the same frozen prompt and sampling policy. Different generated continuations remain valid paired outcomes; they do not justify aligning later logits as if their conditioning histories were identical. If comparing distributions at a common context, use a separately specified teacher-forced token history.
