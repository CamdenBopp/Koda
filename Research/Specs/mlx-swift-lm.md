# mlx-swift-lm public integration specification

Reviewed 2026-11-07. Official repository: https://github.com/ml-explore/mlx-swift-lm . Pinned revision: **4ab267996c83a1ae60789850cddfe646043cc36d**. Checkout stayed at `/tmp/koda-research/mlx-swift-lm`, outside Koda. This analyst inspected only this repository's documentation, manifest, license and public declarations. No dependency source, Heretic, weights, build, or model download was inspected/run. The coordinating/implementing agent should consume this specification only, not the checkout. This is information separation, not a legal clean-room claim.

## Dependency decision

The pinned manifest requires Swift tools 6.2, macOS 14 or later, and `mlx-swift` **>=0.33.0,<0.34.0**. Pin Koda's MLX dependency to **exact 0.33.0** to satisfy that range; independent MLX review must establish its revision/license/API. Pin mlx-swift-lm to the full revision above, not `main`. Swift 6.4/Xcode 27.1 exceed the declared toolchain minimum, but compatibility has not been compiled here.

For text-model inference select products **MLXLLM** and **MLXLMCommon**. Import MLX/MLXNN separately from the MLX dependency for array/module APIs. Other available products are MLXVLM, MLXEmbedders, MLXRerankers, MLXHuggingFace, MLXFoundationModels, MLXGuidedGeneration, BenchmarkHelpers, IntegrationTestHelpers, and MLXScriptedLM. Koda does not need these for a local text-model adapter, except optional MLXHuggingFace tokenizer convenience.

At this revision tokenization/downloading is deliberately decoupled. A local model requires a `TokenizerLoader`; a `Downloader` is unnecessary. The package's own README documents optional integration dependencies `swift-huggingface` >=0.9.0 (product HuggingFace) and `swift-transformers` >=1.3.0 (product Tokenizers), plus MLXHuggingFace. Those dependencies were not reviewed here. MLXHuggingFace also brings a swift-syntax macro dependency, whose manifest range is 602.0.0..<604.0.0. Avoid macros in Koda core; put any bridge in the model adapter target. Local-only direct protocol adaptation is supported.

The optional FoundationModelsIntegration package trait defaults on. It gates the Apple FoundationModels bridge, whose public surface requires OS 27. It is unnecessary for ordinary MLXLLM/MLXLMCommon use; consider disabling package default traits if the application does not need that bridge. Do not equate this optional bridge with Apple Evaluations.

## Small smoke model

The smallest **quantized text model explicitly identified in the reviewed supported-model documentation** is in the 1B class: **`mlx-community/Llama-3.2-1B-Instruct-4bit`**, public preset `LLMRegistry.llama3_2_1B_4bit`. Another documented 1B option is `mlx-community/gemma-3-1b-it-qat-4bit`. This is not a claim that no smaller model exists. No external model source/card was inspected, so current download availability, access requirements, exact download bytes, weight license, and model revision remain unverified. Obtain and pin model metadata/license separately before a download or distribution. A 16GB Mac is plausibly suitable for a small 4-bit model, but measure actual weight/workspace/KV use rather than promising a limit from parameter count.

## Local loading and ownership

`LLMModelFactory.shared` is the text-only factory. Its `ContextType` is ModelContext and `ContainerType` is ModelContainer. Relevant public signatures (API declarations, not implementation excerpts):

```swift
func load(from directory: URL, using tokenizerLoader: any TokenizerLoader,
          progress: LoadProgressHandlers = .init())
    async throws -> sending ModelContext
func loadContainer(from directory: URL, using tokenizerLoader: any TokenizerLoader,
                   progress: LoadProgressHandlers = .init())
    async throws -> ModelContainer
```

Both are inherited factory conveniences. Equivalent top-level `loadModel(from:using:progress:)` and `loadModelContainer(from:using:progress:)` exist, but use LLMModelFactory explicitly to select the text model family.

The supplied local directory must contain supported model configuration and MLX weights, plus tokenizer assets for the selected loader. The documentation identifies `config.json`, `.safetensors` weights, `tokenizer.json`, `tokenizer_config.json`, and optional `generation_config.json`. Do not pass an arbitrary PyTorch-only directory and assume conversion happens.

```swift
public protocol TokenizerLoader: Sendable {
    func load(from directory: URL) async throws -> any Tokenizer
}
```

The convenience macro's public signature is `huggingFaceTokenizerLoader() -> MLXLMCommon.TokenizerLoader`; caller imports MLXHuggingFace and Tokenizers. This macro is an optional bridge, not a tokenizer shipped in the core package.

ModelContext has public mutable `configuration: ModelConfiguration`, `model: any LanguageModel`, `processor: any UserInputProcessor`, and `tokenizer: Tokenizer`. `ModelContainer` provides exclusive access to them:

```swift
public init(context: consuming ModelContext)
public func perform<R: Sendable>(
    _ action: @Sendable (ModelContext) async throws -> sending R
) async rethrows -> sending R
public func update(_ action: @Sendable (inout ModelContext) -> Void) async
public func prepare(input: consuming sending UserInput) async throws -> sending LMInput
public func encode(_ text: String) async -> [Int]
public func decode(tokenIds: [Int]) async -> String
public func memory() async throws -> ModelMemory
public func cacheStatus(parameters: GenerateParameters? = nil) async throws -> KVCacheStatus
```

Use `perform` for inference, parameter edits and other operations that can throw; the model reference is a class-backed Module even though the context parameter is a value. `update` changes the context bundle itself and its closure is nonthrowing. Keep MLXArray and mutable model/cache objects inside one exclusive closure/isolation domain; return evaluated Swift scalar/array values. Never retain a raw model reference for concurrent access outside the container.

## Tokenization and logits

Tokenizer is a Sendable protocol. Exact core public requirements:

```swift
func encode(text: String, addSpecialTokens: Bool) -> [Int]
func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String
func convertTokenToId(_ token: String) -> Int?
func convertIdToToken(_ id: Int) -> String?
func applyChatTemplate(messages: [[String: any Sendable]],
                       tools: [[String: any Sendable]]?,
                       additionalContext: [String: any Sendable]?) throws -> [Int]
```

Convenience `encode(text:)`, `decode(tokenIds:)`, and `applyChatTemplate(messages:)` exist. For experiments record whether text is raw or chat-templated, the exact token IDs and special-token policy. ChatSession adds conversation/cache behavior; raw scoring should use explicit token IDs and fresh model state.

LanguageModel inherits BaseLanguageModel, which inherits **MLXNN.Module**. It has these public requirements:

```swift
func prepare() throws
func prepare(_ input: LMInput, cache: [KVCache], state: LMOutput.State?,
             prefill: PrefillParameters) throws -> PrepareResult
func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?,
                    state: LMOutput.State?) -> LMOutput
func nextTokenLogits(_ input: LMInput.Text, cache: [KVCache]?,
                     state: LMOutput.State?) -> LMOutput
func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray
func newCache(parameters: GenerateParameters?) throws -> [KVCache]
func cacheStatus(parameters: GenerateParameters?) throws -> KVCacheStatus
```

`LMInput.Text.init(tokens: MLXArray, mask: MLXArray? = nil)` and `LMInput.init(tokens: MLXArray, mask: MLXArray? = nil)` are public. `LMOutput.logits: MLXArray` and `.state: LMOutput.State?` are public. `PrepareResult` is `.tokens(LMInput.Text)` or `.logits(LMOutput)`.

**Use the regular callAsFunction for teacher forcing.** The documented contract permits nextTokenLogits to omit all earlier logit rows; it is unsuitable for full-sequence likelihood or multi-position verification. Teacher forcing is independently defined as logits from prefix tokens x[0..<n-1], paired with targets x[1..<n]. Verify actual rank and position/vocabulary dimensions on the first runtime call. Treat output as logits requiring log-softmax, despite an imprecise public property comment that describes probabilities.

Original integration pseudocode, derived from the public contracts only:

```swift
let container = try await LLMModelFactory.shared.loadContainer(
    from: localDirectory, using: tokenizerLoader)
let flattenedLogits: [Float] = await container.perform { context in
    let ids = context.tokenizer.encode(text: text, addSpecialTokens: true)
    // Production code rejects fewer than two tokens before scoring.
    let prefix = MLXArray(Array(ids.dropLast())).expandedDimensions(axis: 0)
    let output = context.model(LMInput.Text(tokens: prefix), cache: nil, state: nil)
    eval(output.logits)
    return output.logits.asArray(Float.self)
}
```

For production, reduce to target log-likelihoods/KL/top tokens inside the closure instead of exporting every vocabulary logit. Bound token length initially; full sequence logits consume sequence × vocabulary × element width, in addition to model/workspace memory. If scoring chunks with a cache, use newCache, carry output.state, and preserve absolute token alignment. A baseline and edited run must start from independent fresh caches.

## Generation

Container convenience:

```swift
public func generate(input: consuming sending LMInput,
    parameters: GenerateParameters, wiredMemoryTicket: WiredMemoryTicket? = nil,
    tools: [[String: any Sendable]]? = nil)
    async throws -> AsyncStream<Generation>
```

Prepare `UserInput(prompt: text)` via container.prepare, then generate. Public mutable GenerateParameters fields include maxTokens, maxKVSize, temperature, seed, prefill, kvBits, kvGroupSize and quantizedKVStart. Start with a short maxTokens and greedy temperature 0 for smoke tests. `Generation` includes chunk, reasoning, toolCall, rejectedToolCall, info and steering; make switches exhaustive for this pinned version.

For deterministic early-stop cleanup, the public top-level API is:

```swift
public func generateTokensTask(
    input: LMInput, cache: [KVCache]? = nil, state: LMOutput.State? = nil,
    parameters: GenerateParameters, context: ModelContext,
    includeStopToken: Bool = false, components: GenerationComponents = .init(),
    wiredMemoryTicket: WiredMemoryTicket? = nil
) throws -> (AsyncStream<TokenGeneration>, Task<Void, Never>)
```

Use it while retaining exclusive model ownership through the whole stream/task lifecycle. Await the task after early termination. A returned stream alone must not be used to release model exclusivity while inference continues.

## Cache and edits

KVCache publicly exposes offset, ropeOffset, maxSize, evictedTokenCount, state and metaState. Important methods are `copy() -> any KVCache`, `update(keys:values:) -> (MLXArray, MLXArray)`, `trim(_ n: Int) -> Int`, `isTrimmable(after positions: Int) -> Bool`, `prepare(lengths: [Int]?)`, `prepare(lengths: MLXArray?)`, and `finalize()`. `maxTrimCount` and `isTrimmable` govern rewinds. `copy` is documented as an independent deep copy. Cache trimability does not make it valid across weight edits. Create fresh caches after interventions and after restoration; cached activations correspond to the weights that produced them.

`model.prepare()` is the documented lifecycle operation after checkpoint/adapter topology updates, before inference. It may rebuild derived state and storage-sharing views. Invoke it after module/parameter topology changes, inside exclusive model access, and validate restoration with a fresh run.

## Residual capture/intervention feasibility

There is **no architecture-independent residual observer, residual setter, or hook protocol** in the reviewed LanguageModel public surface. Public concrete model classes exist, but they are `public`, not `open`; external subclass overrides are not an offered integration route. Do not derive Koda model internals from upstream implementation.

Because LanguageModel is a Module, generic parameter traversal/replacement is a possible route whose exact APIs belong to MLXNN, not this repository. This report does not certify `Module.parameters`, `Module.update(modules:)`, Linear/QuantizedLinear initializers or override signatures; obtain them from the isolated MLX specification. The lm documentation confirms module replacement is a supported operation in principle (adapter loading replaces linear modules), but that does not guarantee a particular child accepts an arbitrary wrapper type.

A floating tensor discovered by traversal **does not establish that it writes a residual stream**. It may be an embedding, normalization scale, quantization scale/bias, or unrelated projection. Packed quantized projection weights are not ordinary floating weight matrices; editing floating quantization scales is not equivalent to a residual rank-one intervention. Do not claim semantic layer selection from dtype or shape alone.

Conditional path if independent public MLX review confirms subclassable linear modules and typed replacement: install a custom Koda-owned linear subclass that retains/delegates to the original module; observe or project its output; restore the exact original module object afterward. The wrapper output can represent a selected residual **contribution**, not the complete post-addition residual stream. Last-token capture must use known unpadded token position and distinguish prefill from decode calls. Capturing/projecting the final real-token row of a linear output is meaningful only after independently establishing that projection's role and output shape. Full residual capture requires an independently implemented model boundary or an explicit future upstream public hook. Until those conditions are met, the safe real-model slice is local load + exact tokens + logits/teacher-forced scoring + bounded generation.

## License and provenance

The pinned repository root LICENSE is **MIT**, copyright (c) 2024 ml-explore. Preserve that copyright and permission notice with distributed copies/substantial portions. Actual notice text follows for dependency notices:

> MIT License
>
> Copyright (c) 2024 ml-explore
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.

ACKNOWLEDGMENTS lists individual model contributors; it does not replace LICENSE. The manifest exposes optional guided-generation targets with vendored C++ components; these were not reviewed or selected here. Separate license/notices review is required if adding those products. Dependencies and downloaded weights have their own licenses; the root MIT license does not license every model or dependency. This research does not imply Koda copied/adapted implementation source.

Pinned evidence: [manifest](https://github.com/ml-explore/mlx-swift-lm/blob/4ab267996c83a1ae60789850cddfe646043cc36d/Package.swift), [license](https://github.com/ml-explore/mlx-swift-lm/blob/4ab267996c83a1ae60789850cddfe646043cc36d/LICENSE), [using](https://github.com/ml-explore/mlx-swift-lm/blob/4ab267996c83a1ae60789850cddfe646043cc36d/Libraries/MLXLMCommon/Documentation.docc/using.md), [supported-model documentation](https://github.com/ml-explore/mlx-swift-lm/blob/4ab267996c83a1ae60789850cddfe646043cc36d/skills/mlx-swift-lm/references/supported-models.md), and public declarations in LanguageModel.swift, ModelFactory.swift, ModelContainer.swift, Tokenizer.swift, TokenizerLoader.swift, KVCache.swift, Evaluate.swift and MLXHuggingFace/Macros.swift at the same revision.

## Pre-forward token-ID validation addendum (2026-11-08)

At the same pinned revision, **neither BaseLanguageModel, LanguageModel, ModelContext nor their default public extensions expose a generic vocabularySize/vocabSize numeric property**. LLMModel's own public requirements do not add one. ModelContext exposes `model: any LanguageModel`, so `context.model.vocabularySize` is not an API available through that existential.

Some concrete model public interfaces do expose an immutable value, including:

```swift
// On MLXLLM.LlamaModel:
public let vocabularySize: Int
// On MLXLLM.Qwen2Model:
public let vocabularySize: Int
// On MLXLLM.Qwen3Model:
public let vocabularySize: Int
```

These are concrete-type properties, not default protocol-extension implementations. For a deliberately architecture-limited adapter, downcast the loaded model to its supported concrete public type, read vocabularySize under exclusive model access, and reject unsupported types before running any token-dependent model operation. Validate every restored token with `0 <= id && id < vocabularySize`; reject a nonpositive bound as well. Do this before model.prepare(input:cache:state:prefill:) or any forward/prefill call, since preparation may evaluate tokens. Do not attempt to learn the vocabulary limit by forwarding an unvalidated saved sequence. Tokenizer round trips alone do not establish the embedding's valid index range.

Pinned declarations: LanguageModel.swift (BaseLanguageModel line 8; LanguageModel line 336 and extensions); ModelFactory.swift (ModelContext line 76); Models/Llama.swift (LlamaModel line 153, property line 155); Models/Qwen2.swift (Qwen2Model line 167, property line 168); Models/Qwen3.swift (property line 167). No upstream implementation is incorporated by this addendum.
