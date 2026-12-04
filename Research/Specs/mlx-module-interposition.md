# MLX Swift public module interposition contract

Inspected only ml-explore/mlx-swift at `5f117a2e7ee1ce92f8dcc1520bc07535c43846f9`, the same pin as the primary report. Public signatures below are interface facts, not copied implementations. No other repository or model source was inspected. No illustrative usage was compiled. This is informational isolation, not a legal clean-room guarantee.

## Verified public interfaces

[Module interface](https://github.com/ml-explore/mlx-swift/blob/5f117a2e7ee1ce92f8dcc1520bc07535c43846f9/Source/MLXNN/Module.swift):

- `public typealias ModuleChildren = NestedDictionary<String, Module>`
- `open func children() -> ModuleChildren`
- `open func leafModules() -> ModuleChildren`
- `open func namedModules() -> [(String, Module)]` — includes the receiver as well as descendants.
- `public func update(modules: ModuleChildren) -> Self` — discards its result if desired; convenience form does not verify replacements.
- `open func update(modules: ModuleChildren, verify: VerifyUpdate, path: [String] = [], modulePath: [String] = []) throws -> Self`

`VerifyUpdate` is `Module.VerifyUpdate`; public options include `noUnusedKeys`, `allModelKeysSet`, `shapeMismatch`, `all`, and `none`. Parameter-shape options should not be presumed to validate every semantic property of a replacement module. Use a narrowly scoped module replacement and test the actual error behavior.

The documented replacement preconditions are critical: the destination must have `@ModuleInfo`, and the replacement must be assignable to its declared Swift property type. A `Linear` subclass can replace a property declared `Linear`; a `QuantizedLinear` subclass can replace a property declared `QuantizedLinear` or `Linear`. A generic `Module` wrapper cannot replace a property declared `Linear` merely because it has a callable method. Arbitrary stored properties discovered by traversal are not thereby replaceable. Do not directly reassign a previously initialized `@ModuleInfo` wrapped property: the supported operation is `update(modules:)`.

`ModuleInfo<T>` is a public generic property wrapper with `public init(wrappedValue defaultValue: T, key: String? = nil)` and `public init(key: String? = nil)`. A custom serialized key can differ from a Swift property name.

[Nested container interface](https://github.com/ml-explore/mlx-swift/blob/5f117a2e7ee1ce92f8dcc1520bc07535c43846f9/Source/MLX/Nested.swift): `NestedDictionary<Key: Hashable, Element>` has `init()`, `init(values: [Key: NestedItem<Key, Element>])`, and `init(item: NestedItem<Key, Element>)`. The item form requires a dictionary item. `NestedItem<Key, Element>` exposes `.none`, `.value(Element)`, `.array([NestedItem<Key, Element>])`, and `.dictionary([Key: NestedItem<Key, Element>])`. Public `flattened(prefix: String? = nil) -> [(String, Element)]` and static `unflattened(_ flat: [String: Element]) -> Self where Key == String` allow conversion between named and nested representations; there is also a collection-of-pairs overload.

**Original illustrative usage.** For a known direct child whose registered name is `projection`, construct `ModuleChildren(values: ["projection": .value(replacement)])`, then call the throwing `model.update(modules: replacements, verify: .noUnusedKeys)`. For a discovered nested name, explicitly type the dictionary `[String: Module]`, place the subclass instance at that name, and call `ModuleChildren.unflattened(dictionary)` before updating. This avoids Swift generic invariance accidentally inferring a dictionary of the concrete subclass. Retain the old module/path for restoration. Obtain names from `namedModules()` or `leafModules().flattened()` rather than manufacturing a model-specific path. Validate array-index path behavior against the chosen model adapter before use.

## Verified subclassing surface

[Linear](https://github.com/ml-explore/mlx-swift/blob/5f117a2e7ee1ce92f8dcc1520bc07535c43846f9/Source/MLXNN/Linear.swift) is `open class Linear: Module, UnaryLayer, Quantizable`, with public mutable `weight: MLXArray` and `bias: MLXArray?`, `public init(weight: MLXArray, bias: MLXArray? = nil)`, and `open func callAsFunction(_ x: MLXArray) -> MLXArray`.

[QuantizedLinear](https://github.com/ml-explore/mlx-swift/blob/5f117a2e7ee1ce92f8dcc1520bc07535c43846f9/Source/MLXNN/Quantized.swift) is `open class QuantizedLinear: Linear, Quantized`, with `open override func callAsFunction(_ x: MLXArray) -> MLXArray`. Public read-only configuration is `groupSize: Int`, `bits: Int`, `mode: QuantizationMode`; public readable quantization tensors are `scales: MLXArray`, `biases: MLXArray?`, `globalScale: MLXArray?`. It inherits readable weight/bias. The designated direct-array initializer is:

`public init(weight: MLXArray, bias: MLXArray? = nil, scales: MLXArray, biases: MLXArray?, groupSize: Int, bits: Int, mode: QuantizationMode = .affine, globalScale: MLXArray? = nil)`

This initializer is expressly documented for subclasses. Its weight is the packed quantized weight. In contrast, `init(weight:bias:groupSize:bits:mode:globalScale:)` without `scales` accepts nonquantized weights and performs quantization. Do not pass packed storage to that latter initializer.

**Independent design recommendation.** Implement one Koda subclass of Linear and one of QuantizedLinear. Each override first calls `super.callAsFunction(x)`, then applies Koda's capture/intervention to the returned tensor. Initialize the dense wrapper with the original weight/bias; initialize the quantized wrapper with the complete original packed weight, bias, scales, biases, group size, bits, mode, and globalScale through the direct-array initializer. This preserves public callable behavior without reimplementing quantized multiplication. Check QuantizedLinear before Linear during type dispatch, because QuantizedLinear is a Linear subclass. Explicitly preserve/evaluate training and freezing state as required by the adapter; direct-array initialization alone does not establish an equivalent training state.

Do not register an original layer as a nested child of its own replacement without deciding how duplicated parameters and traversal names should behave. Copies of MLXArray references are not an isolated weight-edit transaction. Scope this wrapper to inference observation/intervention; use a separate candidate model for persistent weight edits. Capture closures/state should remain application-owned, and concurrency must be serialized or explicitly managed.

## What this can and cannot establish

**Verified capability:** Swift access control permits external subclasses and overrides, and ModuleInfo-based assignable replacements are supported. Therefore a typed projection property can be interposed using public APIs when those preconditions hold.

**Inference requiring runtime verification:** virtual calls through a model's registered projection property should reach the replacement override when the property is used normally. This was not tested on an upstream language model. A model may retain a different reference, inline a computation, use compiled state, or lack ModuleInfo at the chosen location. No generic traversal proves the forward path uses a particular module.

A projection output is generally a residual-stream contribution. Capturing it does not capture the complete post-add residual. Applying P to that contribution gives residual `r + Pp`, whereas projecting the complete residual gives `P(r+p)`. They differ by `(I−P)r`. The UI and dataset must name the observed site precisely. A true post-residual capture requires a model adapter with that explicit site; no general post-add interception API was established here.

“Last token” also needs an adapter contract. For a confirmed [batch,time,hidden] output, select the last valid prompt position per batch, excluding padding; during cached generation, time may equal one and represents the current step. A rank-two output can have different semantics. Reject unknown layouts. A CPU export per layer/token synchronizes evaluation and may severely slow generation. Existing compiled functions must be rebuilt or correctly bind replaced modules; do not assume module replacement changes a previously traced graph.

## Minimal projection, CPU conversion, and memory surface

Independent math: for finite nonzero direction d, normalize u=d/||d||₂. For the selected activation vector v, compute `v′ = v − αu(uᵀv)`; α=0 is identity and α=1 removes the direction. With [batch,time,hidden] tensors, use a last-position mask if only selected positions are to change. Broadcasting a direction across every position changes the intervention's scope. Select direction dimension from the observed output, not the layer's packed storage shape.

Public MLX interfaces sufficient for this calculation include MLXArray arithmetic, `sum`, `sqrt`, `matmul`, indexing, and `asType`. A simple independent Swift CPU oracle computes dot products and normalization using Double accumulators, compares against the MLX result with dtype-appropriate tolerance, and rejects nonfinite/zero norms.

The exact generic CPU extraction signature is `public func asArray<T: HasDType>(_ type: T.Type) -> [T]`. `tensor.asArray(Float.self)` yields a flattened contiguous Swift array, converts dtype if needed, and evaluates the tensor. Retain shape separately. The generic construction signature is `public convenience init<T: HasDType>(_ value: [T], _ shape: (some Collection<Int>)? = [Int]?.none)`; original usage is `MLXArray(floatValues, [batch, time, hidden])` after checking the shape product equals the value count. Use `[Float]` explicitly to select float32 rather than inferred integer arrays.

Memory APIs at this pin: `Memory.activeMemory`, `Memory.cacheMemory`, `Memory.peakMemory`, `Memory.snapshot() -> Memory.Snapshot`, mutable `Memory.cacheLimit` and `Memory.memoryLimit`, `Memory.clearCache()`, and `Memory.bufferSize(_ arrays: some Collection<MLXArray>) -> Int`. Snapshot has activeMemory/cacheMemory/peakMemory and `delta(_ other: Snapshot) -> Snapshot`. `GPU.maxRecommendedWorkingSetBytes() -> Int?` supplies a recommended budget. Memory statistics do not include all Swift arrays copied by asArray; account for capture buffers separately. MLXArray.nbytes is logical size, not proof of unique allocation. Materialize before measuring actual results and use `materialized()` when an immutable Sendable tensor must cross actors.

## Required small validations

1. In an independently authored toy Module, replace an @ModuleInfo Linear property with a counting subclass; prove the override is invoked and disabled intervention preserves output.
2. Repeat with a quantized direct-array subclass; baseline and wrapped outputs should agree before intervention without dequantization/requantization.
3. Replace a nested array child using its discovered flattened path; verify untouched children retain behavior and restoring the original recovers baseline.
4. Distinguish contribution projection from full residual projection using a toy skip connection and analytic vectors.
5. Validate time=1 cached-generation and padded multi-batch last-valid-token selection.
6. Verify eager/compiled replacement behavior and cancellation-safe restoration; these are untested here.

## Attribution artifact

The following unmodified license/acknowledgment files were copied from this exact checkout into `~/Koda/ThirdPartyNotices/MLX-Swift/`: root `LICENSE`, root `ACKNOWLEDGMENTS.md`, `metal-cpp-LICENSE.txt`, `nlohmann-json-LICENSE.MIT`, and `fmt-LICENSE`. No source files were copied. These notices document the inspected package and do not complete the uninspected backend/submodule/transitive dependency audit described in the primary report.

## Release compatibility addendum

Git tag/history metadata checked 2026-11-07 identifies `0.33.0` as commit `7ede4fd6d05f63305c1c0ebf4f8c1909a637c574`, dated 2026-10-27. The reviewed `5f117a2` commit is not that release: it is three commits later. For a dependency constrained to `>=0.33.0, <0.34.0`, prefer the exact `0.33.0` release requirement and lock its resolved commit. No resolver/build test was run, and a revision override should not be assumed compatible with another package's version requirement.

Metadata-only comparison establishes that Module, Linear, QuantizedLinear, nested container, MLXArray initialization/conversion, Memory, root LICENSE/ACKNOWLEDGMENTS, and metal-cpp license files are byte-identical between `0.33.0` and the reviewed commit. Consequently the exact interposition signatures and notice copies in this supplement apply to that tag. This does not establish complete package equivalence: manifest, indexing, operations, and compilation files differ, among others. In particular, the default JACCL trait description in the primary report applies to the reviewed newer commit and must not be assumed present in `0.33.0`.

The copied metal-cpp license SHA-256 is `f4e92c7fe2aa066e294c0da9d08683dc9fb741ee6e6debbfad99a0c96e07c1f2`, matching the inspected upstream file. No source from any other repository was accessed during this metadata check.

## Dense edit checkpoint interface addendum

Verified public safetensors IO signatures (IO file is also identical at `0.33.0`):

- `public func save(arrays: [String: MLXArray], metadata: [String: String] = [:], url: URL, stream: StreamOrDevice = .default) throws`
- `public func loadArrays(url: URL, stream: StreamOrDevice = .cpu) throws -> [String: MLXArray]`
- `public func loadArraysAndMetadata(url: URL, stream: StreamOrDevice = .cpu) throws -> ([String: MLXArray], [String: String])`

These URL overloads require file URLs and `.safetensors` filenames. The dictionaries carry application-chosen patch tensor names; a patch is not automatically a full pretrained checkpoint.

`open func parameters() -> ModuleParameters`, where `ModuleParameters = NestedDictionary<String, MLXArray>`. Call `parameters().flattened()` for `[(String, MLXArray)]`; obtain all flattened names with `.map { $0.0 }`. `NestedDictionary.keys` is public but contains only the current dictionary level. Construct a flat dictionary with `Dictionary(uniqueKeysWithValues: parameters().flattened())` when names are unique.

`public func transposed(axes: some Collection<Int>, stream: StreamOrDevice = .default) -> MLXArray` is the MLXArray member with explicit axes. Its `transposed(stream:)` overload reverses all axes; `.T` covers that default. For a 2D matrix, `[1,0]` explicitly swaps input/output dimensions. Do not apply default axis reversal to a batched tensor when only its matrix axes should transpose.

`public func matmul(_ a: MLXArray, _ b: MLXArray, stream: StreamOrDevice = .default) -> MLXArray` multiplies the last two dimensions and broadcasts preceding batch dimensions. A vector left operand is promoted by prepending a singleton axis; a vector right operand is promoted by appending one; the associated singleton output axes are removed. To make output-space projection unambiguous for W=[out,in], form `col = u.reshaped([out,1])` and `row = u.reshaped([1,out])`, then compute `W - matmul(col, matmul(row, W))`. If present, the bias becomes `b - u * sum(u * b)`. This is original mathematical usage; u must already be normalized, have length out, and use the chosen work precision.

Save edited tensors under explicit patch keys using `save(arrays:metadata:url:)`, reload using `loadArrays(url:)`, validate required keys/shapes/dtypes, construct `Linear(weight: editedWeight, bias: editedBias)`, and replace the selected registered child using typed `ModuleChildren` plus throwing `update(modules:verify:)`. The destination must permit a dense Linear. A property declared QuantizedLinear cannot receive a plain Linear. Preserve original candidate isolation, provenance, dtype/cast policy, and bias handling; replacing modules does not make a patch file into a standalone model.

## Conditional selection public API — 2026-11-08

The same isolated MLX analyst checked the public signature at pinned `0.33.0` (`7ede4fd6d05f63305c1c0ebf4f8c1909a637c574`): `public func which(_ condition: MLXArray, _ a: some ScalarOrArray, _ b: some ScalarOrArray, stream: StreamOrDevice = .default) -> MLXArray`. Nonzero/true selects `a`, otherwise `b`. A Bool `[1,time,1]` condition broadcasts against `[batch,time,width]` branches. Cast replacement values to the original branch dtype explicitly. This API selects values without arithmetic masking; the public docs do not promise preservation of particular NaN payloads or signed zero, so any bit-level claims require backend/device tests. Both branches may evaluate. No upstream implementation was provided to the coordinator.
