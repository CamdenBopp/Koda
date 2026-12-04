# MLX Swift Jacobian public API contract

Repository: `https://github.com/ml-explore/mlx-swift`  
Required revision: `7ede4fd6d05f63305c1c0ebf4f8c1909a637c574` (requested version label: 0.33.0).  
Inspected checkout: `/Users/camden/Library/Caches/KodaBuildSources/checkouts/mlx-swift`; `git rev-parse HEAD` matched the required revision and `git status --porcelain` was empty.  
Analysis date: 2026-11-09.

Scope: public Swift declarations, public documentation, and observable expectations in this repository's tests. No other repository or Koda implementation was inspected. This note contains independently derived usage and mathematics, not implementation translations. No runtime experiment or build was performed for this note.

## Callable differentiation API

Import `MLX`. These are the exact public declarations, with bodies omitted:

```swift
public func vjp(
    _ f: @escaping ([MLXArray]) -> [MLXArray],
    primals: some Collection<MLXArray>,
    cotangents: some Collection<MLXArray>
) -> ([MLXArray], [MLXArray])

public func jvp(
    _ f: @escaping ([MLXArray]) -> [MLXArray],
    primals: some Collection<MLXArray>,
    tangents: some Collection<MLXArray>
) -> ([MLXArray], [MLXArray])

public func grad(
    _ f: @escaping (MLXArray) -> MLXArray
) -> (MLXArray) -> MLXArray

public func valueAndGrad(
    _ f: @escaping ([MLXArray]) -> [MLXArray],
    argumentNumbers: some Collection<Int> = [0]
) -> ([MLXArray]) -> ([MLXArray], [MLXArray])
```

Sources: [VJP/JVP declarations and contract](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLX/Transforms.swift#L6), [grad/valueAndGrad declarations](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLX/Transforms%2BGrad.swift#L6).

For `vjp`, tuple element 0 contains `f(primals)` and tuple element 1 contains the input cotangents, one per primal. If the concatenated input is x and output is y, element 1 represents Jᵀc in column-vector notation, equivalently cᵀJ as a row. Its arrays have the primal shapes. Cotangents must match the number, shapes, and dtypes of the outputs. **The VJP return-shape prose in `Transforms.swift` incorrectly says outputs; do not copy that statement into application assumptions.** The repository's broadcast VJP test takes a one-element primal, returns a two-element output, and expects a scalar VJP (12 or 8), directly demonstrating input-shaped VJPs. [Observable VJP tests](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Tests/MLXTests/EvalInTransformsTests.swift#L149).

For `jvp`, tangents match the primals, and tuple element 1 contains Jv with the output shapes. This is a directional derivative; it does not provide reverse-mode rows. The public VJP call does not return a reusable pullback closure. Do not assume a forward trace is automatically reused across calls with different cotangents.

Minimal independently authored invocation syntax, with `F` and `seed` supplied by the caller:

```swift
let delta = MLXArray.zeros([1, tokenCount, width], dtype: .float32)
let (outputs, inputCotangents) = vjp(
    { inputs in [F(inputs[0])] },
    primals: [delta],
    cotangents: [seed]
)
let derivative = inputCotangents[0]
eval(derivative)
```

`F` here means a graph-building function returning the desired `[1,T,d]` residual, not token IDs or logits. `seed` must be `[1,T,d]` and have that residual's actual dtype. [Float32 zero factory](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLX/Factory.swift#L34).

## Constant weights and connected observer captures

The callable accepts an ordinary escaping Swift closure, without a `@Sendable` requirement. A captured model, constant weights, token IDs, and mask arrays need not be differentiation arguments. With only `delta` in `primals`, the requested derivative is with respect to `delta`. Constants can affect that derivative numerically without becoming returned differentiation targets. There is no need to use the module-parameter `valueAndGrad(model:...)` API for this job. A `stopGradient` on weights is unnecessary when those weights are independent of `delta`; a `stopGradient` on the connected residual would destroy the requested derivative. Public utility: `public func stopGradient(_ array: MLXArray, stream: StreamOrDevice = .default) -> MLXArray`. [Declaration](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLX/Ops.swift#L3189).

An observer can assign an intermediate `MLXArray` to a local captured slot during the forward closure, and the closure can return that same connected array. Assignment of a Swift reference does not itself copy data through the host or insert a graph-detaching operation. Likewise, addition of two connected captures produces a connected result. This is an inference from ordinary closure and lazy-array composition, **not an observer API guarantee or an executed regression**. Correctness requires all of the following:

- The slot is reset for each forward invocation and assigned in that invocation before it is read. Missing or stale captures must fail locally rather than silently returning an earlier graph.
- The returned graph actually depends on the transformed argument received as `inputs[0]`, including the perturbation addition. Building a separate perturbation graph outside the closure does not substitute for using this argument.
- The closure returns the captured value itself, or MLX operations on it. Converting values with `item`/`asArray` and constructing a fresh `MLXArray` from those host values loses the differentiable connection.
- Captures used by an in-progress trace are not concurrently overwritten or mutated. Keep observation, forward execution, and VJP construction on one serial owner.
- Every invocation starts with identical constant state. Mutable caches, random state, changing parameters, or callbacks with persistent effects can change the function being differentiated. Public VJP declarations do not promise a callback invocation count or side-effect replay contract; do not use such a promise.

If a final pre-normalization residual is mathematically the sum of two observed connected arrays, returning that sum is suitable at the MLX level. Whether particular observer locations really denote those two terms is a model-level question outside this note.

`MLXArray` is a class and is mutable; do not mistake a `let` reference for an immutable tensor snapshot. Evaluation documentation explicitly says that using a particular array concurrently is not thread safe, and shared weights should be evaluated on one thread before sharing. Materialized snapshots are a separate API and cannot be created inside a transformation. [Array declaration](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLX/MLXArray.swift#L7), [evaluation thread-safety contract](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLX/Transforms%2BEval.swift#L249).

## Derived estimator, row meaning, and averaging

The caller supplied this estimator definition: `V = {skipFirst, ..., T-2}`; each source position p in V sums targets q in V with q >= p, including self, then source positions and prompts are averaged. This definition is a task input, not a claim made by MLX.

Write F(δ)[0,q,i] for the final residual at target q and output feature i. Define output-feature row i and input-feature column j as:

`A_p[i,j] = Σ(q∈V, q>=p) ∂F(δ)[0,q,i] / ∂δ[0,p,j] evaluated at δ=0`.

For each output feature i, choose cotangent `c_i[0,q,k] = 1(q∈V) · 1(k=i)`. A VJP returns `g_i[0,p,j] = Σ(q∈V) ∂F[0,q,i]/∂δ[0,p,j]`. If the model is exactly causal, every q<p derivative is zero, and this equals A_p[i,j] for p in V. Thus **one shared target-valid mask per output feature is sufficient for this supplied inclusive-self estimator under exact causality**. Select source positions p in V and average them; average per-prompt matrices with the intended prompt weighting afterward.

If the estimator changes to strict future q>p, self must be excluded separately. If target validity differs by source beyond causal masking, the seed must encode that source-specific mask or otherwise preserve enough derivatives to apply it. Causality must be verified for the actual function and state; the VJP API itself supplies no causal guarantee.

Do not sum all output features into one cotangent if individual d×d rows are required: that yields the sum of rows. Conversely, do not form the full `(T*d) × (T*d)` Jacobian merely to reduce it afterward. VJP directly expresses the needed target-position sums.

Orientation: A[i,j] is output-feature i by input-feature j. A column perturbation maps to `A * v`; a row perturbation maps to `v * Aᵀ`. Store the transpose only if the consuming convention requires it. Selecting token-source rows of a VJP is distinct from indexing output-feature rows of this d×d matrix.

## Serial reference and optional row batching

The derived reference plan is one serial VJP per output feature, with immutable weights, deterministic state, fixed prompt, and zero Float32 perturbation. Reduce the required source positions, evaluate the retained row or bounded chunk, then release temporary captures before the next row/chunk. The public API provides no guarantee that d serial calls share a forward pass. Graph size and retained activation memory must therefore be measured for the real model.

Optional public batching declarations:

```swift
public func vmap(
    _ f: @escaping (MLXArray) -> MLXArray,
    inAxes: Int? = 0,
    outAxes: Int? = 0
) -> (MLXArray) -> MLXArray

public func vmap(
    _ f: @escaping ([MLXArray]) -> [MLXArray],
    inAxes: some Sequence<Int?> & Sendable = [0],
    outAxes: some Sequence<Int?> & Sendable = [0]
) -> ([MLXArray]) -> [MLXArray]
```

`vmap` applies its function independently over the specified axis and stacks outputs. A candidate batches B seeds of shape `[B,1,T,d]` over axis 0 while keeping a primal fixed; a per-seed VJP would produce `[B,1,T,d]` input gradients before source reduction. This is a derived candidate, not an executed or model-wide support guarantee. `vmap` plus `grad` composition is tested publicly, but that does not establish that every model primitive, observer side effect, or nested `vmap(vjp)` path is supported. Keep serial VJP as the reference until the exact batched path agrees numerically. [Declarations](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLX/Transforms%2BVmap.swift#L67), [vmap guide](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLX/Documentation.docc/Articles/vmap.md), [grad composition test](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Tests/MLXTests/TransformTests.swift#L425).

No fixed batch-size, memory, or time bound follows from these declarations. A minimum derivative tensor alone has `B*T*d*4` bytes in Float32 before activations and temporaries. Choose B from a measured budget, with B=1 as a baseline; evaluate outside the mapped closure. The final d×d Float32 matrix alone costs `4*d*d` bytes.

## Evaluation, errors, cancellation, and dtype limits

Exact relevant declarations:

```swift
public func eval(_ arrays: MLXArray...)
public func eval(_ arrays: some Collection<MLXArray>)
public func asyncEval(_ arrays: some Collection<MLXArray>)
public func checkedEval(_ values: Any...) throws
public func checkedEval(_ values: some Sequence<Any>) throws
public func withError<R>(_ body: () throws -> R) throws -> R
public func withError<R>(_ body: (ErrorBox) throws -> R) throws -> R
```

MLX operations normally construct a lazy graph; calling `vjp` does not establish that every returned value has completed device computation. `eval` is synchronous at this pin: arrays are computed when it returns. Host reads such as `item`/`asArray` also trigger evaluation. Repeated evaluation of an already computed array is allowed. [Lazy evaluation guide](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLX/Documentation.docc/Articles/lazy-evaluation.md), [public evaluation contract](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLX/Transforms%2BEval.swift#L239).

At this revision, synchronous `eval` of a connected intermediate **inside serial VJP/JVP is explicitly allowed and preserves the backward graph**, with observable tests. `asyncEval` of a traced value is rejected. Evaluation of traced values inside `vmap` or `compile` is rejected; this matters if a serial closure that evaluates or host-reads arrays is subsequently mapped. Creating a `MaterializedArray` inside a transformation traps. Avoid materialization and host data conversion inside the connected forward path even where synchronous reads happen to be legal. [Transform evaluation tests and restrictions](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Tests/MLXTests/EvalInTransformsTests.swift#L11), [materialization contract](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLX/MLXArray.swift#L606).

`vjp`/`jvp` are synchronous, nonthrowing declarations, and their forward closures are nonthrowing. Unsupported derivatives, bad shapes, or dtype errors do not become ordinary Swift errors merely because surrounding application code is `throws`. The public scoped `withError` wrapper converts caught MLX errors to Swift errors, and `checkedEval` provides an evaluation-boundary throwing interface. A failing array should not be reused; public error-handler documentation warns that doing so can cause further errors. Wrap both construction and evaluation as appropriate, check errors before using derived invalid arrays, and keep Swift preconditions/fatal errors distinct from catchable MLX errors. [Error API and caveats](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLX/ErrorHandler.swift#L24).

These differentiation/evaluation declarations expose no cancellation token or interruptible asynchronous operation. A derived application policy is to check task cancellation before each row/chunk and after its synchronous evaluation, and discard unfinished results. This does not promise interruption of an already submitted GPU kernel or synchronous VJP/evaluation. A task cancellation check cannot simply be thrown from the public nonthrowing forward closure.

Float32 differentiation is demonstrated by public VJP/JVP tests using explicit Swift `Float` arrays. Use `.float32` perturbations and Float32 returned residuals/cotangents for a Float32 reference; inspect the actual dtype rather than assuming promotion. `asType(.float32)` is public, but casting only a final output or gradient does not make earlier half-precision arithmetic Float32. Constant quantized/half weights, casts, and fused operations may have their own derivative limitations or precision behavior. Public transform declarations do not promise derivatives for every primitive or all dtypes. An end-to-end forward/backward probe of the actual primitive path is required. [Explicit Float VJP/JVP tests](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Tests/MLXTests/EvalInTransformsTests.swift#L149), [public cast](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLX/MLXArray.swift#L530).

Recommended independently derived acceptance evidence: a tiny affine function with observer capture and known non-square Jacobian to verify tuple meaning/orientation; a JVP/VJP inner-product agreement; and a central finite-difference directional check of the actual deterministic model residual with small Float32 perturbations. The first verifies observer plumbing without model complexity; the last verifies connected model derivatives and precision. These checks have not been run in this analysis.

## Optional inverse, pseudoinverse, and SVD

Available after `import MLX`:

```swift
public func inv(_ array: MLXArray, stream: StreamOrDevice = .default) -> MLXArray
public func pinv(_ array: MLXArray, stream: StreamOrDevice = .default) -> MLXArray
public func svd(_ array: MLXArray, stream: StreamOrDevice = .default)
    -> (MLXArray, MLXArray, MLXArray)

// Within public enum MLXLinalg:
public static func inv(_ array: MLXArray, stream: StreamOrDevice = .default) -> MLXArray
public static func pinv(_ array: MLXArray, stream: StreamOrDevice = .default) -> MLXArray
public static func svd(_ array: MLXArray, stream: StreamOrDevice = .default)
    -> (MLXArray, MLXArray, MLXArray)
public static func svd(_ array: MLXArray, stream: StreamOrDevice = .default) -> MLXArray
```

The tuple SVD overload is marked `@_disfavoredOverload`; explicitly destructure/type it to choose U,S,Vt. The scalar-returning `MLXLinalg.svd` overload returns singular values. SVD documentation specifies `A = U * diag(S) * Vt`, arrays of rank at least two, and application over the final two axes for batched inputs. `inv` requires square matrices; `pinv` is documented as the Moore–Penrose pseudoinverse. The public Swift `pinv` declaration has **no caller-supplied rcond/tolerance parameter**. [Public linalg declarations](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLX/Linalg.swift#L204), [top-level inverse](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLX/Linalg.swift#L728), [top-level pinv](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLX/Linalg.swift#L954).

The repository SVD test explicitly uses a CPU default stream. A conservative derived choice for these small post-fit matrices is `MLXLinalg.svd(matrix, stream: .cpu)` (tuple context), and explicit CPU placement for inverse/pseudoinverse experiments. The Swift declarations do not themselves promise GPU support, conditioning, singular-matrix recovery, derivative availability through these linalg operations, or an application-appropriate cutoff. Do not infer those promises from API existence. [CPU SVD test](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Tests/MLXTests/LinalgTests.swift#L55).

## Addendum: private model Float32 promotion and public layer access

The same revision was rechecked for this addendum. Import `MLX` and `MLXNN`. Exact public declarations, with bodies omitted:

```swift
public typealias ModuleParameters = NestedDictionary<String, MLXArray>

// Members of Module:
open func parameters() -> ModuleParameters
open func mapParameters<Result>(
    map: @escaping (MLXArray) -> Result? = { $0 },
    isLeaf: (Module, String, ModuleItem) -> Bool = Module.isLeafDefault
) -> NestedDictionary<String, Result>

@discardableResult
public func update(parameters: ModuleParameters) -> Self

@discardableResult
open func update(
    parameters: ModuleParameters, verify: VerifyUpdate,
    path: [String] = [], modulePath: [String] = []
) throws -> Self

@discardableResult
open func apply(
    filter: (Module, String, ModuleItem) -> Bool = Module.filterValidParameters,
    map: @escaping (MLXArray) -> MLXArray
) -> Self

public func train(_ mode: Bool = true)

// Members of NestedDictionary<Key, Element>:
public func mapValues<Result>(transform: (Element) throws -> Result) rethrows
    -> NestedDictionary<Key, Result>
public func mapValues<Result>(transform: (String, Element) throws -> Result) rethrows
    -> NestedDictionary<Key, Result>
public func flattened(prefix: String? = nil) -> [(String, Element)]
static public func unflattened(_ flat: some Collection<(String, Element)>) -> Self
    where Key == String
static public func unflattened(_ flat: [String: Element]) -> Self where Key == String
```

`Module.VerifyUpdate` is a public `OptionSet` with `.noUnusedKeys`, `.allModelKeysSet`, `.shapeMismatch`, `.all`, and `.none`. `.all` is appropriate for an update constructed from the complete same model parameter tree; it checks key use, completeness, and shapes, not a desired dtype. The no-verify convenience is explicitly nonthrowing with `.none` validation and can still encounter fatal errors. `mapParameters` maps all valid parameters recursively, whereas `trainableParameters()` omits frozen parameters and therefore is unsuitable for promoting every parameter. `mapValues` retains nested structure; `flattened()` is useful for recording dotted names, shapes, and dtypes. [Module parameter APIs and validation](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLXNN/Module.swift#L368), [apply](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLXNN/Module.swift#L715), [nested mapping](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLX/Nested.swift#L757), [flatten/unflatten](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLX/Nested.swift#L936).

Minimal independently derived promotion syntax for a **known real, dense, privately loaded, mutable** model, after rejecting complex parameters:

```swift
let promoted: ModuleParameters = model.parameters().mapValues { array in
    array.dtype.isFloatingPoint ? array.asType(.float32) : array
}
try checkedEval(promoted)
try model.update(parameters: promoted, verify: .all)
model.train(false)
try checkedEval(model)
```

`model.mapParameters { $0.asType(.float32) }` is also shape-compatible when every parameter is known to be real floating-point. The explicit tree route above makes verification and dtype auditing clearer. These are synchronous public APIs; they do not require `await`, a parameter-gradient transform, or compilation. All promotion and evaluation should finish **before** entering the perturbation VJP. Hold the model constant throughout every row and prompt that belongs to the same fitted artifact. `train(false)` disables training behavior in layers that honor that mode; it does not guarantee determinism for arbitrary custom layers. [Training mode contract](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLXNN/Module.swift#L1124).

At this pin, `DType.isFloatingPoint` includes `.complex64` as well as `.float16`, `.bfloat16`, `.float32`, and `.float64`. Reject complex weights or use an explicit real-dtype switch before this example; casting them to real Float32 would not preserve their values. Integer token IDs, masks, and index arrays should retain their meaningful types. Parameters outside the module's parameter tree, hard-coded casts inside a forward function, and nonparameter cached arrays are not promoted by this API. Therefore audit both parameter dtypes and connected residual/intermediate dtypes before claiming an entirely Float32 forward path. [DType properties](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLX/DType.swift#L83).

Casting packed integer weights in `QuantizedLinear`/`QuantizedEmbedding` is **not dequantization** and does not convert those module types into dense `Linear`/`Embedding`. These are public distinct layer types with quantization metadata. A dense Float32 reference requires a compatible dense loading/model path or separately authorized dequantization/module replacement, not a blind dtype cast. [Quantized layer declarations](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLXNN/Quantized.swift#L161).

Record source hashes and original dtype/shape metadata before the update. A previously retained `ModuleParameters` dictionary contains mutable array references and is not an immutable before-state snapshot. Recommended artifact provenance separately identifies original source weight files/hashes and the compute conversion (real floating parameters cast to Float32, integer parameters preserved, dense module requirement). Promotion preserves the available numeric source values in Float32 representation; it cannot recover precision already lost in half or quantized source data. No source-file hashing API was investigated here.

Public layer members relevant to wrapper integration:

```swift
// Embedding: Module, UnaryLayer, Quantizable
public let weight: MLXArray
public init(embeddingCount: Int, dimensions: Int)
public init(weight: MLXArray)
open func callAsFunction(_ x: MLXArray) -> MLXArray
open func asLinear(_ x: MLXArray) -> MLXArray

// RMSNorm: Module, UnaryLayer
public let weight: MLXArray
public let eps: Float
public init(dimensions: Int, eps: Float = 1e-5)
open func callAsFunction(_ x: MLXArray) -> MLXArray

// MLXFast member:
public static func rmsNorm(
    _ x: MLXArray, weight: MLXArray, eps: Float,
    stream: StreamOrDevice = .default
) -> MLXArray
```

`embedding.asLinear(x)` is expressly documented for tied embedding/output projection use. `norm(x)` calls the public RMSNorm layer; `MLXFast.rmsNorm(x, weight: norm.weight, eps: norm.eps)` is an available public function using its exposed values. RMS normalization is over the last input axis and requires a one-dimensional weight matching that axis. These declarations do not expose a writable replacement property for `Embedding.weight` or `RMSNorm.weight`; parameter-tree update is the public promotion route even though those references are declared `let`. Do not call `_updateInternal` from application code: its public visibility is expressly documented as an internal implementation detail. [Embedding declarations and asLinear contract](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLXNN/Embedding.swift#L9), [RMSNorm declarations](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLXNN/Normalization.swift#L127), [MLXFast RMSNorm contract](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLX/MLXFast.swift#L266).

Graph lifetime: keep model weights and forward captures alive and unchanged until the desired derivative has been synchronously evaluated. Returning a connected capture from the VJP closure is sufficient to make that returned graph an output; it need not be a module parameter or part of model logits. After `vjp` returns, keep its derivative/result arrays until evaluation is complete, then release transient observer slots and row graphs. This is a conservative ownership policy derived from lazy graph semantics, not a promise that retaining arbitrary external slots extends a transform's validity. In particular, do not update model parameters or reuse mutable capture/seed objects between construction and evaluation of an outstanding result. No asynchronous observer callbacks should escape the synchronous forward closure.

## Addendum: cotangent slicing and assignment

Exact public indexing declarations:

```swift
public subscript(
    indices: any MLXArrayIndex..., stream stream: StreamOrDevice = .default
) -> MLXArray { get set }

public subscript(
    indices: [any MLXArrayIndex], stream stream: StreamOrDevice = .default
) -> MLXArray { get set }
```

Integer indices and `Range<Int>` slices can be combined. Slice assignment broadcasts its `MLXArray` right-hand side. For the supplied contiguous `V = skipFirst ..< (T-1)`, a fresh Float32 seed for output feature i can be built before the VJP:

```swift
let seed = MLXArray.zeros([1, tokenCount, width], dtype: .float32)
seed[0, skipFirst ..< (tokenCount - 1), feature] = MLXArray(Float(1))
```

The caller must validate nonempty V, token bounds, and feature bounds. The selected slice is rank one because integer indices remove batch/feature axes. For a VJP result `g` of shape `[1,T,d]`, `g[0, skipFirst ..< (tokenCount - 1), 0...]` is the `[|V|,d]` valid source slice; reduce its first axis to form one output-feature row. A plain numeric right-hand side such as `= 1` is not the declared setter type; use an `MLXArray`, as above. The `let` binding is usable because `MLXArray` is a class. Use a new seed per outstanding VJP and do not mutate it while its result remains unevaluated. `.newAxis` is explicitly invalid in a set operation. [Public indexing declarations](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLX/MLXArray%2BIndexing.swift#L394), [public broadcasting assignment guide](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLX/Documentation.docc/Organization/indexing.md#L52).
