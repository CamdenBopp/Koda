# MLX Swift semantic observation and checkpoint APIs

Source boundary: `ml-explore/mlx-swift`, version `0.33.0`, commit `7ede4fd6d05f63305c1c0ebf4f8c1909a637c574`. Inspected checkout: `/tmp/koda-research/mlx-swift-trace-api`. This report contains public declarations and documented contracts, with integration implications identified separately. No MLX execution, dependency-source inspection, or Koda/model implementation inspection was performed.

## RMSNorm observation boundary

Public API, product/module `MLXNN`:

```swift
open class RMSNorm: Module, UnaryLayer
public let weight: MLXArray
public let eps: Float
public init(dimensions: Int, eps: Float = 1e-5)
open func callAsFunction(_ x: MLXArray) -> MLXArray
```

`RMSNorm` is externally subclassable and its call can be externally overridden. Its public constructor accepts a dimension count and epsilon; there is no public RMSNorm initializer accepting an existing weight. Both fields are readable `let` properties. The documented initializer starts weight at ones. The normalization axis is the last axis; weight must be one-dimensional with that axis's size.

Associated public primitive in product/module `MLX`:

```swift
public enum MLXFast
public static func rmsNorm(
    _ x: MLXArray, weight: MLXArray, eps: Float,
    stream: StreamOrDevice = .default
) -> MLXArray
```

Observation implication: an overriding RMSNorm call can observe its actual incoming `x` before invoking the inherited operation. This captures the tensor at the norm input. Whether that input is the desired residual boundary is a separate model-specification fact; MLX's RMSNorm API does not establish residual placement. Capturing norm output would establish a different boundary.

Metadata and parameter preservation use public Module APIs:

```swift
public private(set) var training = true
open func parameters() -> ModuleParameters
public func update(parameters: ModuleParameters) -> Self
open func noGrad() -> Set<String>
public func freeze(recursive: Bool = true, keys: [String]? = nil)
public func train(_ mode: Bool = true)
open func didSetTrain(_ mode: Bool)
```

`parameters()` includes all parameters; `trainableParameters()` omits frozen parameters. `noGrad()` reports frozen property names. `train(_:)` recursively sets training mode. For a replacement RMSNorm, construct with the original dimension count and `eps`, transfer its complete parameters using Module update, reproduce its frozen-property set, and set its original training flag. These are integration requirements, not an automatic-copy guarantee of the RMSNorm constructor. The public docs require parameter/module mutation through Module update methods because reflection results are cached. Preserve `training` via `train`, not direct assignment. A generic replacement of an arbitrary subclass may carry additional subclass metadata outside this base RMSNorm contract.

Sources: [Normalization.swift, RMSNorm](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLXNN/Normalization.swift#L112-L145), [Module.swift](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLXNN/Module.swift#L88-L104), [parameter APIs](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLXNN/Module.swift#L405-L415), [metadata APIs](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLXNN/Module.swift#L1024-L1146).

## Public scaled dot product attention

Use SwiftPM product `MLX` and `import MLX`. `MLXFast` here is a public enum within module MLX. A separate product/module named `MLXFast` still exists, but importing it is deprecated; its compatibility attention function is also deprecated. `MLXNN` is a separate product for module classes.

Preferred typed-mask overload in `MLX.MLXFast`:

```swift
public static func scaledDotProductAttention(
    queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float,
    mask: ScaledDotProductAttentionMaskMode,
    sinks: MLXArray? = nil,
    forceFused: Bool = false,
    stream: StreamOrDevice = .default
) -> MLXArray

public enum ScaledDotProductAttentionMaskMode {
    case none
    case array(MLXArray)
    @available(*, deprecated, message: "Use .array instead")
    case arrays([MLXArray])
    case causal
    public var mask: MLXArray? { get }
    public var mode: String { get }
}
```

The fully qualified mask type is **`MLXFast.ScaledDotProductAttentionMaskMode`** after `import MLX`. Forward an already matching mask to the typed-mask overload. An unrelated mask declared by a separate library is not implicitly this type; that library's public declaration must establish compatibility. This report did not inspect `KVCacheAttentionProtocol` or LMLibrary, so it cannot certify their argument type. Do not collapse a typed causal mask into its optional `mask` array when forwarding: the enum contains mode information beyond an array.

Also public in `MLX.MLXFast`:

```swift
public static func scaledDotProductAttention(
    queries: MLXArray, keys: MLXArray, values: MLXArray,
    scale: Float, mask: MLXArray?,
    sinks: MLXArray? = nil,
    memoryEfficientThreshold: Int? = nil,
    forceFused: Bool = false,
    stream: StreamOrDevice = .default
) -> MLXArray
```

`memoryEfficientThreshold` is documented as unused. There is also a free function in module MLX with the array-mask signature, without `sinks` or `forceFused`. Prefer the enum-qualified overload to retain typed causal semantics and avoid ambiguity.

Documented tensor contract:

| Argument | Shape/meaning |
| --- | --- |
| queries | `[B, N_q, T_q, D]` |
| keys | `[B, N_kv, T_kv, D]` |
| values | `[B, N_kv, T_kv, D]` |
| scale | Query scale, typically inverse square root of per-head dimension |
| sinks | Optional attention-sink array |

The docs advertise multi-head, grouped-query, and multi-query attention. K and V must **not** be pre-tiled to match query heads for GQA/MQA. Softmax is documented as using float32 precision even for float16 inputs. The docs describe optimized Metal dispatch for query length one, and say `forceFused: true` requests a fused kernel regardless of heuristic choice, potentially reducing memory while being slower. This is documentation, not a measured dispatch guarantee.

The public Swift docs' explanatory array-mask expression adds the mask to attention scores. Thus a conventional additive mask must be compatible with score dimensions `[B, N_q, T_q, T_kv]`; exact backend acceptance of alternate mask dtypes/shapes is not specified here. The public declaration exposes `.causal`, but its documentation does **not** specify rectangular causal alignment or cache-offset rules. It also does not state the full permitted head-count ratios, head-dimension/dtype limits, device-specific fused-kernel conditions, boolean-mask semantics, or a precise output-layout guarantee outside its explanatory example. These details require independent runtime checks or separately authorized backend documentation. In particular, do not infer cached rectangular causal alignment solely from the enum case name, and do not infer output layout from the illustrative pseudocode.

Sources: [MLXFast.swift typed API and public docs](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLX/MLXFast.swift#L113-L252), [free function](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLX/MLXFast.swift#L366-L391), [deprecated module](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLXFast/MLXFast.swift#L7-L75), [products](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Package.swift#L358-L364).

## Module conversion and complete parameter saving

Product/module `MLXNN` supplies the current module-conversion overloads. The signatures below omit default closure expressions while preserving their types; defaults are specified immediately afterward.

```swift
public func quantize(
    model: Module,
    groupSize: Int = 64, bits: Int = 4, mode: QuantizationMode = .affine,
    filter: (String, Module) -> Bool,
    apply: (Module, Int, Int, QuantizationMode) -> Module?
)

public func quantize(
    model: Module,
    filter: (String, Module) -> (groupSize: Int, bits: Int, mode: QuantizationMode)?,
    apply: (Module, Int, Int, QuantizationMode) -> Module?
)

public func quantizeSingle(
    layer: Module, groupSize: Int = 64, bits: Int = 4,
    mode: QuantizationMode = .affine
) -> Quantized?
```

Both `apply` parameters default to `quantizeSingle(layer:groupSize:bits:mode:)`. The Boolean filter defaults to accepting every path/module. It receives a module path string and module; false skips that layer. The tuple-filter overload supplies per-layer settings and skips when it returns nil. Three-argument `apply` overloads remain public but deprecated; use the four-argument mode-aware API.

Documented default conversion targets are `Linear` and `Embedding`. `quantizeSingle` is documented for any `Quantizable` layer that is not already quantized. The conversion functions return `Void`; they operate on the passed model's submodules. The public custom-layer docs require replaceable Linear children to use `ModuleInfo`. Conversion of custom modules is therefore conditional on the model exposing replaceable children and valid Quantizable types.

Conservative filter policy for an initial checkpoint: accept ordinary Linear modules, exclude modules already conforming to `Quantized`, and exclude separately specified output-head paths when tied-head preservation is required. An `Embedding` is excluded by a Linear-only selection. Tied output-head identity/path and whether it is a separate Linear module are model-specification facts; they cannot be deduced from this MLX API. The artifact's quantization metadata must describe the **actual selected subset**, rather than claiming every module was converted. Unselected embedding/head tensors still belong in the full parameter save.

Packing metadata is publicly inspectable:

```swift
public protocol Quantized: Module {
    var groupSize: Int { get }
    var bits: Int { get }
    var mode: QuantizationMode { get }
}

open class QuantizedLinear: Linear, Quantized
public let groupSize: Int
public let bits: Int
public let mode: QuantizationMode
@ParameterInfo public private(set) var scales: MLXArray
@ParameterInfo public private(set) var biases: MLXArray?
```

`Linear` publicly exposes `@ParameterInfo public var weight: MLXArray` and `bias: MLXArray?`; QuantizedLinear inherits these. Consequently packed weight, scales, optional quantization biases, regular bias, and their shapes/dtypes can be observed through public fields or flattened parameters. Do not confuse quantization `biases` with a Linear layer's additive `bias`. The public module declaration does not prescribe the exact packed shape/dtype formula; inspect actual converted arrays. QuantizedLinear documentation says its parameters are frozen and excluded from gradient computation.

The primitive `quantized` in module MLX returns `(wq: MLXArray, scales: MLXArray, biases: MLXArray?)`. Its public docs require a 2D matrix, dimensions that are multiples of 32, and column count divisible by the group size. Its docs describe grouping within rows. These are the stated public constraints; mode-specific allowable combinations and any backend exceptions must be independently validated. `QuantizationMode: String, Codable, Sendable` publicly has `.affine`, `.mxfp4`, `.mxfp8`, and `.nvfp4` cases. The default module-conversion mode is affine.

Complete save API, product/module `MLX`:

```swift
public typealias ModuleParameters = NestedDictionary<String, MLXArray>
open func parameters() -> ModuleParameters
public func flattened(prefix: String? = nil) -> [(String, Element)]

public func save(
    arrays: [String: MLXArray], metadata: [String: String] = [:], url: URL,
    stream: StreamOrDevice = .default
) throws
```

`parameters()` returns all model parameters; flattening yields key/value tuples. Build the save dictionary from those complete tuples after conversion, rather than using `trainableParameters()`, which would omit frozen quantized tensors. `save(arrays:metadata:url:stream:)` is documented to save a dictionary in safetensors format. Supply a file URL for the output checkpoint. This is tensor serialization, not a model artifact/configuration writer: tokenizer files, model configuration, quantization selection metadata, shard indexes, and tied-weight conventions are outside this declaration and must follow the separately established artifact schema. Public conversion plus saving does not by itself prove reloadability. Reopen through the intended loader and check parameter coverage and output behavior independently.

Sources: [current conversion APIs](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLXNN/Quantized.swift#L7-L149), [QuantizedLinear public surface](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLXNN/Quantized.swift#L248-L352), [Linear public parameters](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLXNN/Linear.swift#L72-L73), [custom-layer replacement requirement](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLXNN/Documentation.docc/custom-layers.md#L183-L190), [primitive quantization constraints](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLX/Ops.swift#L2470-L2501), [flattening](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLX/Nested.swift#L934-L939), [save API](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLX/IO.swift#L151-L167).

## Public comparison primitives

These declarations in module MLX suffice for rowwise validation without reproducing an implementation:

```swift
public func isClose(
    _ a: MLXArray, _ b: MLXArray,
    rtol: Double = 1e-5, atol: Double = 1e-8,
    equalNaN: Bool = false, stream: StreamOrDevice = .default
) -> MLXArray

public func allClose(
    _ array: MLXArray, _ other: some ScalarOrArray,
    rtol: Double = 1e-5, atol: Double = 1e-8,
    equalNaN: Bool = false, stream: StreamOrDevice = .default
) -> MLXArray

public func isFinite(_ array: MLXArray, stream: StreamOrDevice = .default) -> MLXArray
public func isNaN(_ array: MLXArray, stream: StreamOrDevice = .default) -> MLXArray
```

`isClose` returns an elementwise Boolean array and supports broadcasting; its documented tolerance is `abs(a-b) <= atol + rtol*abs(b)`. Same-sign infinities compare equal; NaNs compare unequal unless `equalNaN` is true. `allClose` is a whole-array comparison; for a per-row Boolean use elementwise comparison followed by an axis reduction. Independently check shapes to prevent broadcasting from hiding a mismatched tensor layout, and check finiteness when nonfinite values should fail validation.

MLXArray publicly provides these axis reduction signatures (all return MLXArray):

```swift
public func all(axis: Int, keepDims: Bool = false, stream: StreamOrDevice = .default) -> MLXArray
public func max(axis: Int, keepDims: Bool = false, stream: StreamOrDevice = .default) -> MLXArray
public func mean(axis: Int, keepDims: Bool = false, stream: StreamOrDevice = .default) -> MLXArray
public func sum(axis: Int, keepDims: Bool = false, stream: StreamOrDevice = .default) -> MLXArray
public func abs(stream: StreamOrDevice = .default) -> MLXArray
public func square(stream: StreamOrDevice = .default) -> MLXArray
public func sqrt(stream: StreamOrDevice = .default) -> MLXArray
```

These allow rowwise agreement, maximum absolute error, RMS error, and norm/dot-product comparisons using public arithmetic and matmul. Metric thresholds and handling of zero-norm rows are application decisions, not MLX API guarantees.

Sources: [isClose and finite predicates](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLX/Ops.swift#L1719-L1791), [allClose](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLX/Ops%2BArray.swift#L101-L141), [MLXArray operations](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLX/MLXArray%2BOps.swift).
