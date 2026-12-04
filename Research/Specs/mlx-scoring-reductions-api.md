# MLX scoring reductions: public API and independent numerical specification

## Pin, provenance, and boundary

Reviewed only `ml-explore/mlx-swift`, revision `7ede4fd6d05f63305c1c0ebf4f8c1909a637c574`, exact Git tag `0.33.0` (release v0.33.0). Read-only metadata verification against `/Users/camden/Library/Caches/KodaBuildSources/checkouts/mlx-swift` returned that HEAD/tag; the checkout was clean when checked. No upstream build, execution, patching, or dependency installation was performed. No Koda implementation or other repository was inspected. The only executed numerical calculation used Python standard-library arithmetic on independently chosen fixtures below.

This is a sanitized integration specification: public declarations, documented behavior, original mathematics, and proposed acceptance criteria. It contains no implementation excerpts or translations. Public declarations below omit function bodies. Proposed integration behavior is distinguished from upstream guarantees.

Pinned sources:

- [Array reduction declarations and documentation](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLX/Ops%2BArray.swift)
- [Array instance reduction declarations](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLX/MLXArray%2BOps.swift)
- [Elementwise, conditional, and takeAlong declarations](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLX/Ops.swift)
- [Array indexing](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLX/MLXArray%2BIndexing.swift)
- [Scalar extraction and conversion](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLX/MLXArray.swift)
- [DType](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLX/DType.swift)
- [Sequence initialization](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLX/MLXArray%2BInit.swift)
- [Synchronous evaluation](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLX/Transforms%2BEval.swift)
- [Stream selection](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLX/Stream.swift)
- [Broadcasting article](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLX/Documentation.docc/Articles/broadcasting.md)
- [Indexing article](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/MLX/Documentation.docc/Organization/indexing.md)
- [Bundled public Python argmax documentation](https://github.com/ml-explore/mlx-swift/blob/7ede4fd6d05f63305c1c0ebf4f8c1909a637c574/Source/Cmlx/mlx/python/src/ops.cpp#L3052-L3085)

## Public API surface

The following are exact Swift declarations normalized only for line wrapping. All reduction results are `MLXArray`, including scalar results.

```swift
public func logSumExp(
    _ array: MLXArray, axes: some Collection<Int>, keepDims: Bool = false,
    stream: StreamOrDevice = .default
) -> MLXArray
public func logSumExp(
    _ array: MLXArray, axis: Int, keepDims: Bool = false,
    stream: StreamOrDevice = .default
) -> MLXArray
public func logSumExp(
    _ array: MLXArray, keepDims: Bool = false,
    stream: StreamOrDevice = .default
) -> MLXArray

public func max(
    _ array: MLXArray, axes: some Collection<Int>, keepDims: Bool = false,
    stream: StreamOrDevice = .default
) -> MLXArray
public func max(
    _ array: MLXArray, axis: Int, keepDims: Bool = false,
    stream: StreamOrDevice = .default
) -> MLXArray
public func max(
    _ array: MLXArray, keepDims: Bool = false,
    stream: StreamOrDevice = .default
) -> MLXArray

public func argMax(
    _ array: MLXArray, axis: Int, keepDims: Bool = false,
    stream: StreamOrDevice = .default
) -> MLXArray
public func argMax(
    _ array: MLXArray, keepDims: Bool = false,
    stream: StreamOrDevice = .default
) -> MLXArray

public func isFinite(
    _ array: MLXArray, stream: StreamOrDevice = .default
) -> MLXArray
public func all(
    _ array: MLXArray, axes: some Collection<Int>, keepDims: Bool = false,
    stream: StreamOrDevice = .default
) -> MLXArray
public func all(
    _ array: MLXArray, axis: Int, keepDims: Bool = false,
    stream: StreamOrDevice = .default
) -> MLXArray
public func all(
    _ array: MLXArray, keepDims: Bool = false,
    stream: StreamOrDevice = .default
) -> MLXArray

public func min(
    _ array: MLXArray, axis: Int, keepDims: Bool = false,
    stream: StreamOrDevice = .default
) -> MLXArray
public func sum(
    _ array: MLXArray, axis: Int, keepDims: Bool = false,
    stream: StreamOrDevice = .default
) -> MLXArray
public func exp(
    _ array: MLXArray, stream: StreamOrDevice = .default
) -> MLXArray
public func equal(
    _ a: some ScalarOrArray, _ b: some ScalarOrArray,
    stream: StreamOrDevice = .default
) -> MLXArray
```

`logSumExp` is documented as a numerically stable log-of-sum-of-exponentials reduction. `max` returns reduced maximum values. `argMax` returns maximum indices; its no-axis form uses the flattened array. `keepDims: true` retains each reduced axis with extent one. `all` is a logical AND reduction, so `all(isFinite(x))` is a scalar validity flag for the entire selected tensor; `all(isFinite(x), axis: -1)` is a validity flag per vocabulary row. `isFinite` means finite; its public `Returns` comment mistakenly mentions infinity, while the summary names finite elements. Use the finite predicate, not that stray wording, as the intended API meaning.

Instance methods also exist: `array.logSumExp(axis:keepDims:stream:)`, `array.max(axis:keepDims:stream:)`, `array.argMax(axis:keepDims:stream:)`, and `array.all(axis:keepDims:stream:)`, each returning `MLXArray` with the same argument types/defaults as the free axis overload after removing the first `array` parameter. Multi-axis/all-axis instance forms exist for `logSumExp`, `max`, and `all`.

The reviewed public Swift argMax documentation does **not** promise first-index tie breaking. The bundled public C++/Python declarations/documentation do not supply this missing guarantee. Do not elevate a likely device behavior into a public contract. The independent first-tie construction below avoids depending on it.

```swift
public subscript(
    indices: any MLXArrayIndex..., stream stream: StreamOrDevice = .default
) -> MLXArray
public subscript(
    indices: [any MLXArrayIndex], stream stream: StreamOrDevice = .default
) -> MLXArray

public func take(
    _ array: MLXArray, _ indices: MLXArray, axis: Int,
    stream: StreamOrDevice = .default
) -> MLXArray
public func take(
    _ array: MLXArray, _ indices: MLXArray,
    stream: StreamOrDevice = .default
) -> MLXArray
public func takeAlong(
    _ array: MLXArray, _ indices: MLXArray, axis: Int,
    stream: StreamOrDevice = .default
) -> MLXArray
public func takeAlong(
    _ array: MLXArray, _ indices: MLXArray,
    stream: StreamOrDevice = .default
) -> MLXArray
```

The subscript supports integers, integer arrays, ranges, `.ellipsis`, and `.newAxis`. Integer selection removes the selected axis: selecting batch then position from `[B,T,V]` produces a `[V]` row. A range retains an axis. `array[.ellipsis, target]` selects a common last-axis integer across all leading axes. The older `array[index, axis: axis]` subscript is deprecated; use the general subscript.

`take` selects the same index list along an axis for the other axes. `takeAlong` selects row-specific indices, broadcastable to the input outside the selected axis. For `[R,V]` rows and one target per row, indices shaped `[R,1]` with `axis: 1` produce `[R,1]`; using a `[R]` target array without the singleton axis is not the intended pairing. Axis-free `take` and `takeAlong` flatten their input. Validate integer target bounds before indexing; no out-of-range fallback is specified here.

```swift
final public func asType(
    _ type: DType, stream: StreamOrDevice = .default
) -> MLXArray
final public func asType(
    _ type: (some HasDType).Type, stream: StreamOrDevice = .default
) -> MLXArray
final public func item<T: HasDType>() -> T
final public func item<T: HasDType>(_ type: T.Type) -> T
public func eval(_ arrays: MLXArray...)
public func eval(_ arrays: some Collection<MLXArray>)

public func which(
    _ condition: MLXArray, _ a: some ScalarOrArray, _ b: some ScalarOrArray,
    stream: StreamOrDevice = .default
) -> MLXArray
```

`DType.float32` is public and `Float32.dtype` is `.float32`. Select `.float32` explicitly for work tensors; do not infer precision from a Swift literal or from a model's storage precision. `StreamOrDevice.gpu` is a public static property; pass `stream: .gpu` where GPU placement is part of the producer contract. `.default` means the default device/stream, not an unconditional GPU promise.

`item` requires exactly one element. The no-argument generic form documents a dtype-matching contract; the explicit type form documents conversion when needed. Prefer `.item(Float.self)`, `.item(Bool.self)`, or `.item(Int.self)` as appropriate after evaluation. Scalar extraction evaluates as needed; it is a host synchronization boundary, not a mechanism for importing whole vocabulary tensors.

`eval` accepts multiple result arrays in one call and is synchronous: they are computed on return. Batch row outputs, validity flags, and aggregate summaries into one evaluation where practical. This API does not promise a single GPU kernel or simultaneous physical kernel execution. Per-array use is not thread safe; do not evaluate the same shared array concurrently from different threads.

`which` is an alias of Swift's escaped `where`. It chooses `a` where the condition is nonzero/true and `b` otherwise. All three inputs must broadcast together. Broadcasting aligns dimensions from the right; a dimension is compatible when equal, one, or absent. This is element selection, not a documented lazy conditional that suppresses computation of an invalid branch.

For a 4D attention tensor `[B,H,Q,K]`, a query-row gate must have shape `[B,1,Q,1]`, a key gate `[B,1,1,K]`, and a query-key gate `[B,1,Q,K]`; all broadcast to `[B,H,Q,K]`. A `[B,Q]` gate aligns with the trailing dimensions and generally fails or applies to the wrong axes. A `[Q,K]` gate applies identically across batch and head. Use a scalar fallback or a fallback with a compatible shape and explicit float dtype. In particular, a zero gate is insufficient to rescue a row that should be rejected for nonfinite logits.

## Independent scoring contract

Select the historical set of target positions before vocabulary reduction. Retain the existing target shift, tokenization, prompt exclusion, position ordering, context/window policy, masks, KL direction, weighting, count semantics, and rejection behavior. This public API review cannot determine those application-specific policies and does not authorize changing them.

Let selected finite Float32 logits be `x[r,j]`, with `R` selected target rows and `V > 0` vocabulary entries, and valid target IDs `y[r]` in `[0,V)`. All vocabulary reductions use the last axis. Compute, mathematically:

1. `m[r] = max_j x[r,j]` with a retained singleton axis.
2. `u[r,j] = x[r,j] - m[r]`.
3. `s[r] = logSumExp_j u[r,j]`, also retaining the singleton axis when broadcasting is needed.
4. `logP[r,j] = u[r,j] - s[r]`.
5. `NLL[r] = s[r] - u[r,y[r]]`, gathering only the target entry per row.

This deliberately avoids forming `logSumExp(x) - targetLogit` in Float32. Even a stable standalone logSumExp can lose small likelihood differences when its large offset is rounded before subtraction. Centering first retains the needed difference whenever it exists in the Float32 input. It cannot recover information already lost when source logits were quantized to Float32.

For a strict first-token tie policy, define integer IDs `j = 0,...,V-1`, candidates `j` where `x[r,j] == m[r]` and sentinel `V` otherwise, then reduce the candidates with integer `min` along the vocabulary axis. This yields the smallest equal-maximum vocabulary ID independently of `argMax` tie behavior. The index tensor/sentinel must remain integer, with `V` representable. A public sequence initializer can create an index range: `public convenience init<S: Sequence>(_ sequence: S, _ shape: (some Collection<Int>)? = [Int]?.none) where S.Element: HasDType`; its documentation specifies that an `Int` sequence creates `.int32` values. For practical vocabularies, restrict this representation to `V <= Int32.max`. Agreement is an exact integer comparison with `y[r]`; no numeric tolerance applies.

For KL, name the direction explicitly. Given reference distribution `P` from logits `a` and compared distribution `Q` from logits `b`, use separately centered rows and their log-normalizers:

`KL(P || Q)[r] = sum_j exp(logP[r,j]) * (logP[r,j] - logQ[r,j])`.

The weights must come from `P`, not `Q`. Both rows must be finite and have the same aligned vocabulary. Keep normalization and vocabulary sum on the GPU in Float32. A small negative result can be roundoff; do not silently clamp or rewrite the historical metric definition. Record the chosen tolerance and, if present historically, any reporting-only clamp separately. The actual input/direction policy must be supplied by the existing application contract.

Reject NaN, positive infinity, and negative infinity in any selected vocabulary row, including entries other than the target or winner. Check finiteness after Float32 conversion as conversion can overflow. Also reject nonfinite centered logits, normalizers, target NLL, or KL outputs: finite Float32 endpoints can still produce an overflowing subtraction. Do not sanitize nonfinite scoring logits with `which`, ignore NaNs during max, or allow the winning index to hide a bad row. Masked-out historical positions are not selected scoring rows; retain the existing rules for those positions. A causal attention mask may intentionally contain infinity under a separate attention contract, which must not be confused with acceptance of nonfinite scoring logits.

Stream bounded row chunks, release vocabulary intermediates per chunk, and transfer only compact per-row results or scalar summaries/flags. Accumulate already-reduced row values and exact row counts on the host in Double when a stable streaming aggregate is desired. For arbitrary chunking invariance, preserve target order and use a stable ordered Double accumulation; GPU chunk sums followed by Double summation have a different Float32 error profile and need a separately identified contract. Do not build an unbounded lazy graph across all samples. Empty selections require an explicit existing no-score behavior; do not introduce division by zero or treat a vacuous finite check as a completed score.

## CPU Double reference oracle and acceptance gates

The reference oracle is independent host arithmetic, not MLX running on CPU. Promote the exact Float32 input values to Double, then perform centered log-sum-exp, target gathering, first-equal maximum selection, and the stated KL formula in Double. Use stable Double summation for positive exponentials and KL terms. This isolates reduction error from input conversion error. An additional oracle over original higher-precision source values may quantify conversion error, but it is a different comparison and must be labeled.

Proposed initial per-row gates, to be validated on the supported vocabulary/context/device range before claiming compatibility:

- NLL: `abs(gpu - reference) <= 5e-5 + 5e-6 * abs(reference)`.
- KL: `abs(gpu - reference) <= 1e-4 + 1e-5 * abs(reference)`; use this absolute allowance near zero, without treating a negative value inside tolerance as a proof of mathematical negativity.
- Mean metrics built from these row outputs: compare against the corresponding Double mean with the same bounds. Do not apply a fixed mean tolerance to an unnormalized sum; propagate the row allowances or normalize first.
- First-tie ID, target agreement, rejection status, selected row count, order, and identity metadata: exact.

These are integration acceptance criteria, not upstream accuracy guarantees. Test large vocabularies, skewed distributions, chunk boundaries, low-precision source conversion, ties created by Float32 quantization, and every supported device family. A tolerance failure requires investigation or a documented new producer/tolerance version, not retrospective loosening of historical data.

Independent fixtures (zero-based IDs; natural logarithms):

| Case | Inputs | Expected Double result / policy |
|---|---|---|
| Offset NLL | `[10000,10001,9998]`, target `0` | NLL `1.3490122167681864`; winner `1` |
| Offset invariance | `[0,1,-2]`, target `0` | Same NLL and winner as previous row |
| Extreme representable common offset | Three equal Float32 logits `100000000`, target `2` | NLL `ln(3) = 1.0986122886681098`; first winner `0`; catches cancellation in direct uncentered subtraction |
| First tie | `[4,4,1]`, target `1` | NLL `0.7177359186667026`; first winner `0`; agreement false |
| Uniform | `[0,0,0]`, target `2` | NLL `1.0986122886681098`; first winner `0` |
| Directed KL | `P` logits `[0,ln(3)]`; `Q` logits `[ln(3),0]` | Mathematical KL `0.5*ln(3) = 0.5493061443340549`; the Float32-input oracle differs only by the supplied inputs' rounding |
| Identical KL | Same finite logits supplied for `P` and `Q` | KL zero, subject to numeric gate |
| Nonfinite non-target | `[0,NaN,1]`, target `0` | Reject |
| Positive infinity | `[0,+infinity]`, target `0` | Reject |
| Negative infinity | `[0,-infinity]`, target `0` | Reject under this finite-logit scoring contract |
| Conversion overflow | Finite source value exceeding Float32 range | Reject after conversion |
| Finite subtraction overflow | Opposite-sign near-maximum finite Float32 endpoints | Reject if centered arithmetic is nonfinite |

The integer-valued offset fixtures are chosen to remain exactly representable in Float32. Do not use `100000000 + 1` as an asserted distinct Float32 input: its low bits may already be lost. Validate a multi-row batch with different target IDs to catch accidental common-column `take`, and use distinct `B,H,Q,K` dimensions plus isolated true gates to validate 4D mask broadcasting. Repeat the same target order in chunk sizes `1`, an odd size, and a full fixture batch; require the same row outputs within the gates and exactly the same counts/rejection decisions.

## Producer identity and serialized history

GPU Float32 reductions are a new numerical producer even when the mathematical metric is unchanged. Use a new, explicitly versioned producer identity (for example, `mlx-f32-target-row-v1`, an illustrative new value rather than an assertion about an existing schema), including the pinned MLX revision and the tolerance-policy version where supported. Identify the host Double oracle separately.

Preserve historical serialized field meanings, units, direction, aggregation denominators, schema versions, and original producer metadata. Do not relabel old artifacts as this producer, rewrite old scores, or infer that an absent legacy identity means GPU Float32. Historical decoding must retain its established interpretation. If there is no compatible metadata extension point, use the application's explicit schema/version migration policy. This review intentionally does not prescribe unknown Koda field names or migrations.

## Unresolved upstream guarantees

- The reviewed public argMax API omits a first-tie guarantee; the explicit integer-min selection is the safe independent definition when first-tie behavior is required.
- Public signatures do not promise bitwise CPU/GPU equality, kernel fusion, a reduction ordering, or an error bound. Accuracy and throughput require integration validation; no upstream code was executed for this review.
- Keeping Float32 work arrays is an explicit integration choice, not evidence about hidden accumulator precision inside every backend kernel.
