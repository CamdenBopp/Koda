# MLX Swift: integration specification for Koda

Research date: 2026-11-07. This report separates verified upstream facts, proposed independent Koda requirements, and unresolved questions. It contains no upstream implementation snippets, translations, or internal code structure.

## Provenance and scope

**Verified.** Canonical repository: [ml-explore/mlx-swift](https://github.com/ml-explore/mlx-swift), identified through its official repository and README. Inspected revision: [`5f117a2e7ee1ce92f8dcc1520bc07535c43846f9`](https://github.com/ml-explore/mlx-swift/tree/5f117a2e7ee1ce92f8dcc1520bc07535c43846f9), committed 2026-10-30. Shallow checkout: `/tmp/koda-research/mlx`. The checkout was not modified. No other repository was cloned or its source inspected; in particular, no Heretic source was consulted. Repository documentation, public interface declarations, manifest, and license/attribution material supplied the observations below. No upstream tests were copied, and no build or runtime test was executed.

The parent repository pins backend submodules MLX at `36969c094354086e15d2a327a9c50feb20b9cf11` and MLX C at `a26f2d584a14ec619ae8db9a09be03becd47598a`. These identities were read from the parent tree; the submodules were not fetched or inspected. This is informational isolation, not a legally guaranteed clean-room process.

## License and notices

**Verified from actual files.** The [root LICENSE](https://github.com/ml-explore/mlx-swift/blob/5f117a2e7ee1ce92f8dcc1520bc07535c43846f9/LICENSE) is MIT, copyright 2023 ml-explore. It permits commercial use, modification, and distribution subject to retaining the copyright and permission notice in copies or substantial portions, with the accompanying warranty disclaimer.

The [ACKNOWLEDGMENTS](https://github.com/ml-explore/mlx-swift/blob/5f117a2e7ee1ce92f8dcc1520bc07535c43846f9/ACKNOWLEDGMENTS.md) additionally identifies PocketFFT under BSD-style three-condition terms, metal-cpp under Apache 2.0, gguf-tools under MIT, and nlohmann json under MIT. Included license files corroborate Apache 2.0 for metal-cpp, MIT for nlohmann json (Niels Lohmann), and MIT for fmt (Victor Zverovich and contributors). PocketFFT's notice includes retention, binary redistribution notice, and no-endorsement requirements. Apache terms include license delivery, applicable notice retention, and prominent modification notices when distributing modified files.

**Adoption requirement/inference.** Preserve root and applicable bundled notices in Koda's dependency notices and distribution materials. Build a dependency license inventory from the exact resolved distribution before shipping. The parent MIT license is not evidence that all transitive components share that license. The manifest also declares Swift Numerics, conditional Swift Argument Parser on Linux, and optional documentation tooling; their separate repository licenses were outside this inspection. Backend submodule license files and the final resolved dependency graph remain unverified. This report is not legal advice or an exhaustive distribution audit. Model weights, tokenizers, and datasets require separate provenance and licensing.

## Verified integration surface

References in this section are pinned to the inspected revision: [README](https://github.com/ml-explore/mlx-swift/blob/5f117a2e7ee1ce92f8dcc1520bc07535c43846f9/README.md), [manifest](https://github.com/ml-explore/mlx-swift/blob/5f117a2e7ee1ce92f8dcc1520bc07535c43846f9/Package.swift), and [official documentation](https://swiftpackageindex.com/ml-explore/mlx-swift/main/documentation/mlx). The hosted documentation follows main and can drift; the pinned checkout governs this report.

| Area | Public APIs and observed contract | Koda implication |
|---|---|---|
| Package products | MLX, MLXNN, MLXOptimizers, MLXRandom, MLXFFT, MLXLinalg, MLXFast | Adopt only needed products; pin revisions and resolved dependencies. |
| Array representation | MLXArray; shape, ndim, dtype, strides, nbytes, asType, item, materialized | Use explicit shape/dtype descriptors. Logical tensor bytes can differ from retained allocator memory. |
| Tensor operations | matmul, reductions, slicing/index updates, quantized, dequantized, quantizedMatmul | Sufficient primitives for independent projections, rank-one changes, activation summaries, and quantization-aware editing. |
| File IO | loadArray/save(array:) for NPY; loadArrays, loadArraysAndMetadata, save(arrays:metadata:) for safetensors; Data-based safetensors IO also exists | This is tensor/checkpoint IO, not a complete pretrained-model architecture loader. Preserve metadata explicitly. Do not infer GGUF support from an attribution entry. |
| Loading progress | LoadProgress, withLoadProgressHandler, explicit progressHandler load overloads | Byte progress is approximate under lazy loading; evaluation completion is the completion signal. Callbacks can run concurrently and must remain cheap and avoid MLX loading/evaluation reentry. |
| Parameters/modules | Module.parameters, trainableParameters, mapParameters, update(parameters:), update(modules:), namedModules, visit, freeze/unfreeze, train | Named inspection and replacement are available. Use throwing verified updates with VerifyUpdate checks for missing/unused keys and shape mismatch. The convenience update omits verification. |
| Differentiation | grad, valueAndGrad, jvp, vjp, stopGradient; MLXNN valueAndGrad | Supports gradient-based analysis; Koda must define the objective, selected parameters, and gradient provenance. |
| Evaluation and transforms | eval, asyncEval, compile, vmap | Materialize before timing, exporting, or judging success. Reuse compiled functions and account for dtype/shape specialization. |
| Device execution | Device, Stream, StreamOrDevice | Unified memory on Apple silicon allows CPU/GPU access without explicit array transfers; dependencies still require correct evaluation/synchronization. |
| Memory | Memory.activeMemory/cacheMemory/peakMemory, snapshot, cacheLimit, memoryLimit, clearCache, bufferSize; GPU device information and recommended working-set query | Monitor weights, temporary activations, caches, and concurrent jobs separately. Limits are runtime controls, not proof that OS allocation or a workload will succeed. |
| Wired budgets | WiredMemoryManager, WiredMemoryPolicy, WiredMemoryTicket, WiredSumPolicy, WiredMaxPolicy | Coordinate process-wide limits; reservations describe persistent weights, active tickets describe work. Prefer scoped ticket lifetime management. |

**Verified limits.** The manifest at this commit requests Swift tools 6.3 with experimentalCGen and declares macOS 14, iOS 17, tvOS 17, visionOS 1 minima. It uses C/C++ and platform GPU libraries; Swift APIs do not make the dependency an all-Swift implementation. The README describes Metal on Apple platforms and Linux CPU/CUDA configurations. Apple-platform shader packaging requires Xcode/xcodebuild under the documented SwiftPM workflow. JACCL is a default package trait on supported macOS builds; disable unneeded distributed support where dependency trait resolution permits. Avoid linking multiple static MLX copies through an app/framework graph.

The iOS guide says simulator Metal support is insufficient for MLX array evaluation; validate compute on supported hardware. Unified memory does not remove memory pressure or iOS process termination limits. Buffer cache reduction trades reuse/performance for memory. Wired policies are process-wide coordination and have policy-only operation on unsupported backends.

Compilation exists at this pin, despite an older sentence in the lazy-evaluation article suggesting otherwise. Parameter changes after compilation require the module to be represented among the compiled function's declared inputs; otherwise an existing compiled closure can retain old parameter behavior. MLXArray.materialized provides an immutable Sendable result for crossing concurrency boundaries; do not assume arbitrary mutable arrays/modules can be freely shared across tasks.

**Observed absence, not a global guarantee.** The examined public module documentation and declarations did not establish a generic automatic forward-hook API equivalent to arbitrary graph interception. Module traversal/replacement is available. The README places pretrained LLM/VLM implementations in a separate repository, which was not inspected. Architecture loading, tokenizer handling, shard manifests, cache policy, activation capture, and generation tracing therefore require separate validation or Koda-owned integration.

## Independent Koda behavioral requirements and math

These are proposed product contracts, not extracted upstream algorithms.

1. An edit session identifies the original artifact digest, parameter path, orientation, dtype, shape, selected axes, and edit parameters. Original artifacts remain immutable. Apply changes to an isolated candidate, materialize affected outputs, validate, then export atomically. Do not assume a failed Module update provides transactional rollback.
2. Model adapters expose named activation sites and a deterministic capture/replace policy with token positions, layer identity, and tensor axis meanings. A request for an unsupported site fails explicitly. Captures are detached/materialized according to ownership rules and bounded by a byte budget. Instrumented execution returns the same outputs when intervention is disabled.
3. For a nonzero direction d in R^n, let u=d/||d||₂. Remove its component from activation x using x′=x−αu(uᵀx). Specify α explicitly; reject a zero/nonfinite direction. For several directions, construct an orthonormal basis Q and use x′=x−αQQᵀx. A nonorthogonal raw direction matrix is not itself an orthogonal projector.
4. For y=Wx+b with W of shape [output,input], removing the direction from the output space gives W′=(I−αuuᵀ)W, b′=(I−αuuᵀ)b. Removing an input-space direction gives W′=W(I−αuuᵀ) with unchanged bias. Document which semantics the UI selects; tensor dimensions alone do not establish semantic orientation.
5. A rank-one edit is W′=W+abᵀ, with a sized to output and b to input. A separately defined low-rank edit uses W′=W+AB. Compute in an explicitly selected working precision and record the final cast. Quantized storage needs a documented dequantize/edit/requantize policy; changing packed integers is not an equivalent float-space edit.
6. Behavioral comparisons use paired baseline/candidate runs with identical prompts, tokenizer, selected decoding configuration, seeds, cache lifecycle, and evaluation boundaries. Report per-case outcomes and aggregate uncertainty. A direction's correlation with a behavior does not by itself establish causality.
7. Activation patching replaces an explicitly aligned slice with a source activation from a specified run. Report intervention scope, alignment, and output metric. Never silently reuse a baseline KV cache after changing weights.
8. Preflight memory estimates include original/candidate tensors, higher-precision work tensors, captures, KV state, and temporary results. Admission is conservative; actual measured peak supplements estimates. Cancellation releases captures, tickets, and candidate ownership. Long graph construction is periodically evaluated at a defined boundary.

## Independent tests and oracles

These tests are proposed and have not been executed. Fixtures should be authored for Koda; do not copy upstream test bodies or expected-data files.

| Test | Independent oracle |
|---|---|
| Linear orientation | For W=[[1,2],[3,4]], x=[5,6], b=[1,−1], baseline y=[18,38]. Input ablation along [1,0] yields [13,23]; output ablation yields [0,38] when bias is included. |
| Orthogonal projection | With x=[3,4] and d=[1,0], α=1 yields [0,4], α=0 yields the original. Applying full removal twice changes nothing; residual dot direction is approximately zero. |
| Basis invariance | Two independently orthonormalized bases for the same subspace give matching projectors; reject or explicitly handle dependent/zero directions. |
| Rank-one edit | a=[1,2], b=[3,4] adds [[3,4],[6,8]] to a 2×2 weight. Check unaffected named parameters against original digests. |
| Gradient correctness | For f(x)=Σxᵢ², gradient equals 2x. Compare directional derivative to central finite differences over several step sizes in float32. |
| Checkpoint round trip | Independently authored small tensors, zero-size tensors where supported, names, shapes, dtypes, and string metadata survive safetensors export/reload. Integer values match exactly; float tolerance is explicit. Malformed/unsupported inputs return a controlled application error. |
| Verified update | Missing, unexpected, and wrong-shape parameters fail preflight; a partial edit changes only its selected parameter. Check model usability after rejected candidates. |
| Capture transparency | With no intervention, instrumented and plain toy-model outputs agree. A patch at a known identity layer produces the analytically expected change. |
| Compiled edits | Compare eager and compiled outputs before/after replacing a weight; ensure declared module inputs make the change visible. Repeat with changed shape/dtype or reject incompatible changes. |
| Device precision | Compare small CPU/Metal fixtures against scalar Double calculations. Define absolute/relative tolerances by dtype; do not demand bitwise GPU parity. |
| Lazy progress and IO | Evaluating a subset may leave byte progress below file total without hanging the UI; callbacks stay in [0,1] and monotonic per load. Completion follows successful required evaluation. |
| Memory/concurrency | Bounded toy jobs exercise cancellation, ticket release, cache clearing, and return to a stable post-warmup band. Allocator caching means process RSS need not return exactly to baseline. |

## Recommendation and remaining validation

**Recommendation/inference.** Adopt MLX Swift as an externally attributed numerical/GPU dependency behind a narrow Koda execution adapter. Reimplementing kernels, autodiff, allocators, and serialization would add substantial correctness and performance risk without differentiating the product. Independently implement the edit transaction model, activation-site contracts, provenance, analysis algorithms, experiment design, validation, and UI. If “pure Swift” means no Python in application workflows, this dependency fits that direction. If it means no C/C++ dependencies, MLX Swift does not satisfy it.

**Unverified before adoption.** Build the exact pin with the available Swift 6.3/Xcode toolchain; choose a supported release if necessary and revalidate API differences. Verify Apple hardware/backend matrix, supported dtypes and quantization combinations, errors and partial-failure behavior, checkpoint compatibility with chosen model families, concurrency contracts, compiled instrumentation, and real memory/performance. Inspect the final backend/dependency license inventory separately. No end-to-end LLM hook/loading compatibility or performance benchmark is established by this inspection.
