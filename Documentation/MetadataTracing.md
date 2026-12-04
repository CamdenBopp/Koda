# Invocation-aware metadata tracing

Koda traces selected ordinary/quantized Linear calls using native Swift wrappers. Each run has a UUID, each selected module object has a run-local integer ID, and every observed call has an occurrence ID, a per-module invocation count and a logical output occurrence ID. A module registered under multiple addresses keeps one identity; all discovered registered aliases share one wrapper. The tracer does not infer which property alias a caller used.

```sh
swift run --package-path Integrations/MLX koda-mlx trace \
  --model Models/smollm2-135m-instruct \
  --sites model.layers.0.self_attn.q_proj,model.layers.0.mlp.down_proj \
  --prompt 'The capital of France is' \
  --output Runs/my-metadata-trace.json
```

The report retains input/output shape and dtype for each call, registered aliases, observed invocation counts, IDs with no observed calls, exact model/tokenizer artifact hashes, pinned producer identity and a specification fingerprint. Calls are ordered by synchronous host return. Module IDs follow sorted registration addresses, so event order need not equal module-ID order. IDs are scoped by the run UUID, not portable storage addresses. Repeated runs can share a specification fingerprint while having different run identities.

## Evidence and completion

This is selected-site metadata, not a complete operation/dataflow graph. Coverage explicitly marks tensor values, dependencies, storage aliasing, device attribution, compiled interiors, property route and token alignment as unobserved/not retained. Tensor shapes use the supported singleton-batch rank-three contract; a sequence dimension is module-local and is not a token-position mapping. The logical output ID describes the emitted call occurrence, not an underlying buffer or mutation version. Separate module objects sharing parameter arrays remain separate modules.

The wrappers read shape/dtype and retain no activation arrays or host values in the recorder. Full inference still allocates model tensors. The native adapter performs baseline, traced and restored forwards with fresh nil caches. It explicitly evaluates the full model-logit tensor, then checks every prompt position’s full-vocabulary logits row by row (native report schema 2; historical schema 1 checks the final position only) at absolute tolerance `1e-4`. The model-output completion boundary does not establish that every recorded intermediate, including an unused expression, was evaluated. Per-event values remain unverified. Numeric parity is separate from coverage, and operation replay is explicitly unavailable for this metadata-only artifact.

`graphConstructionSeconds` measures the synchronous model call with logging; it can include any device work the model itself forces. `outputCompletionSeconds` measures the explicit logits-evaluation barrier, excluding the subsequent host row copy. Outer elapsed time includes model load and initial hashes but excludes the final rehash. These are observations, not pure GPU/CPU kernel timings or performance guarantees.

## Swift API

`NativeExperiment.trace(directory:sitePaths:prompt:limits:maximumTokens:)` returns `NativeTraceReport`. Use `report.writeNew(to:)` for validated atomic publication and `NativeTraceReport.load(from:)` for consistency checking. The loader checks input identity, coverage qualifiers, event/invocation sequences, byte accounting and parity fields. It does not authenticate authorship or rerun inference. The specification fingerprint binds model artifact hashes, producer, text/token IDs, selected paths and limits; output/timing/run UUID are outside that input fingerprint.

The independent `KodaTracing` product depends only on `KodaCore`; import it without MLX, evaluation or optimization. `TraceRecorder` accepts `TraceModule` descriptors and `TraceTensorMetadata`, checks admission before appending, and terminates through `complete()` or `abort(_:)`. It has one synchronous owner and stores only Swift metadata. A failed recorder cannot later complete. `MetadataTrace.writeNew(to:)`/`load(from:)` retain failed/cancelled diagnostic status. A cancelled task can hand the Sendable partial value to an independent diagnostic owner, rather than publishing from the cancelled task.

Native scope failures retain partial metadata and module-identity restoration evidence. `NativeTraceFailure` adds model/input provenance and optional measured all-position parity, including when capture completes but subsequent verification fails. The CLI writes a separate `<output>.failure.json` (or `--diagnostic-output FILE`) through an independent CPU owner, then exits without a completed report. Cancelled failures exit 130 (143 for SIGTERM); other errors exit 1. Discovery errors after tokenization may have no trace; validation/load errors before a native run exists can fail without a diagnostic. Capture outcome and overall verification outcome are independent. Unmeasured numerical restoration is labeled explicitly. Restore is attempted even when the task is already cancelled. Successful native reports additionally check restored numerical behavior and source-file hashes.

## Bounds and unsupported modes

Default limits are 4,096 events and 4 MiB of encoded **event** metadata; override them with `--max-events` and `--max-event-bytes`. Hard caps are 16,384 events/16 MiB event bytes. Module headers have separate bounds: 64 selected objects, 512 total alias paths, 64 aliases per object, 1,024 UTF8 bytes per path. Discovery caps depth at 128 and registration addresses at 16,384, rejecting ancestor cycles and ambiguous flattened paths. JSON read/write is capped at 20 MiB. These limits do not bound backend allocations, transient introspection/encoding overhead or process RSS.

The initial adapter supports one unpadded prompt of at most 256 tokens and float32/FP16/BF16 rank-three Linear calls. Recognized model vocabulary contracts are Llama/Qwen2/Qwen3; real-model validation includes SmolLM2’s Llama implementation and dense/4-bit Qwen2.5. Unsupported subclasses, paths and layouts fail explicitly. Record exhaustion stops further recording and fails the run when synchronous forward returns; it cannot preempt native work in the middle.

Only registered child addresses exposed through the public module API are discovered. Unregistered retained references, custom hidden traversal, asynchronous graph construction and compiled references can bypass a wrapper. An ID with no observed calls means no wrapper callback occurred; it does not prove the underlying object never executed through some other reference. Cross-thread callbacks are rejected before their arrays are inspected. There are no global hooks or background writers.

Existing activation snapshot schema 1 and its single-invocation patching guard are unchanged. Separate [invocation snapshots and patches](InvocationAndSemanticCapture.md) now provide selected-call payloads/replacement under a distinct contract. Metadata traces still provide no storage-alias/mutation analysis, backward tracing, graph reuse or graph visualization. See [the research recommendation](../Research/TorchLensAssessment.md) and [validation](Validation-MetadataTracing.md).
