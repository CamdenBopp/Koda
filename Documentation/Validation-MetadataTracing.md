# Metadata tracing validation — 2026-11-09

Koda-owned code was authored from the isolated TorchLens behavioral specification and first-party contracts. A separate fresh analyst checked only pinned MLX Swift public APIs for aliases, evaluation and training flags. The implementer read those specifications, not upstream source. No TorchLens code, Python runtime, fixtures, assets or dependency was incorporated.

## Independent tests

Final target coverage is 40 existing core tests, seven independent evaluation tests, five independent tracing tests and 28 native tests: **80 tests total**. `KodaTracing` builds with only `KodaCore`, and its test target imports only those modules.

New tests prove:

- Separate global occurrence, per-module invocation and logical output IDs; immutable CPU metadata; explicit IDs with no observed calls.
- Event/byte refusal before append, terminal failure/cancellation, valid partial diagnostic serialization and no-overwrite publication.
- Corrupt coverage, IDs, event-byte accounting, unsupported shapes/dtypes, overflow and ambiguous scope are rejected.
- Dense and 4-bit quantized shared-object aliases use one wrapper/identity, retain both registration addresses, preserve training flags and yield the same numerical result. The independent affine fixture produces 9 and 15 in two calls and a difference of 6.
- Two versus five observed repetitions, changed sequence shapes and actual call order are recorded afresh. The old repeated-call snapshot patching guard still rejects ambiguity.
- Shared non-leaf ancestors work; cycles and specialized unsupported projections fail before mutation.
- Budget errors and already-cancelled tasks restore original module identities; foreign-thread callbacks fail without recording array metadata.
- The real native report loads/re-encodes consistently; altered input identity fails its specification fingerprint check.

These validate selected module-call observations and lifecycle, not native operation/dependency coverage.

## Real model

`Runs/metadata-trace-002.json` traces the pinned BF16 SmolLM2-135M-Instruct checkpoint with `The capital of France is`, token IDs `[504,3575,282,4649,314]`. Selected paths are first-layer Q projection and MLP down projection.

| Occurrence | Module ID | Selected output | Input → output shape |
| --- | ---: | --- | --- |
| 0 | 1 | `model.layers.0.self_attn.q_proj` | `[1,5,576] → [1,5,576]` |
| 1 | 0 | `model.layers.0.mlp.down_proj` | `[1,5,1536] → [1,5,576]` |

Both call records report BF16. Each module has one invocation, and no selected module is unobserved. Encoded event metadata is **623 bytes**, excluding separately bounded headers. Baseline/traced top token is **7042**. Disabled-wrapper and restored maximum final-position logit errors are both **0**. Full model logits were explicitly evaluated; individual recorded payloads were not retained or independently replayed.

The observed construction phase was 0.00436 seconds, completion barrier 0.02248 seconds, and outer elapsed time 1.003 seconds before final rehash. MLX peak allocation was 278,449,488 bytes. These are local observations with warm caches, not a performance/working-set guarantee.

`Runs/metadata-trace-repeat-002.json` repeated the command in a fresh process. Module descriptors, event metadata/order, counts, qualifiers, artifact identity and specification fingerprint matched exactly. Run UUIDs differed. This is repeatability of observed metadata, not operation replay. The input fingerprint is `b5d3543ad413882002ad783e19f234d1c17121f326b7ae8acc6417ad5e1c192d`. The native test fixture retains the final real report independently of ignored local run files.

With `--max-events 1`, the real CLI exited 1, retained one event in the thrown partial trace, reported restored module identities and produced no requested completed report. A missing site likewise exited 1 with its specific diagnostic and no report. Existing source files/snapshot patching behavior and model hashes remain guarded by the original contracts.

## Scope

No complete operation graph, buffer alias proof, dependency validation, gradient/autograd trace, compiled-interior visibility, call-specific patching or universal model support is claimed. Coverage and replay availability remain explicitly unobserved/unavailable in the serialized artifact. See [the API and limits](MetadataTracing.md).
