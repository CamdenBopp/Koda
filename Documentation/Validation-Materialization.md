# Complete checkpoint validation — 2026-11-08

**36 tests pass: 24 core + 12 native.** All relevant processes completed with exit 0. Coverage now includes strict Safetensors framing/integers/duplicate keys, scalar and empty tensors, exact values above 2^53, depth and storage bounds, opaque BF16/F32 bit preservation, metadata policy, interrupted-copy cleanup, shard containment/ownership, acceptance gates and candidate-versus-new-baseline reload semantics.

## Real checkpoints

| Case | Payload evidence | Independent reload |
| --- | --- | --- |
| Nonzero accepted edit, one file | 272 tensors verified; 271 exact to base, one exact to accepted patch | NLL difference 0; predictions match |
| Two-shard unchanged control | Changed shard: 136 payloads verified; untouched shard: whole-file hash exact; all 272 equal base | NLL difference 0; predictions match |
| Re-export from materialized base | All 272 payloads equal the parent model; parent manifest, modification note and supplied license retained | NLL difference 0; predictions match |

The two-shard fixture was created independently with Python's standard library by copying exact source tensor byte intervals into two files and writing a standard index. That diagnostic generator never loaded model code and is not a runtime/build dependency. A separate standard-library payload-hash oracle confirmed all tensor shapes, dtypes and payload hashes against base-or-patch, including the re-export control. The original checkpoint's whole-file SHA-256 remained `5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c`.

Negative CLI checks: policy rejection returned 2; corrupt patch, missing required license text and existing destination returned 1. None published/overwrote a model directory. The original dependency-free reference CLI also completed unchanged.

## Local evidence

- [Nonzero complete checkpoint manifest](../Models/smollm2-koda-001/koda-manifest.json).
- [Two-shard control manifest](../Models/smollm2-koda-sharded-001/koda-manifest.json).
- [Re-export control manifest](../Models/smollm2-koda-child-001/koda-manifest.json).
- [Independent payload audit](../Runs/materialization-independent-evidence.json).

The finalized two-shard path used a 4 MiB transfer buffer, completed in 4.37 seconds excluding compilation, and measured 397,803,520 bytes peak process RSS. Re-export measured 393,625,600 bytes. These are observations for the 135M example, not universal memory limits or throughput claims. The initial nonzero export before per-chunk autorelease pooling measured 1,393,721,344 bytes; it used more evaluation cases and is not a controlled memory comparison.

The complete model directory is independently loadable through the same local MLX model factory, with original config/tokenizer assets and attribution retained. Evaluation remains limited to the recorded first-continuation-token cases; model-quality generalization is not established. See [materialization usage and boundaries](Materialization.md).
