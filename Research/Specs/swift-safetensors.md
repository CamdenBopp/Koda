# swift-safetensors assessment

## Provenance and scope

Reviewed 2026-11-07. Canonical match: [jkrukowski/swift-safetensors](https://github.com/jkrukowski/swift-safetensors), Swift package/product `Safetensors`, authored by Jan Krukowski. Its documented Core ML reads, metadata writes, and sharded builder export match the requested project; no material identity ambiguity found. Clone: `/tmp/koda-research/safetensors`. Inspected revision `3852f0bd561071588361c26c49c016d344234c60`, tagged `0.1.1`; commit dated 2026-02-06. README installation example still names `0.0.8`; pin the reviewed revision/tag rather than infer capabilities from that example. No other repository was inspected.

[License](https://github.com/jkrukowski/swift-safetensors/blob/3852f0bd561071588361c26c49c016d344234c60/LICENSE.md): MIT, copyright 2024 Jan Krukowski. Distributed copies or substantial portions must retain its copyright and permission notice; preserve the full license in third-party notices if adopted. No separate NOTICE file or package dependencies were present. This assessment contains behavioral conclusions and public API names, no implementation snippets or translations. Static review only: no build, execution, benchmark, or independent interoperability test was performed.

## Public integration surface

`Safetensors.read(at:)` and `decode(_:)` return `ParsedSafetensors`. That exposes `keys`, optional string-to-string `metadata`, and `tensorData(forKey:)` describing dtype, shape, and byte offsets. Keys include `__metadata__` when present, so callers must filter it before enumerating tensors.

Typed materialization APIs are `array(forKey:)`, `mlMultiArray(forKey:noCopy:)`, `mlShapedArray(forKey:noCopy:)`, `mlTensor(forKey:noCopy:)`, and, with Swift 6.2/new OS support, `inlineArray(forKey:)`. Copies are the default; Swift arrays always copy. Core ML no-copy results require the parsed file owner to remain alive. Do not expose mutable views onto mapped checkpoint data or assume the returned tensor retains its owner.

`Safetensors.encode(_:metadata:maxShardSizeInBytes:)` returns `EncodedSafetensors.single(Data)` or `.sharded(ShardedData)`; `write` writes it. `SafetensorsBuilder` offers `addTensor`, `withMetadata`, `withMaxShardingSize`, `encode`, and `write`. `SafetensorsEncodable` and `AnySafetensorsEncodable` allow independent payload adapters. Built-in writing conformances cover `MLMultiArray` and `MLShapedArray`; neither ordinary Swift arrays nor `MLTensor` has a built-in writing conformance.

`readFromIndex(at:)` and `decodeIndex(_:)` read an index. `ParsedSafetensorsIndex` exposes `weightMap`, optional total-size metadata, and per-key shard or tensor-descriptor loading. Callers materialize values from the returned parsed shard. There is no integrated whole-model loader or shard cache.

Manifest floors: macOS 13/iOS 16/tvOS 16/watchOS 9/visionOS 1; Swift 6 manifest plus a Swift 5.9 alternative. Core ML adapters are conditionally compiled. MLTensor needs Swift 6 and macOS 15/iOS 18-era OS versions. InlineArray needs Swift 6.2 and macOS/iOS 26-era OS versions. F16 support excludes Intel macOS/Catalyst, and certain Core ML F16 writes have additional Swift/OS gates.

## Type, safety, and export limits

Recognized tags: F64/F32/F16, signed and unsigned integers at 8/16/32/64 bits, BOOL. Unknown tags can be parsed as descriptors, but normal materialization rejects them. No built-in BF16, FP8, packed low-bit, sparse, or quantized tensor interpretation exists. Core ML multi/shaped arrays support F64/F32/F16/I32; MLTensor supports F32/F16/I32/U32/I16/U16/I8/U8/BOOL, excluding F64/I64/U64. Typed array reads require exact scalar type; they do not cast.

Parsing checks header presence/JSON and contiguous buffer coverage. It does not comprehensively validate nonnegative ordered ranges, nonnegative dimensions, shape-product/byte-length agreement, arithmetic overflow, or safe allocation limits. An empty tensor dictionary is rejected. Unknown dtypes remain descriptor-readable. The tests even accept a scalar shape with zero payload; this must not define Koda's shape semantics. Untrusted or inconsistent inputs can reach pointer-oriented APIs; an independent validation boundary is required. Custom encodable payloads can also supply inconsistent size/shape/type declarations without comprehensive checks. No-copy and unaligned payload access need separate lifetime/alignment validation. Header sizes and payloads use host representation, so portable little-endian behavior is not explicitly enforced.

Sharding keeps tensors whole, groups by payload size, allows a tensor larger than the requested threshold to occupy its own oversized shard, and excludes header/metadata overhead from that threshold. All shards are encoded into memory before writing; this is unsuitable as a bounded-memory multi-gigabyte exporter. Ordering is not specified or byte-reproducible. Writes are sequential, without a transaction/rollback contract. A nonpositive shard size triggers a precondition rather than a recoverable error.

For `model.safetensors`, output shards follow `model-00001-of-000NN.safetensors`, but the index is `model.index.json`, whereas common consumers discover `model.safetensors.index.json`. Index metadata records payload bytes only; custom metadata is repeated in shards rather than preserved as arbitrary index metadata. Index references are appended to a base directory without an explicit containment check or cross-shard integrity validation. Treat externally supplied paths as untrusted.

## MLX bridge implication and adoption

There is no MLX dependency or direct MLXArray API. Any bridge must define dtype preservation, contiguous row-major bytes, shape validation, synchronous materialization, ownership, and copying. A custom encodable adapter is possible, but cannot add BF16 support to existing typed reads. Packed quantized weights require a higher-level convention for scales, biases, grouping, and metadata; saving raw integers alone is insufficient. These are integration requirements, not conclusions from inspecting an MLX implementation.

Recommendation: optional MIT dependency for small, trusted Core ML interchange after interoperability tests, with a narrow adapter boundary. Do not make it Koda's default large-model serializer or security boundary as reviewed. Prefer an independently specified serializer/export coordinator when BF16, strict validation, bounded memory, deterministic artifacts, or atomic model export is required. Reuse public format behavior and tests, not this implementation's omissions.

## Independent requirements and synthetic scenarios

Specify UTF-8 JSON headers with an explicit little-endian 64-bit length; validated dense row-major payloads; string metadata; supported dtype table including any required BF16; checked integer arithmetic; exact tensor byte counts; bounded header/allocation sizes; disjoint complete ranges; explicit scalar/zero-dimension behavior; reserved metadata names; and deterministic tensor ordering. Define safe unknown-type handling and reject unsupported conversions without silent precision changes. For sharded output, define conventional discovery names, complete unique weight maps, relative contained paths, payload total semantics, oversized-tensor policy, bounded-memory writes, and atomic publication of the final index.

Use original synthetic fixtures: F32/F16/integer/BOOL round trips; BF16 exact-bit preservation; NaN/infinity/signed zero; scalar, zero-dimension and empty collections; Unicode and underscore-heavy names/metadata; rejected type mismatch; odd header alignment; malformed lengths/ranges/overlaps/gaps, overflow and shape-byte disagreement; reserved-name collision; unknown dtype; no-copy owner lifetime; noncontiguous Core ML inputs; threshold-exact/mixed/oversized/zero-byte sharding; one-shard and empty export; missing/duplicate/unmapped weights; traversal index references; interrupted writes and overwrite recovery. Cross-read/write these fixtures with an independently selected format implementation before adoption. Such independent software was not inspected in this task.

Unknowns: current platform compilation, noncontiguous Core ML serialization correctness, real memory peaks, alignment guarantees, official-reader acceptance of emitted files, and no-copy lifetime behavior remain unverified.
