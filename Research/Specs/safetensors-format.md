# Safetensors file-format boundary specification

Researched 2026-11-08. Official `huggingface/safetensors` redirects to `safetensors/safetensors`; the original remote resolves to commit **9f28a045421516b2167a5619bd95f6675358263d**, dated 2026-11-05. License: **Apache-2.0**. This document is an original behavioral specification for an independent reader/writer; it contains no upstream implementation or translated implementation. Only the official repository and its included documentation/public API declarations were consulted. No builds or weight downloads were performed.

Pinned sources:

- [README: Format, Notes, Benefits](https://github.com/safetensors/safetensors/blob/9f28a045421516b2167a5619bd95f6675358263d/README.md)
- [Public TensorInfo, Dtype, and error contracts](https://github.com/safetensors/safetensors/blob/9f28a045421516b2167a5619bd95f6675358263d/safetensors/src/tensor.rs)
- [Metadata parsing documentation, including shard-index examples](https://github.com/safetensors/safetensors/blob/9f28a045421516b2167a5619bd95f6675358263d/docs/source/metadata_parsing.mdx)
- [Supplemental JSON schema](https://github.com/safetensors/safetensors/blob/9f28a045421516b2167a5619bd95f6675358263d/docs/safetensors.schema.json)
- [License](https://github.com/safetensors/safetensors/blob/9f28a045421516b2167a5619bd95f6675358263d/LICENSE)

## Physical layout and header

For file size `F`, the first eight bytes encode unsigned 64-bit little-endian header byte length `N`. The next exactly `N` bytes are UTF-8 JSON. The remaining `D = F - (8 + N)` bytes are the tensor data buffer. Thus data-buffer byte zero is absolute file byte `8 + N`. Length counts UTF-8 bytes, including any header padding, not Unicode characters.

The first header byte must be `{` (0x7B): no BOM, leading whitespace, or top-level array. A JSON object may be followed by space bytes (0x20) inside the declared header. Emit spaces for padding. Padding is part of the header, never a gap in the data buffer. The documented format does **not** impose a separate rule that `N`, `8 + N`, or every tensor offset must be divisible by eight. Writers may pad the header for alignment; readers should not invent a mandatory eight-byte alignment requirement.

The root object maps tensor names to descriptors. `__metadata__` is reserved for an optional object whose keys and values are strings; arbitrary JSON values there are invalid. It is not a tensor and stores no payload. Each tensor descriptor has `dtype` (string), `shape` (array of dimensions), and `data_offsets` (exactly two offsets). The public API represents dimensions and offsets as nonnegative machine-sized integers. For Koda's strict boundary, require exactly these three descriptor fields; unknown descriptor fields are rejected rather than interpreted. This is consistent with the supplemental schema, though not a claim that every upstream parser rejects extra fields.

Duplicate object keys are forbidden. Check decoded key identity, so `"a"` and `"\u0061"` collide. Do this before any ordinary dictionary conversion can silently replace an earlier value. Apply it at root, descriptor, and metadata levels. Do not Unicode-normalize distinct names.

## Numeric correctness and bounded parsing

Dimensions and offsets must be exact nonnegative integers. Never pass them through binary floating-point: integers above `2^53` cannot all survive that conversion. Parse/retain an exact integer representation, reject overflow when converting to the supported file-offset/index type, and check all arithmetic (`8 + N`, subtraction, dimension products, bit/byte counts, and absolute range bounds).

The README expressly delegates obscure JSON spellings to `serde_json` and does not promise a complete language-independent numeric grammar. Koda should emit and accept the conservative canonical integer spelling `0` or a nonzero decimal digit followed by decimal digits. Reject negative values, `-0`, fractions, exponent spellings, quoted numbers, booleans, nulls, leading plus signs, and illegal leading zeros. This lexical restriction is an explicit Koda compatibility policy; it may reject obscure spellings a particular upstream version tolerates. Strings still follow valid UTF-8 JSON escape rules; reject malformed UTF-8, invalid escapes, unpaired surrogate escapes, trailing garbage, and truncated JSON.

The README documents a 100 MB header cap; the pinned public API contract identifies the cap as **100,000,000 bytes**. Reject a larger `N` before allocating/parsing it. Check that the file contains all eight prefix bytes and the full declared header. Apply checked address arithmetic even when an input length fits UInt64. A smaller local resource cap is a product policy, not a format fact.

The supplemental JSON schema is **not an authoritative complete validator**: it omits `BF16`, `BOOL`, and newer dtype tokens; its size limit is a 48-bit CPU assumption, and its offset-array shape is not a complete exact-two-item validation. Do not infer acceptance of arbitrary `F128`, `U256`, etc. from its regex. Do not adopt its 48-bit limit as a universal file-format requirement.

## Shapes, dtype widths, and byte ranges

Tensors are densely packed in C/row-major order with little-endian element representation. No strides, compression, or per-tensor payload header is specified. `shape: []` is one scalar element (empty product is one), not an empty tensor. A shape with a zero dimension, such as `[2, 0, 9]`, has zero elements and zero payload bytes. Its descriptor must still be retained. An empty shape array, a zero dimension, and a root object containing no tensors are different cases.

Pinned public dtype vocabulary and widths:

| Tokens | Bits per element | Boundary consequence |
| --- | ---: | --- |
| `BOOL` | 8 | One byte per boolean, not a bit-packed tensor |
| `U8`, `I8` | 8 | Unsigned/signed byte |
| `U16`, `I16` | 16 | Unsigned/signed integer |
| `U32`, `I32` | 32 | Unsigned/signed integer |
| `U64`, `I64` | 64 | Unsigned/signed integer |
| `F16`, `BF16` | 16 | Distinct floating types; BF16 is not F16 |
| `F32` | 32 | Floating point |
| `F64` | 64 | Floating point |
| `C64` | 64 | Complex, two 32-bit components |
| `F8_E5M2`, `F8_E4M3`, `F8_E8M0`, `F8_E4M3FNUZ`, `F8_E5M2FNUZ` | 8 | Separate float tokens; preserve spelling |
| `F4` | 4 | Sub-byte packing/alignment required |
| `F6_E2M3`, `F6_E3M2` | 6 | Sub-byte packing/alignment required |

A minimal overlay may explicitly support only its chosen byte-sized dtype subset, but must report unsupported tokens rather than guess widths. Unknown tokens are not safely copyable if their shape/byte-size relationship cannot be validated. The documentation does not fully define sub-byte lane packing or all float encodings; independent numeric decoding of these types needs an additional specification. Raw whole-range copying does not require numerical decoding. Do not claim support for arbitrary sub-byte slices based on this note.

For byte-sized dtype width `w`, required byte count is `product(shape) × w / 8`. For the pinned sub-byte widths, the total bit count must describe whole stored bytes; do not silently round a malformed tensor size up. Reject arithmetic overflow. Handle zero dimensions without accidentally making a zero-element tensor allocate storage; still validate all dimensions' representability.

For `data_offsets: [B, E]`, `B` is inclusive and `E` exclusive, both relative to the data buffer. Require `0 ≤ B ≤ E ≤ D` and `E - B` equal the required payload byte count. Absolute payload range is `[8 + N + B, 8 + N + E)`. A zero-element tensor has `B == E`; a scalar requires one element's bytes. Header member order is not tensor storage order.

All nonempty ranges together must partition the **entire** data buffer: no overlaps, no holes, and no unindexed trailing bytes. The first occupied range begins at zero and the final end equals `D`. A file with no tensors (or only zero-byte tensors) therefore has an empty data buffer. Zero-byte entries consume no data and may share a valid boundary. For an independent strict overlay, accept them at partition boundaries; reject a zero-byte entry placed inside another tensor's payload. This last boundary convention makes empty entries unambiguous and is a conservative policy consistent with contiguous indexing, rather than an independently stated rule in the README.

Tensor numerical values are not validated by the format. NaNs and infinities may occur in floating payloads. Preserve all bits when copying, including NaN payloads, signed zero, and non-target integer/bool payloads. The consulted prose does not specify a universal validation rule for boolean byte values; do not invent one for raw preservation.

## Consequences for a streaming overlay

After validating the complete header and all ranges, an untouched tensor may be preserved by copying its exact byte interval in bounded chunks. Do not decode and re-encode its values, change its dtype, or remove empty descriptors. Preserve names, shapes, dtype tokens, and string metadata. For tensors whose values change, write exactly the validated byte count in the original supported dtype unless a deliberate output conversion also updates dtype/shape/offsets.

Output offsets describe the **new** output buffer; recompute them when output ordering or sizes change. Serialize the new JSON header, count its UTF-8 bytes including chosen space padding, write the eight-byte little-endian length, then the header and contiguous payload. Do not retain obsolete absolute file addresses. Exact byte identity of an untouched tensor is a useful acceptance criterion even when header ordering or offsets change. These are original engineering consequences of the documented layout, not an upstream algorithm.

## Shard-index scope

The included metadata documentation shows the separate `model.safetensors.index.json` convention: `weight_map` maps tensor names to shard filenames; an example also has `metadata.total_size`. Each shard has its own independent safetensors header and local data-buffer-relative offsets. The index is ordinary separate JSON, not part of a safetensors file header, and its metadata is not the header's string-only `__metadata__` map.

That document is an illustration, not a complete normative index specification. It does not fully prescribe filename safety, duplicate/cross-shard ownership checks, extra index fields, exact `total_size` accounting, or transaction semantics. Do not claim those rules are established by this repository. For a local overlay, independently validate index names and every referenced shard; require each mapped tensor to exist in its named shard, reject ambiguous duplicate ownership and paths escaping the intended artifact directory, and preserve/reconcile the index with actual output tensors. Treat these as Koda policy. Do not treat filenames' numeric suffixes as the source of ownership.

## Original synthetic validation scenarios

These are newly devised format tests, not copied upstream fixtures; no model weights are needed.

1. **BF16 scalar + empty integer tensor:** A BF16 `shape: []` at `[0,2]` and an I64 `[3,0]` at `[2,2]`, followed by exactly two data bytes, is valid. The BF16 scalar must not be mistaken for F16 or zero elements; preserve the empty descriptor.
2. **UTF-8 byte length:** A tensor name containing `é` makes character count differ from UTF-8 byte count. Prefix `N` must use the byte count. Test both compact JSON and space-padded JSON, including an `N` that is not divisible by eight.
3. **Exact numeric boundary:** A declared offset `9007199254740993` must retain that exact value and fail bounds for a tiny file; it must never become `9007199254740992`. Also reject `1.0`, `1e0`, `true`, and `"1"` under the stated strict policy.
4. **Decoded duplicate keys:** Repeat the same tensor using `"a"` and `"\u0061"`; reject before dictionary construction. Repeat `dtype` and metadata keys separately to cover nested objects.
5. **Coverage:** Two U8 tensors `[0,2]` and `[3,4]` leave a hole; `[0,3]` and `[2,4]` overlap; `[0,2]` with three payload bytes leaves trailing data. Reject all three. Accept header keys in reverse storage order when ranges otherwise partition the buffer.
6. **Zero-size placement:** Accept zero-byte tensors at zero, an inter-tensor boundary, and the final end. Reject a zero-byte tensor at byte one inside an occupied `[0,2]` range under the stated boundary policy.
7. **Framing and overflow:** Reject a seven-byte file, an all-ones length prefix, an incomplete header, invalid UTF-8, a BOM before `{`, a valid JSON object followed by nonspace junk, and dimensions whose checked required byte count overflows.
8. **Size/type mismatch:** An F32 `[2,3]` needs 24 bytes; reject a 23- or 25-byte range. An F4 `[1]` cannot silently consume a rounded-up byte. Reject unknown `F128` even though the supplemental schema regex appears to allow it.
9. **Opaque preservation:** Populate a synthetic F32 tensor with chosen NaN/infinity/signed-zero bit patterns and separate BOOL/integer tensors. Reorder header entries or other tensors, then compare each untouched output payload byte-for-byte.
10. **Shard mapping:** Two tiny independent shards each use local `[0,2]` offsets. The same local offset in different shards is valid. Reject an index entry naming an absent tensor or a path outside the artifact directory under the stated local policy.
