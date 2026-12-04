# Complete checkpoint export

A verified accepted patch can now become a standard model directory:

```sh
./Scripts/materialize-smollm2.sh Runs/baked-expanded-001 Models/my-edited-smollm2
```

This helper is specifically for the pinned SmolLM2 example and supplies its declared Apache-2.0 license text. For another local base model, use the native command and the appropriate model license:

```sh
swift run --package-path Integrations/MLX koda-mlx materialize \
  --model Models/base --run Runs/accepted-run --output Models/new-checkpoint \
  --license /path/to/base-model-license.txt
```

`--license` is required only when the base has no recognized standalone license file. Base model cards, notices and recognized license files are retained. Supplied text is recorded and copied; the command does not determine whether that text establishes permission for a different model. It never treats Koda's MIT license as a license for model weights. Parent Koda manifests and modification notes are preserved under hash-derived names when exporting from an already materialized base.

## Publication gates

Before writing model tensors, materialization requires:

1. Exact base model/tokenizer and patch hashes.
2. Reproducible recorded scores and, for schema 3, a reproducible search/selection journal.
3. An accepted saved-patch decision under the predeclared policy.
4. Unique tensor ownership and, when present, a contained shard index matching actual tensors.
5. Exact patch/base names, shapes and storage dtypes.

The directory is assembled in an isolated sibling staging folder. Only designated tensors use patch payloads; every other tensor retains its original payload bytes. Copying never decodes floats or requantizes weights. Each output payload is independently rehashed. Untouched shards are copied and checked by whole-file hash. Shard filenames and indexes remain consistent, and their payload totals are unchanged because replacements require the same shape/dtype.

The staged directory is then independently loaded through the local model factory. Recorded candidate NLL and top-token predictions must match on all validation/audit cases. Its own baseline is now the edited model, so checking its zero self-KL would not prove equivalence; the implementation compares candidate likelihoods and predictions instead. The complete directory is renamed into place only after these checks and a final base/patch identity check.

A rejected patch returns exit 2 without publishing a directory. Invalid data, missing required license text, replay mismatch and existing destinations return exit 1. Original files are not edited. A failed staged export is removed. Task cancellation is cooperative; abrupt termination remains outside normal cleanup guarantees.

## Outputs

The standard weight files, configuration and tokenizer assets can be loaded by the same model loader as the base. The output additionally contains:

- `koda-manifest.json`: source identities, patch hash, tensor payload hashes, copied-file hashes, acceptance/replay evidence, reload agreement and measured memory/time.
- `KODA-MODIFICATIONS.md`: a prominent local-modification notice and scope of the validation.
- Original attribution plus any supplied license text.

Modified Safetensors headers also point to the modification/provenance files. No Python or downloaded model code is required.

## Swift-only serialization boundary

`KodaSerialization` is independent of MLX and third-party packages. `SafetensorsFile` validates headers/descriptors and exposes raw payload hashes. `SafetensorsOverlay.write` streams exact replacement/base byte ranges. `ArtifactHash.file` hashes in bounded chunks.

```sh
swift run koda inspect-weights --file Models/base/model.safetensors
swift run koda inspect-weights --file Models/base/model.safetensors --tensor model.layers.0.mlp.down_proj.weight
```

The parser limits headers to 16 MiB, nesting/rank to 64 and copy/hash buffers to 4 MiB. These are local resource policies, not universal format limits. Strict validation rejects duplicate/ambiguously equivalent decoded keys, noncanonical or overflowing integers, invalid UTF-8/JSON, unsupported dtypes, shape/byte disagreement, overlaps, gaps and unclaimed payload bytes. Scalar and zero-size descriptors remain distinct. The supported dtype subset is BOOL, ordinary signed/unsigned 8/16/32/64-bit integers, F16/BF16/F32/F64. FP8, sub-byte and complex types are explicitly unsupported. Swift-equivalent Unicode names are rejected rather than silently conflated.

The transfer buffer bound is not a bound on total process memory: the model verifier/reloader, tensor descriptor dictionaries, header parsing and inference workspace also consume memory. Current model-directory support uses top-level shards and basename-only index references. This is a local artifact workflow, not an authenticated publisher/signature mechanism.
