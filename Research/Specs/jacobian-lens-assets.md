# Jacobian Lens asset audit

Audited only the official `neuronpedia/jacobian-lens` Hugging Face repository at immutable revision `d2527c3cdbaa60dd4b65cbca1604921f044e989a`. The complete recursive tree contained 405 entries and no next-page link. Access was limited to repository metadata and text descriptors; no implementation code, other repositories, large tensors or pickle deserialization was accessed. No local cached checkpoint was inspected.

## Decision

There is no asset for SmolLM2-135M-Instruct, Qwen2.5-0.5B-Instruct or Qwen3-0.6B at this revision. None can be bound to Koda’s exact cached checkpoints. Model family, model name or matching dimensions cannot supply that missing evidence. This audit supplies provenance requirements for independent fitting; it does not establish supplied-model compatibility.

## Small-model inventory

The catalog includes folder labels up to 2B, as a discovery boundary rather than a measured parameter count. All entries below are `.pt` lens maps. Sizes and SHA-256s are reported by the official tree API, not verified by downloading payloads. Full digests and extracted descriptor metadata are in the adjacent JSON artifact.

| Folder | Methods | Jacobian map bytes | Jacobian SHA-256 | Prompts used | Declared map license |
|---|---|---:|---|---:|---|
| pythia-70m-deduped | jlens | 2624492 | `96385b7a44000fe4682bf0957b2ce9f1639333833d71620f27ba9bb29bbaba3d` | 1000 | Apache-2.0 |
| gpt2-small | jlens | 12980477 | `d1800a1335ada089ef2e1ec0e4bd4d5bd61e6011eacc31f8618fdb3d10aae762` | 277 | Apache-2.0 |
| gemma-3-270m | jlens | 13932645 | `5a14d0a2779c538bf09c34518357bec595a0ca9d9ad27992ecc641469fc5d439` | 302 | Gemma terms/policy |
| gemma-3-270m-it | jlens | 13932714 | `3f032617e3f87aa89bd51612c33c090802c04ac67d6e5b99b64d681130907b8e` | 278 | Gemma terms/policy |
| gemma-3-1b | jlens | 66363652 | `39f61074bfdb7c896b5027612a21e9648ca348d6516f0fbdbca6e5690c8b1ab1` | 467 | Gemma terms/policy |
| gemma-3-1b-it | jlens | 66363652 | `7810e50cd83a6a30bfd66e615a6590dcd0f3e92db76e9f831dda95936c20c8a7` | 460 | Gemma terms/policy |
| qwen3.5-0.8b | jlens, jpp | 48242373 | `aa26b68ed73cf903280dbd8d1806f4ed8580aad205f396a5c997ee19259c9b48` | 233 | Apache-2.0 |
| dolos-1.5b | jlens, jpp, rlens | 127412070 | `7b29ee119e3f726474ec0573d80dc91fec84ab09161e6f5d7a6553224c43a5b7` | 64 | Apache-2.0 |
| qwen2.5-1.5b-it | jlens, jpp, rlens | 127412433 | `4de3428b6e7af61ced6a868e31db700c05c015929cfa656276c0a5eb3d78d5ef` | 64 | Apache-2.0 |
| qwen3-1.7b | jlens | 226501315 | `6fcc79011bd921ffd87612255e2e99950a124fa519470ee44ebaf161c39be9d6` | 466 | Apache-2.0 |
| gemma-2-2b | jlens | 265429159 | `837219484bdcce54495bccb34b45cf1a48f41044bdb3eac59028c2d20d8c8d64` | 454 | Gemma terms/policy |
| gemma-2-2b-it | jlens | 265429252 | `48d3e83cb53805340a0b036399a7673bbd428e95cfec7201e51629e91512e6df` | 337 | Gemma terms/policy |
| qwen3.5-2b | jlens, jpp | 192946315 | `69e02a9794c340da7a69cfaa1638c0267192f25a64e7f4fa23f3021e72393c82` | 283 | Apache-2.0 |
| qwen3.5-2b-pt | jlens | 192945948 | `df64711d203b6c431a996a38f9e2b8b15124f4e277412cedaac95567ca52f818` | 335 | Apache-2.0 |

Each JSON asset entry includes the `.pt` path, exact bytes, Git blob ID, HF LFS SHA-256, Xet hash, pinned configuration URL, observed configuration-text SHA-256, and extracted fit fields. J++ and R-Lens remain separately classified; they are not interchangeable method labels.

## Serialization and artifact-license scope

The model card describes a PyTorch dictionary holding fp16 square maps by source layer, layer/width/prompt fields and provenance. The declared readout applies the model’s final normalization and LM head after transport. This schema was not validated against binary contents. The repository’s safetensors tag does not establish safetensors Jacobian maps: the small-folder safetensors are separately cataloged oracle adapters. Their local license files contain Apache-2.0 terms.

The root license section explicitly addresses derived lens files, rather than merely licensing code. It declares Apache-2.0 for the non-Gemma small folders and Gemma terms plus its prohibited-use policy for Gemma 2/3. A Gemma NOTICE confirms that scope and says base-model weights are excluded. Converted Qwen2.5/Dolos CREDIT files also state Apache-2.0. This is verified as the repository’s artifact-license declaration; upstream legal accuracy and corpus-text rights were not independently established.

## Binding and fit metadata

Ordinary small Jacobian descriptors identify the nominal HF model, a bfloat16 CUDA fit, sequence length 128, batching and stopping settings, and a WikiText-103 raw training recipe with text-field/max-character controls. Actual fitted prompt counts vary as tabulated. Their null target layer relies on the card’s final-block default. Several environment blocks were backfilled and explicitly acknowledge that the original environment was not recorded; some later fits do record a fitting-code commit, which still does not identify model weights.

Converted Qwen2.5-1.5B and Dolos files identify a source lens revision and digest, 64 prompts, target block 27, source blocks 0–26, block-output capture, no stream reduction, and float16 conversion error. Their dataset config/split details are null. Qwen3.5-0.8B J++ records 96 prompts, target block 23, source blocks 0–22 and similar capture metadata. Exact per-method values are retained in JSON. These are descriptor observations; payload provenance is not independently confirmed.

## Explicit unknowns

- No corresponding asset exists for any of the three requested models at this revision.
- Inspected small-model descriptors do not pin a base-model commit or weight file digest. A lens source-repository revision identifies the source lens, not the base checkpoint.
- No tokenizer revision, tokenizer file digests, vocabulary/added-token identity, chat template identity or tokenized-prompt fingerprint is recorded in the inspected descriptors.
- No dataset commit, content digest, row IDs, complete prompt list, shuffle seed, tokenization options or exact token sequence fingerprint is recorded in the inspected descriptors. Converted-fit dataset config/split/text-field/max-chars are null.
- Ordinary Jacobian YAMLs record bfloat16 fit dtype but not separate accumulation dtype. Converted-fit YAMLs record float16 artifact dtype and quantization error; original forward/fit and accumulator dtype are not pinned there.
- For ordinary Jacobian YAMLs, target_layer is null; the model card declares final-block targeting. Capture point and stream reduction fields are absent there. No payload provenance was read. Converted fits explicitly declare block_output and no stream reduction.
- The precise estimator, normalization/averaging convention, padding/attention masking, per-token sampling and final norm implementation are not established by these data descriptors alone. Method names, row batching and some filters are recorded, but no implementation was inspected.
- No statement in the inspected repository grants a corpus-text license or establishes the underlying corpus redistribution terms. Base model licenses are asserted by the repository but were not independently checked against other repositories or external legal pages.
- Map keys, shapes, finite values and serialization safety are unverified because no tensor payload was downloaded or deserialized. API-reported SHA-256s were not recomputed from payloads.
- No local model/cache files were read. Compatibility cannot be concluded from matching family names, residual width or model IDs; weight/tokenizer/site/dtype/estimator/corpus identity remains required.

## Pinned evidence

- [Model card and artifact-license section](https://huggingface.co/neuronpedia/jacobian-lens/blob/d2527c3cdbaa60dd4b65cbca1604921f044e989a/README.md).
- [Complete file tree API](https://huggingface.co/api/models/neuronpedia/jacobian-lens/tree/d2527c3cdbaa60dd4b65cbca1604921f044e989a?recursive=true&expand=false&limit=1000).
- [Gemma NOTICE](https://huggingface.co/neuronpedia/jacobian-lens/blob/d2527c3cdbaa60dd4b65cbca1604921f044e989a/gemma-3-270m/NOTICE).
- [Representative ordinary fit descriptor](https://huggingface.co/neuronpedia/jacobian-lens/blob/d2527c3cdbaa60dd4b65cbca1604921f044e989a/gpt2-small/jlens/Salesforce-wikitext/config.yaml).
- [Representative converted Jacobian descriptor](https://huggingface.co/neuronpedia/jacobian-lens/blob/d2527c3cdbaa60dd4b65cbca1604921f044e989a/qwen2.5-1.5b-it/jlens/Salesforce-wikitext/config.yaml).
- [Converted Jacobian credits](https://huggingface.co/neuronpedia/jacobian-lens/blob/d2527c3cdbaa60dd4b65cbca1604921f044e989a/qwen2.5-1.5b-it/jlens/Salesforce-wikitext/CREDIT.md).

The JSON `sources` list pins every text descriptor consulted with an observed SHA-256. External links present inside those descriptors were not followed.
