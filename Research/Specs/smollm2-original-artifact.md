# SmolLM2-135M-Instruct original artifact

Reviewed 2026-11-07. Scope: only `HuggingFaceTB/SmolLM2-135M-Instruct` on huggingface.co. No upstream implementation source was downloaded or executed. The repository model card was treated as documentation; its executable examples were not run. Model weights were inspected only as safetensors metadata and hashed.

## Provenance and local cache

- Repository: https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct
- Exact revision: `12fd25f77366fa6b3b4b768ec3050bf629380bac`.
- Revision discovery: https://huggingface.co/api/models/HuggingFaceTB/SmolLM2-135M-Instruct
- Pinned file inventory: https://huggingface.co/api/models/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac?recursive=false&expand=false
- Pinned download URL pattern: `https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/12fd25f77366fa6b3b4b768ec3050bf629380bac/{filename}`.
- Local cache: `~/Koda/Models/smollm2-135m-instruct/`; project `.gitignore` contains `Models/`.
- Seven requested artifacts total **271,177,292 bytes**. A saved `pinned-tree.json` adds 2,117 bytes; complete cache is **271,179,409 bytes**, below the 350 MB cap.
- All downloads succeeded anonymously through public pinned resolve URLs. No credentials, Python, model execution, remote custom code, alternate repository, or conversion was used.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `model.safetensors` | 269060552 | `5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c` |
| `config.json` | 861 | `8eb740e8bbe4cff95ea7b4588d17a2432deb16e8075bc5828ff7ba9be94d982a` |
| `tokenizer.json` | 2104556 | `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c` |
| `tokenizer_config.json` | 3764 | `4ec77d44f62efeb38d7e044a1db318f6a939438425312dfa333b8382dbad98df` |
| `special_tokens_map.json` | 655 | `2b7379f3ae813529281a5c602bc5a11c1d4e0a99107aaa597fe936c1e813ca52` |
| `generation_config.json` | 132 | `87b916edaaab66b3899b9d0dd0752727dff6666686da0504d89ae0a6e055a013` |
| `README.md` (model card) | 6772 | `4f97533ad95b1b2fea15fbc075c01b94578ebdd7c8138888fa43fa3abd530dc4` |

The locally calculated model SHA-256 equals the pinned inventory's LFS SHA-256. Exact byte counts also match that inventory.

## License evidence and limits

Pinned model card: https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/blob/12fd25f77366fa6b3b4b768ec3050bf629380bac/README.md

Its front matter declares `license: apache-2.0`, and its License section links to Apache License 2.0. The pinned repository inventory contains no standalone LICENSE or NOTICE file. Therefore the unmodified model card is the locally retained repository license evidence; no absent license file was invented or substituted. The linked external license site was not inspected as part of this isolated review. Distribution still needs the applicable full Apache 2.0 license text and any required attribution/notice handling. This report establishes what the repository declares, not a legal clean-room guarantee or independent training-data rights audit.

## Configuration and weight dimensions

Pinned configuration: https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/blob/12fd25f77366fa6b3b4b768ec3050bf629380bac/config.json

| Property | Value |
| --- | --- |
| Architecture / model type | `LlamaForCausalLM` / `llama` |
| Hidden layers | 30 |
| Hidden dimension | 576 |
| Intermediate dimension | 1536 |
| Query / key-value heads | 9 / 3 |
| Head dimension (576 / 9) | 64 |
| Maximum positions | 8192 |
| Vocabulary | 49152 |
| Hidden activation | SiLU |
| RMS normalization epsilon | 0.00001 |
| RoPE theta | 100000 |
| RoPE interleaving / scaling | false / null |
| Attention / MLP bias | false / false |
| Attention dropout | 0.0 |
| Tied input/output embeddings | true |
| Declared weight precision | bfloat16 |
| BOS / EOS / PAD IDs | 1 / 2 / 2 |

Safetensors metadata independently confirms 272 tensors, all BF16, totaling **134,515,008 stored parameters**. Its JSON header occupies 30,528 bytes and metadata declares `format: pt`. No separate `lm_head.weight` is stored, consistent with the configured tied embeddings. Tensor shape inventory follows; it describes the public artifact format rather than upstream implementation structure. Layer-index pattern `i` ranges from 0 through 29.

| Tensor name | Shape |
| --- | --- |
| `model.embed_tokens.weight` | [49152, 576] |
| `model.layers.i.input_layernorm.weight` | [576] |
| `model.layers.i.post_attention_layernorm.weight` | [576] |
| `model.layers.i.self_attn.q_proj.weight` | [576, 576] |
| `model.layers.i.self_attn.k_proj.weight` | [192, 576] |
| `model.layers.i.self_attn.v_proj.weight` | [192, 576] |
| `model.layers.i.self_attn.o_proj.weight` | [576, 576] |
| `model.layers.i.mlp.gate_proj.weight` | [1536, 576] |
| `model.layers.i.mlp.up_proj.weight` | [1536, 576] |
| `model.layers.i.mlp.down_proj.weight` | [576, 1536] |
| `model.norm.weight` | [576] |

## Tokenizer and generation contract

The tokenizer artifact specifies BPE with 49,152 vocabulary entries and 48,900 merges. It has no normalizer or post-processor. Pre-tokenization first separates individual digits and then applies ByteLevel splitting with no prefix space. Decoding uses ByteLevel. Tokenizer metadata names `GPT2Tokenizer`, sets model maximum length 8192, and disables tokenization-space cleanup.

Special token IDs: unknown/end-of-text is 0 (`<|endoftext|>`), beginning-of-message is 1 (`<|im_start|>`), and end-of-message is 2 (`<|im_end|>`). Padding shares ID 2. The tokenizer additionally marks IDs 3–16 as special repository/notebook delimiters; consult the retained JSON for their complete literal inventory.

The declared chat protocol serializes each message as beginning-of-message, role, newline, message content, end-of-message, newline. If the first message lacks the system role, its template inserts the model's default system message. If requested, a final beginning-of-message plus assistant role and newline opens the generation response. This is an observable formatting description; no Jinja implementation was copied into Koda source.

`generation_config.json` supplies BOS/EOS/PAD IDs 1/2/2 and declares that it originated from model configuration. It does not specify temperature, sampling, maximum new-token count, or a benchmark protocol. Inference correctness and practical speed have not been tested by this artifact review.
