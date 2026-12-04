# Qwen2.5 small dense artifact and local quantization input

Reviewed 2026-11-09. Scope: only the public [Qwen/Qwen2.5-0.5B-Instruct repository](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), its own Hugging Face API entry, and pinned asset bytes. No other models, implementation repositories, remote model code, Python, or packages were used. This is a data/provenance report, not a runtime implementation or model-quality validation.

## Exact source and downloads

Pin **`7ae557604adf67be50417f59c2c2f167def9a775`**, returned by the [model API](https://huggingface.co/api/models/Qwen/Qwen2.5-0.5B-Instruct?blobs=true). The API reports public, ungated access and last modification `2024-09-25T12:32:56.000Z`. Use this immutable [tree](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775), never `main`, for reproducibility.

Download URL rule: `https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/7ae557604adf67be50417f59c2c2f167def9a775/<filename>`.

The adjacent [machine-readable manifest](../Artifacts/qwen2-small-artifact-manifest.json) records exact byte counts and SHA-256 for all nine useful non-code assets. Download those exact filenames: `LICENSE`, `README.md`, `config.json`, `generation_config.json`, `merges.txt`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json`, `vocab.json`. The only other repository file in the API inventory is `.gitattributes`, which is unnecessary for local inference. There is no shard index, separate tokenizer model, adapter, or custom Python file in that inventory.

The single complete dense weight file is **988,097,824 bytes**; its SHA-256 is **`fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`**. This hash comes from HF LFS metadata, not a local full-weight download. All other manifest hashes were computed from pinned downloaded bytes with `shasum -a 256`. The nine assets total 999,602,607 bytes. Metadata, license, tokenizer, and a bounded HTTP Range weight-header sample are staged outside Koda at `/tmp/koda-research/qwen-artifact`. The complete weight blob has not been downloaded by this review. A downloader should compare both final byte count and SHA-256 before accepting it.

## License, attribution, and notices

The pinned [LICENSE](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/LICENSE) and model-card declaration identify **Apache License 2.0**, with the notice **Copyright 2024 Alibaba Cloud**. This model artifact is not MIT. An exact unmodified copy is saved as [qwen2-small-upstream-LICENSE.txt](../Artifacts/qwen2-small-upstream-LICENSE.txt).

For a locally quantized redistributed checkpoint, retain the upstream license, original copyright/attribution notices and README/model-card provenance, and prominently record that the weights were modified by local quantization. Apache 2.0 section 4 specifies license-copy, modified-file notice, retention of relevant notices, and handling of an upstream NOTICE file. No separate `NOTICE` file exists in this pinned repository inventory. Preserve any applicable notices already present rather than inventing upstream notices or calling the derived model MIT. Keep Koda implementation licensing separate from model licensing.

Suggested derived-artifact attribution: `Derived from Qwen/Qwen2.5-0.5B-Instruct, revision 7ae557604adf67be50417f59c2c2f167def9a775. Copyright 2024 Alibaba Cloud. Licensed under Apache License 2.0. Weights locally quantized by Koda; upstream supplied dense BF16 weights.` Include actual date, converter version, quantization settings and resulting file hashes in its conversion manifest. The upstream README also offers Qwen Team's September 2024 Qwen2.5 citation and the Qwen2 technical report citation; retaining the README preserves them without fetching linked sources.

## Native loading declarations

Authoritative values below come from pinned [config.json](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/config.json), unless marked as a header observation or inference.

| Field | Value / consequence |
|---|---|
| `model_type`, `architectures` | `qwen2`, `Qwen2ForCausalLM` |
| Layer count | 24 |
| Hidden / intermediate width | 896 / 4864 |
| Attention heads / KV heads | 14 / 2, GQA ratio 7 |
| Head dimension | 64, inferred from 896 / 14 and corroborated by projection shapes |
| Activation | `silu`; model card describes SwiGLU |
| RMSNorm epsilon | `1e-6` |
| RoPE theta | `1000000.0` |
| Position limit | `max_position_embeddings=32768` |
| Sliding attention | `use_sliding_window=false`; ignore stored `sliding_window=32768` and `max_window_layers=21` as active window policies |
| Vocabulary/logit width | 151936 |
| Embedding tying | `tie_word_embeddings=true` |
| Declared weight dtype | `bfloat16` |
| Attention dropout | 0.0 |
| BOS / model EOS IDs | 151643 / 151645 |
| Cache | `use_cache=true` |
| RoPE scaling | No `rope_scaling` declaration; do not infer long-context scaling |

The card's model-specific context is 32,768 tokens. The tokenizer config independently declares `model_max_length=131072`; that tokenizer value does not extend the model config. Enforce 32,768 positions for this unmodified checkpoint. This review does not establish position rotation layout or every runtime equation from implementation source, which was deliberately out of scope.

A bounded Range request fetched the first 131,072 weight-file bytes; the first eight bytes declare a 32,280-byte safetensors JSON header. Header inspection observes **290 BF16 tensors, 494,032,768 stored scalar parameters**, metadata `format=pt`, and these shapes. The [complete tensor-name/shape inventory](../Artifacts/qwen2-small-upstream-tensor-layout.tsv) is derived solely from that header.

| Tensor family | Shape |
|---|---|
| `model.embed_tokens.weight` | `[151936,896]` |
| `model.norm.weight` | `[896]` |
| Per-layer `input_layernorm.weight`, `post_attention_layernorm.weight` | `[896]` each |
| Per-layer `self_attn.q_proj.weight`, `o_proj.weight` | `[896,896]` each |
| Per-layer `self_attn.k_proj.weight`, `v_proj.weight` | `[128,896]` each |
| Per-layer `self_attn.q_proj.bias` | `[896]` |
| Per-layer `self_attn.k_proj.bias`, `v_proj.bias` | `[128]` each |
| Per-layer `mlp.gate_proj.weight`, `up_proj.weight` | `[4864,896]` each |
| Per-layer `mlp.down_proj.weight` | `[896,4864]` |

Layers are indexed 0 through 23. There is no `lm_head.weight`; reconstruct logits through the tied embedding projection. There are no O/MLP projection biases in the header. These header observations do not constitute a completed checksum verification of the full weights.

## Tokenizer and generation boundaries

The pinned [tokenizer.json](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/tokenizer.json) declares NFC normalization, regex splitting followed by ByteLevel pretokenization, BPE, and ByteLevel postprocessing/decoding. `add_prefix_space=false`, `trim_offsets=false`; the ByteLevel stage has `use_regex=false` because the earlier Split stage provides the regex. BPE declares no unknown token or byte fallback, 151,643 base entries, and 151,387 merge entries. Preserve the exact regex and merge ordering from the downloaded data; do not approximate them using whitespace splitting or generic BPE defaults.

The [tokenizer configuration](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/tokenizer_config.json) declares `Qwen2Tokenizer`, `add_bos_token=false`, `bos_token=null`, `eos_token=<|im_end|>`, `pad_token=<|endoftext|>`, and `clean_up_tokenization_spaces=false`. Added IDs 151643–151664 exist, including 151643 `<|endoftext|>`, 151644 `<|im_start|>`, 151645 `<|im_end|>`. Some added tokens are explicitly not special; preserve their flags. Tokenizer entries do not fill all 151936 model embedding rows; do not shrink model vocabulary or invent strings for unused rows.

The embedded chat template includes system/user/assistant roles, optional tool formatting, a default system message, and an optional assistant-generation prefix. Preserve its bytes even if the initial Swift path supports only plain text. For teacher-forced raw-text evaluation, tokenize the literal dataset text without applying a chat template or adding a system prompt/BOS/EOS; record any intentional deviation.

The [generation configuration](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/generation_config.json) specifies PAD/BOS 151643 and stop IDs `[151645,151643]`, sampling enabled, repetition penalty 1.1, temperature 0.7, top-p 0.8, top-k 20. These generation defaults are separate from deterministic teacher-forced loss evaluation.

## Complete locally quantized checkpoint validation

Upstream is dense BF16 and supplies no quantization configuration. Create an independently derived checkpoint using the project's existing public MLX path, while retaining all model tensors: quantized supported matrix weights plus required scales/biases and any unquantized normalization/projection-bias tensors. Record exactly which matrices were quantized, bit width, group size, dtypes and shapes. A single quantized layer demonstration does not validate a complete checkpoint.

Reload the resulting checkpoint from disk in a fresh model instance, restore tied-embedding behavior, and verify all expected layers/tensors and tokenizer/config/license assets are present. Record independent hashes of converted files and preserve original input hashes/revision in the output manifest. Evaluate the same raw token sequences against dense and reloaded quantized models. Report actual loss/perplexity, finite-value checks, token counts, quantization drift, and full-checkpoint reload results without claiming parity or successful generation until measured.

The adjacent [16-case invented raw-text smoke corpus](../Artifacts/qwen2-small-smoke.jsonl) is available for fast deterministic teacher-forced checks. It exercises prose, punctuation, numerals, whitespace, NFC/non-ASCII text, Chinese, emoji, JSON and indentation. It is authored for this task, not copied from benchmarks. Score next-token targets within each case, exclude padding, and report summed negative log likelihood divided by the total scored token count. This tiny corpus establishes execution coverage and dense/quantized drift only; it does not establish general model quality, benchmark performance or complete tokenizer conformance.
