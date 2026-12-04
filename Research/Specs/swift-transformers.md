# swift-transformers: Koda integration specification

## Provenance and scope

Reviewed 2026-11-07. Canonical project: [huggingface/swift-transformers](https://github.com/huggingface/swift-transformers), confirmed by Hugging Face’s [official release article](https://huggingface.co/blog/swift-transformers), which links that repository. Revision examined: **bd29696aa427a913812c7ef5cb03874633b04bfa**; isolated checkout: `/tmp/koda-research/swift-transformers`. Findings describe this revision, not every released version. Only this repository and official Hugging Face documentation were reviewed; dependencies were identified from manifests, without inspecting their repositories. No upstream source, translated implementation, or fixtures are included here.

The actual tracked [LICENSE](https://github.com/huggingface/swift-transformers/blob/bd29696aa427a913812c7ef5cb03874633b04bfa/LICENSE) is Apache-2.0, with Copyright 2022 Hugging Face SAS. No tracked NOTICE file was found. Some tokenizer files retain Hugging Face copyright headers from 2019/2024. For distribution, preserve applicable attribution, include the license, and mark modifications if any; absence of NOTICE does not erase source notices. Dependencies and downloaded model/tokenizer assets require separate license review. This audit did not establish their licenses.

## Toolchain and dependency boundary

The [manifests](https://github.com/huggingface/swift-transformers/blob/bd29696aa427a913812c7ef5cb03874633b04bfa/Package.swift) declare Swift tools 5.9, iOS 16 and macOS 13. The [Swift 6.1 manifest](https://github.com/huggingface/swift-transformers/blob/bd29696aa427a913812c7ef5cb03874633b04bfa/Package@swift-6.1.swift) uses Swift language mode 5 and adds the optional Xet trait. Koda should pin the package revision and resolved dependency versions; these manifests otherwise allow broad dependency ranges.

Public products are Hub, Tokenizers, and Transformers. Prefer Tokenizers plus Hub for Koda’s MLX integration. There is no MLX package dependency and no MLX execution engine here. Core ML inference wrappers are separate functionality: the current LanguageModel API requires macOS 15/iOS 18, despite lower package deployment minimums. Converted Core ML artifacts and compatible input/output conventions remain necessary; model conversion is outside this package.

“Swift tokenizer” does not mean a dependency-free, entirely Swift application. Tokenizers depends on Hub and Jinja; Hub brings HuggingFace, OrderedCollections, Crypto and yyjson. yyjson is a native C dependency. Swift 6.1 additionally declares swift-xet, with its product enabled by the Xet trait; enabling it adds transport dependencies. The default transport uses URLSession. Linux-oriented conditional imports exist, but the declared Apple platforms do not establish full Linux support.

## Integration contracts

The public [tokenizer interface](https://github.com/huggingface/swift-transformers/blob/bd29696aa427a913812c7ef5cb03874633b04bfa/Sources/Tokenizers/Tokenizer.swift) offers AutoTokenizer loading from a Hub model ID and explicit revision, local folder, or configuration objects. Hub loading defaults to `main`; Koda must supply immutable commits. Local loading expects `tokenizer_config.json` and `tokenizer.json`; raw SentencePiece model files alone are insufficient. Return values use Swift Int token IDs; text encoding includes special tokens by default, decoding retains them by default. Explicitly control these flags at the model boundary. Token lookup can return nil; do not assume arbitrary IDs are valid.

Chat templating accepts message dictionaries, JSON-schema-style tool dictionaries, optional additional context, literal/named templates, generation-prompt and truncation options; it returns token IDs. Templates normally come from tokenizer configuration. Tool formatting depends on template support and does not execute tools. Missing templates throw. Templating encodes its rendered text without adding another set of special tokens. Convenience overloads add a generation prompt, while the fully parameterized overload defaults that flag to false: always set it explicitly. Length truncation retains a prefix; a maxLength with truncation disabled does not enforce rejection in the examined implementation. Koda must check context limits itself.

[HubApi](https://github.com/huggingface/swift-transformers/blob/bd29696aa427a913812c7ef5cb03874633b04bfa/Sources/Hub/HubApi.swift) provides revision-aware filename listing, metadata, glob-selected snapshot downloads and progress callbacks. Initializer options include endpoint, token, cache, download destination, background sessions and offline override. Explicit credentials override environment resolution; never log them.

Two stores coexist: materialized snapshots default to Documents/huggingface; a separate HubCache supplies shared content-addressed download reuse. Disabling HubCache does not remove materialized output. Offline snapshot checks use materialized files and download metadata, including SHA-256 verification when the recorded ETag is a SHA-256 value. Materialized repository locations omit revision, and offline selection does not establish that files match the requested revision. Koda should isolate each model commit in its own downloadBase and maintain an artifact manifest before allowing offline use.

## Actual compatibility limits

Registered classes include BERT/DistilBERT WordPiece, T5 and XLM-RoBERTa Unigram, and BPE-backed CodeGen, CodeLlama, Cohere, Falcon, Gemma, GPT-2, GPT-NeoX, Llama, RoBERTa, Qwen2, Qwen3_5, Whisper and generic PreTrainedTokenizer/TokenizersBackend. Fast-name variants are recognized. Registration is not blanket compatibility with every checkpoint in a family. Strict loading rejects unregistered classes; disabling strictness falls back to BPE and cannot prove correctness. Only a subset of Hugging Face preprocessing/decoding components is supported; unknown component types can terminate the process. Treat configurations as validated assets. The local loader also bypasses class-specific wrapper selection used by configuration/Hub factories, so test loading-path parity, especially Llama behavior.

## Independent acceptance tests and recommendation

These are proposed Koda tests, not executed results. Use newly authored tiny vocabularies and templates, with manually calculated expected IDs:

- Exercise WordPiece, BPE merge priority, Unigram scores, unknown tokens and special-token insertion.
- Check decomposed accents, emoji, whitespace and byte fallback with explicit expected normalization behavior.
- Verify literal/named/tool templates, explicit generation flags, missing-template errors and application-enforced length rejection.
- Compare local and configuration loading; isolate unsupported-component crash cases in subprocesses.
- Against a synthetic local Hub server, test revision separation, glob selection, interrupted downloads, corrupt metadata and offline missing/corrupt assets.

Adopt as a pinned dependency behind a small Koda adapter for tokenization, chat formatting and downloads. Keep inference, artifact identity and tool execution in Koda. Gate each supported checkpoint on exact token-ID/template fixtures; do not promise universal Transformers compatibility or replace the package with source-derived implementations.
