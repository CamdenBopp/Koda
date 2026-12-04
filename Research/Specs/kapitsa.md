# Kapitsa: bounded research specification for Koda

## Provenance and scope

**Verified:** Reviewed only `nace-ai/kapitsa`, cloned at `/tmp/koda-research/kapitsa`, revision [`60031af2a62792fb82ae6ec9ff38e0bbaeb9ebd2`](https://github.com/nace-ai/kapitsa/tree/60031af2a62792fb82ae6ec9ff38e0bbaeb9ebd2). Its commit timestamp is 2026-11-08T12:28:11+08:00 (2026-11-07 in New York); CMake declares version 0.2.31. This is Nace AI's Apple-silicon inference engine, with historical `nace_infer` naming, not a similarly named interpretability project. No other repository or dependency source was inspected, no weights downloaded, and no build, GPU execution, or performance validation performed. “Verified” below means established from this revision's published interface/documentation, not independently reproduced runtime behavior.

## License evidence

**Verified:** Root [LICENSE](https://github.com/nace-ai/kapitsa/blob/60031af2a62792fb82ae6ec9ff38e0bbaeb9ebd2/LICENSE) contains Apache License 2.0 and Copyright 2026 Nace AI. [THIRD_PARTY_NOTICES](https://github.com/nace-ai/kapitsa/blob/60031af2a62792fb82ae6ec9ff38e0bbaeb9ebd2/THIRD_PARTY_NOTICES) explicitly identifies that license and separately lists incorporated/adapted material: Splash (Apache-2.0), MLX reference designs/format compatibility (MIT), cpp-httplib, minja, nlohmann/json and ggml-derived quantization material (MIT), Unicode data (Unicode License V3), an embedded Transformers prompt corpus (Apache-2.0), and MATH evaluation data (MIT). These are upstream notice claims, not independent dependency provenance audits. Weights retain separate licenses and are not included in the code license.

**Proposal:** If distributing Kapitsa, retain applicable license texts, copyright/attribution notices and modification notices; inventory the actual packaged components, including optional backend material. Research alone incorporates no upstream code. This information separation is not a legal clean-room guarantee.

## Purpose, capability, maturity

**Verified:** The [README](https://github.com/nace-ai/kapitsa/blob/60031af2a62792fb82ae6ec9ff38e0bbaeb9ebd2/README.md) describes local coding-agent inference for Qwen, Nemotron, Flint and selected additional architectures. Documented capabilities include streaming text/reasoning/tool calls, some vision models, structured output over HTTP, prefix reuse and SSD persistence, speculative draft/verify generation, memory planning, benchmark reporting, and multi-Mac serving/splitting. Separate System One serving produces decision-option probabilities.

The repository documents extensive CPU and opt-in GPU checks, release packaging and a versioned C ABI. Its own SDK documents remaining host-terminating errors. Frequent changes and numerous architecture-specific restrictions imply an actively evolving engine, not a stable universal model-analysis substrate. Published speed claims were not independently evaluated here. No supported weight-editing, gradient/optimizer, arbitrary activation-hook or causal intervention API was established.

## Public integration surface

**Verified:** [Usage](https://github.com/nace-ai/kapitsa/blob/60031af2a62792fb82ae6ec9ff38e0bbaeb9ebd2/docs/usage.md) documents OpenAI-compatible `/v1/chat/completions` and `/v1/responses`, Anthropic-compatible `/v1/messages`, token counting, model discovery/switching and health endpoints. Streaming uses SSE. Compatibility is partial: built-in service tools are omitted and request semantics differ by endpoint.

The opt-in [C SDK](https://github.com/nace-ai/kapitsa/blob/60031af2a62792fb82ae6ec9ff38e0bbaeb9ebd2/sdk/README.md) exposes ABI version 1 with opaque engine/request handles: version query, engine create/destroy, request create/destroy/cancel, blocking generate, and string release. JSON carries options, requests, deltas and final results. Generation callbacks execute synchronously on the calling thread; requests are one-shot. Results include content, reasoning, tool calls, finish reason, token counts, cached tokens and prefill/decode timings. SDK schemas and model switching are not exposed. No Swift binding is documented; C interop is feasible without adopting the optional Node/Koffi wrapper.

## Language-neutral requirements for Koda

**Proposals derived from documented behavior, not upstream implementation:**

1. Identify every behavioral measurement by checkpoint/tokenizer digest, backend revision, precision/profile, prompt token IDs, context, sampling settings, seed, cache state and execution path. Compare teacher-forced identical prefixes rather than diverging generated text.
2. For logits z, use stable softmax pᵢ = exp(zᵢ − max(z))/Σⱼexp(zⱼ − max(z)). Compare reference p and candidate q with KL(p∥q) = Σᵢpᵢ log(pᵢ/qᵢ), top-1 agreement, reference margins at flips, and next-token NLL change. Accumulate metrics at higher precision. The exact KL orientation should be explicit in Koda's format.
3. Separate exact-byte equality, numerical drift and intentional behavioral changes. Establish tolerances from repeated baseline executions and path variations; never loosen a baseline merely to admit a candidate. Kapitsa documents model/device noise floors and separate “precise”/“fast” profiles; “precise” does not mean universally bitwise exact.
4. Speculation must commit only target-accepted history. Cache reuse requires compatible model, tokenizer, parameters and execution semantics. Koda edits must invalidate affected caches and restore original parameters/cache identity on rollback.
5. Persist full-vocabulary logit arrays alongside sequence/position metadata, dtype, shape, endianness, checkpoint identity and integrity checks. Kapitsa documents interoperable teacher-forced dumps (`sequences.txt`, `records.txt`, `logits.f32`); SDK streaming itself does not expose logits.
6. Activation capture and parameter interventions require a separately specified backend contract: tensor name/semantic role, axes, token positions, precision, ownership, capture timing and edit scope. These are Koda requirements, not existing Kapitsa capabilities.

## Runtime, memory, dependencies

**Verified:** Native C++20/Objective-C++/Metal; Apple silicon, macOS 14+, CMake 3.24+ and Xcode Command Line Tools. No required Python inference runtime and no MLX/llama.cpp runtime linkage are documented. Python exists in auxiliary conversion/testing/evaluation workflows; some optional backend workflows have separate requirements. Neural Engine integration uses private Apple interfaces, an additional compatibility/distribution consideration.

SDK creation blocks, requires local model files, permits one live engine per process and 1–4 conversation slots. A cooperative GPU lock lasts through retained engine/request lifetimes, including idle time. Cancellation is cooperative; generation must finish before request destruction. Some runtime I/O failures may terminate the host, favoring a worker process. Invalid split UTF-8 means concatenated deltas can differ from authoritative final text.

Memory includes weights, recurrent state, draft models, prefill buffers and growing per-slot KV caches. Disk-mapped tables and OS page cache can add residency beyond the declared GPU budget. Editing, activation capture and duplicate checkpoints would add substantial unbudgeted memory; Koda must measure these independently.

## Independent synthetic validation

**Proposals:** Use tiny artificial vocabulary logits to test stable softmax, zero KL for equal distributions, constant-offset invariance and near-tie flips. Use a deterministic toy target plus deliberately incorrect drafter to verify rejected branches never contaminate committed state. Change one toy weight and verify cold versus cached edited evaluation agrees, then rollback reproduces the baseline. Use a fake streaming backend to test pre-cancellation, mid-stream cancellation, split multibyte text, exactly one terminal outcome and retained-handle cleanup. Exercise budget calculations with multiple slots and synthetic tensor sizes without allocating model-scale buffers.

## Recommendation and gaps

**Inference/recommendation:** Adopt optionally as an isolated inference/evaluation provider through HTTP first or its C ABI after lifecycle testing. Implement Koda's numerical editing, optimization and instrumentation independently in Swift. Kapitsa is not a verified editing foundation. Unresolved: supported arbitrary modified checkpoints, activation/logit access through a stable integration contract, ABI evolution, private-interface longevity, reproducibility across batching/cache paths and complete packaged dependency provenance.
