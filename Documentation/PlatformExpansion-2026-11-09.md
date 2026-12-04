# Platform expansion validation — 2026-11-09

All five approved priorities are implemented and exercised locally. Koda-owned implementation remains Swift, with MLX C++/Metal underneath and no required Python runtime. Upstream source review stayed with isolated repository/API analysts; implementation used their pinned specifications. This information separation is not a legal clean-room guarantee.

## Validation results

| Priority | Implemented behavior | Observed evidence |
| --- | --- | --- |
| Stronger trace validation | Native schema 2 compares every input-position vocabulary row; durable failed/cancelled provenance; schema 1 compatibility | All-position wrapper/restoration differences zero in real captures. Forced one-event budget failure retained one event, model/input identity and verified module restoration; no completed report published. Independent test detects earlier-position errors despite an unchanged last position. |
| Invocation-specific values and patches | Bounded selected-call capture, explicit target invocation and token mapping, source recapture and alias/profile/dtype checks | Dense/quantized shared-module tests select calls independently. Real self-patches are exact no-ops on SmolLM2 and dense/4-bit Qwen. Smol cross-prompt patch changes eight-target mean NLL from 0.8216368962 to 1.9684263252, restored logits unchanged. |
| Wider model/checkpoint validation | Second model family, complete local 4-bit checkpoint, larger held-out fixture and streaming scoring | Qwen2.5-0.5B dense plus full MLX-layout conversion loaded and scored 64 invented held-out cases. 168 matrices quantized, 626 tensors saved; weights 988,097,824 → 473,758,762 bytes. Reload matches in-memory quantized logits exactly. Original license retained and all manifest payload hashes verified. |
| Real semantic observation | Three residual boundaries plus rotated Q/K, V and attention context | All seven quantities pass on SmolLM2 and dense/4-bit Qwen with wrapper/restoration error zero. Independent tests verify raw norm input (not normalized output), gain/mode/freeze preservation, causal grouped-query attention and exactly one cache append. |
| Reproducible benchmark/CI and Apple comparison | One warmup, repeated immutable suite reports, phase timing/memory/identity summary, local workflow and optional Apple package | Two measured runs per model have identical token IDs/predictions and maximum per-token NLL difference zero. Local CI workflow passed. Actual Apple row/error/aggregate fixtures and frozen-model metrics agree. Remote CI has not been executed. |

Current package tests: **91 passed** — 54 core (40 main, 7 evaluation, 7 tracing), 35 native MLX, 2 optional Apple comparison. The separate isolated Apple probe also passed three tests; these are not included in 91. Build logs include an MLX resource-bundle dependency-graph warning; builds and Metal execution completed successfully.

Read-only streaming likelihood was checked against the previous independent suite: exact specification identity, all per-token outputs/predictions and corpus values match over 12 cases / 46 target tokens. Source model artifacts were rehashed after inference and remained unchanged. A modified invocation payload is rejected by fresh source recapture; the unsupported final-layer post-MLP site is rejected without publication.

## Model and fixture observations

Qwen/Qwen2.5-0.5B-Instruct is pinned at `7ae557604adf67be50417f59c2c2f167def9a775`; all nine downloaded non-code assets passed SHA-256 verification. The converter uses affine 4-bit groups of 64, leaving embeddings/output heads dense, and publishes a complete independently reopenable **MLX-layout** directory with original license/model card and explicit modifications. Reload error zero compares serialized quantized weights with the in-memory quantized model, not with dense weights. Manifest output hashes exclude the manifest itself.

The 64-case fixture is independently invented arithmetic, letter-case, JSON and sequence data. It is disjoint from search/extraction and never participates in selection. It provides broader engineering coverage; it is not a standardized capability benchmark.

| Model | Scored tokens | Token mean NLL | Conditional perplexity | Token accuracy |
| --- | ---: | ---: | ---: | ---: |
| SmolLM2-135M BF16 | 174 | 2.771336 | 15.979974 | 0.293103 |
| Qwen2.5-0.5B BF16 | 167 | 2.938904 | 18.895124 | 0.173653 |
| Qwen2.5-0.5B local 4-bit | 167 | 2.795925 | 16.377778 | 0.179641 |

Different tokenizers mean these perplexities are not direct cross-model quality rankings. The small fixture does not support a claim that quantization improves quality. All three models have zero full-sequence greedy matches on this fixture.

On the recorded 16 GB Apple silicon host (macOS 27.2, Xcode 27.1, Swift 6.4), two measured suite wall times after one warmup were:

| Model | Run 1 / Run 2 seconds | Completed forward seconds | Cumulative process RSS peak |
| --- | --- | --- | --- |
| SmolLM2 BF16 | 7.80 / 8.19 | 1.68 / 2.06 | 375,963,648 bytes |
| Qwen BF16 | 20.37 / 20.24 | 2.19 / 2.07 | 1,147,633,664 bytes |
| Qwen 4-bit | 20.26 / 23.13 | 2.03 / 2.34 | 621,248,512 bytes |

These are development-host observations with two repeats, not controlled performance claims. Probability scoring dominates these short-suite wall times; the report separates it from completed model forward, tokenization and load. Memory values are cumulative high-water marks including warmup. This is teacher forcing, not generation throughput. Exact phase measurements and report hashes are retained in the accompanying JSON summary.

## Semantic scope and Apple comparison

Smol residual shapes are `[1,5,576]`, Q/context `[1,9,5,64]`, K/V `[1,3,5,64]`. Qwen residual shapes are `[1,5,896]`, Q/context `[1,14,5,64]`, K/V `[1,2,5,64]`. Qwen validation uses layer 1, exercising nonzero array-path replacement. A regression test covers two sibling replacements in a sparse nonzero array; updates now occur through registered parent modules and restoration verifies original identities.

Semantic capture is **observation-only** for fresh unpadded Llama/Qwen2 prefill. Final-layer post-MLP observation, complete residual intervention, arbitrary model architectures, incremental/padded generation, backward tracing and graph replay remain outside this implementation. Projection outputs are not labeled residual streams.

Apple Evaluations actually ran. Deterministic fixtures match normalized rows, ignored/error handling and means 2/3 and 1/3, including a throwing subject. On frozen real-model results, case mean NLL, token mean NLL, sequence/token accuracy and derived perplexity agree within floating-point rounding: 64 cases / 167 Qwen target tokens and 64 / 174 Smol tokens. This compares metric engines over identical Koda inference outputs, not independent Apple inference, model judges, tool trajectories, speed or blanket competitiveness. Raw Apple/Koda exports are preserved. The SDK's problematic reloaded aggregate path is documented and avoided; live aggregates are used.

## Artifacts and reproduction

The checked-in [JSON summary](PlatformExpansion-2026-11-09.json) records hashes and compact measurements; full local model/run artifacts are intentionally ignored. Key local artifacts:

- `Runs/ci-local-phase2/`: benchmark runs, schema-2 trace, attention snapshot, Apple raw exports/comparisons.
- `Runs/qwen-{dense,4bit}-benchmark-001/`: warmup-excluded repeated suite reports.
- `Runs/qwen-{dense,4bit}-semantic-*-001.json`: seven semantic quantities per checkpoint.
- `Runs/invocation-{france,self,effect}-001*` and `Runs/qwen-{dense,4bit}-invocation-001/`: call-specific evidence.
- `Runs/trace-failed-001.json.failure.json`: actual failed trace; completed output absent.
- `Runs/apple-matched-001/`: deterministic/error and Qwen frozen-output comparisons.
- `Models/qwen2.5-0.5b-koda-4bit/`: complete converted checkpoint and payload manifest.

Use [invocation/semantic commands](InvocationAndSemanticCapture.md) and [benchmark/Apple commands](BenchmarksAndApple.md). `.github/workflows/validate.yml` defines core CI and explicitly dispatched native CI for a provisioned OS27 Apple silicon runner. Its equivalent commands ran locally; no remote registration, publish or push occurred.

## Subsequent causal milestone

The later [causal experiment validation](Validation-Causal-2026-11-09.md) supersedes the earlier 91-test count and extends observation into a distinct attention-context intervention contract, with a one-load discovery/audit sweep, versioned faster likelihood reductions and a pinned public benchmark subset. Historical schema/precision evidence above remains unchanged. Full residual replacement remains unsupported.
