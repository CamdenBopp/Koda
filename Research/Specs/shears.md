# Shears behavioral research specification

Reviewed repository: [a1cd/Shears](https://github.com/a1cd/Shears). Revision: `2938a6903df24ed6f9550df221192408d659d03d` (main as observed 2026-12-03; commit timestamp 2026-10-23). This is an isolated analyst report. Only this upstream repository and Koda's research-isolation rules were inspected. No Koda implementation, other upstream repository, external model, or dependency implementation was read. The upstream checkout is outside Koda. This document contains independently written behavioral requirements and independently calculated examples, not copied implementation, source translations, or an implementation blueprint. Legal texts alone were copied exactly, as authorized.

## Purpose, evidence and implementation scope

Shears removes MoE experts and trains low-rank additions to recover the unpruned model's behavior. Its reusable mathematical capabilities include expert routing, bank evaluation, calibration scoring, fixed expert-set selection, pruning, teacher-state matching, optional distribution matching, low-rank weight merging, and optimization. The production-specific execution layer is Gemma 4 text; it is not a general production implementation for arbitrary MoE models. Its Qwen3 loader supports sparse MLP loading, but upstream explicitly says real Qwen checkpoints were not loaded and Qwen healing/attention/export integration is incomplete. The repository contains a complete Gemma 4 text inference/server and GGUF toolchain; those are optional engine conveniences, not prerequisites for an independent MoE pruning/healing core.

Verified by static review at the pinned revision: the contracts and mathematics below, tests exercising toy models, license and notice text, package dependencies, author history, and shipped data provenance statements. No upstream build, test, benchmark, network inference, model download or training was executed in this review. References to passing tests or measured performance are upstream evidence claims, not independently reproduced results. README, notes and Linux pages have some status inconsistencies; no GPU or device success should be inferred from a build claim.

A bounded independent tiny MoE executor, calibration/pruning engine, low-rank healer and caller-described tensor-slicing exporter can implement the essential functionality without adopting Gemma model code, template assets, dataset rows, quantizer code or server code. It should identify its supported activation, routing and numeric contracts explicitly. It must not claim production Gemma parity or a large-model quality/memory reproduction from tiny numerical fixtures.

Sources: [README](https://github.com/a1cd/Shears/blob/2938a6903df24ed6f9550df221192408d659d03d/README.md), [scope and limitations](https://github.com/a1cd/Shears/blob/2938a6903df24ed6f9550df221192408d659d03d/docs/notes.md), [library contracts](https://github.com/a1cd/Shears/blob/2938a6903df24ed6f9550df221192408d659d03d/docs/library.md).

## Essential routing and expert-bank contract

Let E be expert count, D input/output width, H expert hidden width, and k native routing count. Expert IDs before pruning are integers in [0,E). A token input x has D coordinates. A linear bank uses weights [E, output, input], optionally bias [E, output]. Each expert's gated MLP evaluates down(activation(gate(x)) elementwise-multiplied by up(x)). Thus gate/up are [E,H,D] and down is [E,D,H]. The usual activation is SiLU; upstream Gemma uses approximate GELU. The mixture output is the sum of selected expert outputs multiplied by their routing weights. Batch/token dimensions precede feature dimensions. Routing returns IDs and weights with an additional final slot dimension k, and bank evaluation returns one D-vector per slot.

Two different routing semantics must remain distinct:

* Generic softmax router: compute logits from router weight [E,D] and input x; softmax across all E experts; select k largest probabilities. If selected renormalization is enabled (default), divide each selected probability by their selected sum. If disabled, retain its full-router probability, so selected mass can be less than one.
* Healing/Gemma router: select k largest raw logits, softmax only across selected logits, then multiply each slot by that expert's model-defined scale. These scales need not sum to one. Model-specific normalized router inputs are supplied by the layer; no RMS normalization is intrinsic to the generic router.

Routing IDs are discrete; gradients flow through selected scores and expert computations, not through the expert-selection decision. Upstream router ties follow its backend partition operator, including its partition orientation, and do not promise lowest-ID ties or score-sorted slot order. An independent implementation should define deterministic lowest-ID ties and expose them as its own contract rather than claim exact upstream tie equivalence. The order of slots is immaterial to exact-arithmetic sums but can change floating-point reduction order.

A healing keep set restricts routing to the same fixed experts for every position, then renormalizes among selected allowed experts. With fewer allowed experts than native k, effective contributions come only from allowed experts; surplus slots in the masked upstream formulation carry zero weight. Physical pruning clamps k to the kept count. Keep-all and zero adapters should reproduce the unpruned execution under the declared numeric tolerance. A physically pruned student cannot act as the original teacher.

Sources: [routing public contract](https://github.com/a1cd/Shears/blob/2938a6903df24ed6f9550df221192408d659d03d/Sources/Shears/ExpertRouter.swift), [generic router and mixture public contract](https://github.com/a1cd/Shears/blob/2938a6903df24ed6f9550df221192408d659d03d/Sources/Shears/MoEBlock.swift), [bank public shapes](https://github.com/a1cd/Shears/blob/2938a6903df24ed6f9550df221192408d659d03d/Sources/Shears/SwitchLayers.swift), [healing model contract](https://github.com/a1cd/Shears/blob/2938a6903df24ed6f9550df221192408d659d03d/Sources/Shears/Healing/HealableMoE.swift).

## Calibration statistics and pruning

For each expert e, accumulate over all observed selected (token,slot) pairs:

* pickCount[e]: number of pairs selecting e;
* weightMass[e]: sum of routing weights for those pairs;
* saliencySum[e]: sum of routingWeight times Euclidean norm of that pair's expert output;
* REAP score[e]: saliencySum[e] / max(pickCount[e],1).

Count and mass are sums, not averages per token, batch or sequence. REAP averages over picks of that expert, excluding unpicked tokens from the denominator. A separate token count records the number of token positions observed. Splitting identical observations into batches must not change any statistic except floating-point association. An expert never selected scores zero. If expert outputs were omitted, no saliency is added; that is missing evidence for REAP, not evidence of a zero-contribution expert. Keep this distinction explicit in a stricter independent API.

Rank experts by selected criterion descending, breaking exact equal scores by lower original ID. Return the requested number of IDs sorted ascending. A valid keep count is 1...E. Physical pruning deduplicates and sorts requested IDs, rejects empty or out-of-range sets, slices every expert-dependent tensor consistently, and renumbers kept experts densely in ascending old-ID order. This includes router rows, model-specific per-expert scales, all expert projections and biases, and quantization scales/biases if applicable. Clear or invalidate stale calibration after pruning.

For a caller-described Safetensors operation, require an explicit expert-axis map and expected E for each affected tensor; never infer a general architecture merely from a familiar tensor name. Preserve all untouched tensor bytes, dtype and non-expert dimensions. Update declared expert count and k consistently, retain old-to-new mapping, and re-open the artifact for validation. This is an integration recommendation, not an upstream generic Safetensors API. Upstream's standalone checkpoint exporter is Gemma-specific.

Sources: [statistics](https://github.com/a1cd/Shears/blob/2938a6903df24ed6f9550df221192408d659d03d/Sources/Shears/ExpertStats.swift), [pruning](https://github.com/a1cd/Shears/blob/2938a6903df24ed6f9550df221192408d659d03d/Sources/Shears/ExpertPruner.swift).

## Optional quality-aware set selection

Simple calibration ranking and quality-aware search are separate features. The latter chooses a fixed set per layer bottom-up. Earlier chosen layers affect the pruned stream entering later layers. At the current layer, compare a candidate's expert branch against the all-expert branch on the SAME pruned-stream input. A full-model stream is also maintained for drift reporting; it is not substituted for the current selection target.

Let N be the layer's model-defined transformation of the expert-branch sum before combination. At selected positions t with nonnegative weight a[t], candidate error is:

error(S) = sum_t a[t] * (norm2(N(yS[t])-N(yAll[t])) squared / norm2(N(yAll[t])) squared) / sum_t a[t].

This is relative branch squared error after the declared N, not cosine distance, not hidden-state pin loss and not token likelihood. Removing one expert causes routing to repick and renormalize. Removal importance is error(all except e) minus error(all). Routing mass is a separate prior; it can be the search-position weighted mass or a supplied full-model prior. When combining prompt and generated priors, normalize each table to sum one per layer separately, then sum the tables (not normalize all tokens together).

Observable search options include keeping K experts, a candidate pool informed by routing mass and removal importance, greedy addition, best-improvement swaps from both greedy and popularity starts, capped swap rounds and optional time limit. Validation rows contribute only reported error, never search. A time limit makes final results machine/time dependent; unlimited search and fixed numeric/tie contracts are required for deterministic replay. Upstream accepts a swap only if improvement exceeds 1e-6. This search is a heuristic; no globally optimal subset guarantee exists. Zero teacher-branch norm and zero total search weight are unguarded in upstream scoring; an independent API should reject these or define and record an explicit floor rather than silently emit nonfinite values.

Keep-set JSON accepts a plain list of per-layer lists; an object with a keep field; or an object with layers indexed consecutively from zero, each containing chosen IDs. IDs are canonicalized by sorting and deduplication, optional layer count is checked, and expert-range validity still needs model binding.

Source: [selection contracts and objective](https://github.com/a1cd/Shears/blob/2938a6903df24ed6f9550df221192408d659d03d/Sources/Shears/Healing/ExpertSelection.swift).

## Teacher-guided low-rank healing

The teacher is the unpruned base with adapters disabled. The student uses kept experts and enabled adapters. Freeze base weights unless an independent feature explicitly states otherwise. Never share mutable weight objects such that pruning/training the student changes teacher state.

For a linear map with input x, add c*x*A*B to its base output. A has [input,rank], B [rank,output]. In [output,input] weight storage, the merged delta is c*(A*B) transposed. Initialize B to zero, with A sampled at input-width-normalized scale, so initialization leaves outputs unchanged. Per-expert factors bind to kept expert slots in ascending original-ID order. Apply them to gate/up preactivations and down outputs. Dense supported sites are MLP gate/up/down and attention output. Router correction adds routerInput*Arouter*Brouter to raw router logits, with no LoRA c multiplier. It has output width E before pruning and gathers kept columns for a sliced student.

Upstream defaults: expert rank 128, dense rank 64, router rank 16, c=2. These are scale values, not c/r or alpha/r. Each family can be independently disabled with rank zero, including router-only healing. A bounded independent fixture can use smaller ranks and a simpler declared subset of sites; its report must state that subset. Shared-expert low-rank factors are an optional tied-factor variant; upstream forbids combining that variant with QAT. Numeric output casting can make unmerged adapter evaluation differ from merged/cast weights; validate the reopened exported model rather than assuming exact equivalence.

For teacher states r[t,d], student h[t,d], row weights w[t] and true unpadded sequence length T:

scale[d] = max(sqrt(sum_t r[t,d]^2 / T), 0.001)

pin(h,r,w) = sum_t w[t] * (sum_d ((h[t,d]-r[t,d])/scale[d])^2 / D) / max(sum_t w[t],1).

Average pin equally over pinned layer ends. Scale averages over ALL real positions, even positions whose pin weight is zero; it must exclude right padding. This is dimension-normalized MSE. The denominator floor of one means weights totaling less than one are deliberately not renormalized to a probability distribution. Default weights have floor .15, linearly increasing to one over 64 positions before answerStart, then remain one. With no answerStart, boundary is sequence end. General ramp formula: floor + (1-floor)*clamp((t-(boundary-rampLength))/max(1,rampLength),0,1).

Optional distribution matching uses Float32 log-softmax and KL(teacher || student) across the FULL vocabulary at specified positions. Weighted KL is sum(positionWeight*KL)/sum(positionWeight). It is not sampled-vocabulary KL or next-token cross-entropy to the observed token. Duplicate anchors/sampled positions contribute repeatedly in upstream behavior.

Phases and gradient reach:

* block: each block receives its teacher-clean input and matches teacher-clean end; no gradient crosses blocks; average block loss/gradients equally before one update.
* freerun: student runs end to end on its own states; pin each block end against clean teacher states; gradients cross blocks.
* dirty: each block receives detached student input, matches teacher-clean end, and optionally adds dirtyLambda times pin against teacher block applied to that same student input. Average over blocks; no cross-block gradient. The optional second target needs a live full teacher; a sliced student must reject it.
* end: end-to-end final-state pin times pinWeight (default 1), plus full-vocabulary weighted KL times klWeight (default 1). Includes fixed anchors plus deterministic per-step samples from a declared range (default sample cap 192).
* answer_kl: final pin times answerPinWeight (default .3), plus anchor KL times klWeight; gradients start at trainFromLayer. If a plan includes this phase, upstream freezes lower layers for the entire run, even if other phases follow.

The separate low-memory streamed block phase is not all of these phases. Its equivalence with in-memory block training requires the same rows, schedule, 1/blockCount gradient scaling, and no clipping; one cannot infer equivalence when applying global clipping separately per block. The newer block-sequential pipeline also has a clean+dirty frontier objective: average pin losses across both input forms (block zero needs only clean), and across rows in a step. These are separately named training modes, not interchangeable claims.

Sources: [healing overview](https://github.com/a1cd/Shears/blob/2938a6903df24ed6f9550df221192408d659d03d/docs/healing.md), [adapter public contract](https://github.com/a1cd/Shears/blob/2938a6903df24ed6f9550df221192408d659d03d/Sources/Shears/Healing/HealingAdapters.swift), [loss definitions](https://github.com/a1cd/Shears/blob/2938a6903df24ed6f9550df221192408d659d03d/Sources/Shears/Healing/HealingLoss.swift), [phase semantics](https://github.com/a1cd/Shears/blob/2938a6903df24ed6f9550df221192408d659d03d/Sources/Shears/Healing/HealingTypes.swift).

## Optimizer and schedule

Upstream uses AdamW WITHOUT bias correction. For each gradient g and parameter p, initial moments zero:

mNew = beta1*m + (1-beta1)*g; vNew = beta2*v + (1-beta2)*g^2

pNew = p*(1-lr*weightDecay) - lr*mNew/(sqrt(vNew)+epsilon).

Defaults beta1=.9, beta2=.999, epsilon=1e-8, weightDecay=.01. Router learning-rate multiplier scales both its Adam update and decoupled decay. Optional global clipping uses total L2 norm across all parameter gradients, scaling when at/above the threshold by threshold/(norm+1e-6). A loss nonfinite or greater than maxLoss (default 1000) applies no update. Distinguish attempted data steps from successful optimizer updates in schedules and artifacts.

Read learning rate at update count before increment. With warmup W>0, position q<W has lr=q*peak/W, including zero on the first update. Otherwise let L be total schedule length, C=max(1,L-W), u=min(q-W,C); lr=floor + .5*(1+cos(pi*u/C))*(peak-floor). Position includes optional offset. A declared length change replaces L from its activation position onward; it is not a restart at peak. Upstream defaults peak 1e-4, floor 1e-5, warmup20. Preserve optimizer moments, update count, deterministic row ordering, initialized factors, schedule settings, phase and data position for actual resume.

Source: [optimizer and schedule contracts](https://github.com/a1cd/Shears/blob/2938a6903df24ed6f9550df221192408d659d03d/Sources/Shears/Healing/HealingOptimizer.swift).

## Independently derived numerical fixtures

These values were derived from the mathematics above, not copied from upstream tests.

1. Generic routing: logits [ln(2),0,ln(3)] give full probabilities [1/3,1/6,1/2]. With k=2 choose IDs {0,2}. Unnormalized selected weights are [1/3,1/2] in ascending-ID order; renormalized weights [0.4,0.6]. Selected-logit routing has those normalized weights. If expert scales for IDs0,2 are [2,.5], healing weights become [.8,.3], totaling1.1.
2. Calibration with E=3 and three token rows: IDs [0,1], weights [.75,.25], output norms [4,2]; IDs [1,2], weights [.5,.5], norms [6,0]; IDs [0,2], weights [.25,.75], norms [8,4]. Counts [2,2,2]; masses [1,.75,1.25]; saliency sums [5,3.5,3]; REAP [2.5,1.75,1.5]. Keep2 by count yields [0,1]; by mass [0,2]; by REAP [0,1]. Batch partitioning must preserve these results.
3. Pruning: E=4, k=3, requested IDs [3,1,3] canonicalizes to [1,3], old1->new0 and old3->new1, newE=2 and newk=2. Every per-expert tensor must use that order.
4. Low-rank addition: x=[1,2], A=[[1],[.5]], B=[[3,-1]], c=.25, base output [4,5]. xA=2, delta=[1.5,-.5], adapted output [5.5,4.5]. The [output,input] merged delta is [[.75,.375],[-.25,-.125]]. Zero B produces exactly zero delta.
5. Pin: teacher [[2,0],[2,0]], student [[3,.002],[1,0]], w=[.5,1]. Scales [2,.001]. Per-position dimension-mean squared errors [2.125,.125]. Pin=(.5*2.125+1*.125)/1.5=19/24≈.7916666667. With w=[.1,.2], result .2375 because denominator floors at1. With all-zero weights result0. Appending masked zero padding must not change the scale or result.
6. Ramp: floor .2, rampLength4, boundary5 gives weights at positions0...6 [.2,.2,.4,.6,.8,1,1].
7. KL: teacher [.75,.25], student [.5,.5] yields .75*ln(1.5)+.25*ln(.5)≈.13081203594 nats. Equal distributions yield zero.
8. AdamW: p=1, g=2, m=v=0, lr=.01, wd=.1 gives mNew=.2, vNew=.004, pNew≈.9673772284. A bias-corrected implementation gives a materially different answer and must fail this compatibility fixture.
9. Schedule: peak=.1, floor=.01, W=2, L=6 gives lr at q=0,1,2,4,6 respectively [0,.05,.1,.055,.01].
10. Relative branch selection: with identity N, teacher vector [3,4] and candidate [0,4], single-position error=9/25=.36. A second equal-weight position with teacher [1,0], candidate [1,0] yields mean .18. This is distinct from cosine distance and from the pin in fixture5.

## Essential validation and safety of numerical claims

Check positive E,D,H, valid 1<=k<=E, exact shapes, bounded element products, finite tensors/logits/scores/weights, valid IDs, nonnegative weights, and enough evidence before selection. Validate token IDs and positions against bound vocabulary/sequence lengths for any real model integration. Reject empty observations/zero total search weight; explicitly declare whether empty pin evidence is accepted as zero or rejected. Upstream library preconditions are not a complete untrusted-input validation specification.

Useful tests: analytic routing/mixture fixtures; batch invariance of calibration; tie behavior; keep-all parity; deduplication, expert-map and all-tensor-axis consistency; zero-adapter parity; frozen teacher/base immutability; finite-difference gradients away from top-k boundaries for every trainable factor family; loss reduction on held-out teacher-state examples; actual lower parameter/storage count after pruning; exported/reopened forward parity under a declared tolerance; finite optimizer state and loss skips; deterministic seeded row schedule and resume; no held-out rows influencing expert selection. A decreasing training loss does not establish held-out model quality. Include no-healing, no-pruning, and low-rank-zero controls.

## Optional execution, memory and artifact contracts

A teacher prepass can save embedding and each block-end state once per row, with right padding trimmed. Bytes = sum_rows(T*D*bytesPerValue*(blockCount+1)). For T=10,D=4,float32,3 blocks this is640 bytes per row before headers. Lower target dtype rounds both targets and inputs to later teacher blocks. Manifest binds rows/tokens, block boundaries, dtype and teacher identity. Upstream checkpoint fingerprints include config/index/shard metadata and headers rather than all tensor payload bytes; in-memory fingerprints include names/shapes/dtypes and cannot distinguish same-shaped weight values. An independent implementation should bind actual weight hashes when claiming exact teacher identity.

The block-sequential pipeline retains only current clean/dirty frontier states, selects and heals one block, writes next frontier, then releases previous frontier. Its memory planner may refuse a budget before training and stop/checkpoint after a measured peak exceeds it. No estimate is a hard physical-memory guarantee. Recompute/kept activations, token chunks, layer windows and shared-prefix optimization must preserve the stated forward/gradient tolerance. Measured MLX allocation, process footprint and file-backed resident bytes are different quantities and should remain separate.

Public command families are select, prepass, heal, run, sweep, export and gguf. Configuration rejects unknown keys and resolves relative paths against its file directory. Rows are JSONL with key/tokens and optional pinWeights, answerStart, KL anchors/sample range, selection positions/weights and validation role. Duplicate row keys and empty rows are invalid. Stop/pause is checked between safe steps; resumable state contains adapters and optimizer, not just progress text. Upstream CLI uses exit3 for interrupted stop. An independent integration may use its own lifecycle conventions and must name them.

Sources: [CLI/pipeline contracts](https://github.com/a1cd/Shears/blob/2938a6903df24ed6f9550df221192408d659d03d/docs/cli.md), [memory](https://github.com/a1cd/Shears/blob/2938a6903df24ed6f9550df221192408d659d03d/docs/memory.md), [row interface](https://github.com/a1cd/Shears/blob/2938a6903df24ed6f9550df221192408d659d03d/Sources/Shears/Runner/RowFile.swift).

## Optional quantization, export and inference

QAT evaluates the merged weight after casting to the eventual export dtype, quantizing to the declared shipping format and dequantizing, with a straight-through gradient to full-precision factors. Export merges but leaves the weight unrounded, casts to that same export dtype, and lets the shipping converter quantize once. Do not quantize then cast and assume a fixed point. QAT manifests bind dtype and per-tensor formats; reject mismatched conversion, uncovered replacement types and importance-matrix quantization that training never used. Covered sites are dense MLP gate/up/down, attention output, kept experts gate/up/down; router, norms, q/k/v and embeddings are not covered. Upstream supports affine MLX, Q8_0 and selected GGUF formats. Quantizer byte parity and Q4_K_M tensor-type choices are an additional specialized feature, not implied by an independent MoE healer. Upstream oracle tests can skip without a separately built reference; byte-parity claims also depend on compiler floating-point contraction behavior.

HF export is Gemma-specific and text-only by default, omitting vision/audio weights and configs. A preserved multimodal config can instantiate missing random vision weights in another loader. Declare text-only scope and check missing/unexpected keys in the actual receiving loader. Merged/baked equivalence must be measured after serialization/dtype conversion.

Inference conveniences include local byte-fallback BPE tokenizer, external chat-template rendering, chunked prefill/KV-cache decoding, seeded temperature/top-k/top-p/greedy sampling, EOS/string stops, per-token full-distribution log probabilities, JSON-object constrained generation, and an OpenAI-shaped serial generation server. Tokenizer support is intentionally restricted and unsupported normalization/pretokenization components throw. Token vocabulary identity is UTF-8-byte based rather than Unicode-normalized string equality. Message text escapes control-token spellings before templating; template-generated markup alone creates special tokens. The HTTP service supports health, properties, model list, chat completions and template application. Tools are prompt text; generated tool calls are returned as content. Only n=1; JSON schema/grammar requests are rejected. This does not establish generic OpenAI compatibility or complete tool execution.

Sources: [QAT/export](https://github.com/a1cd/Shears/blob/2938a6903df24ed6f9550df221192408d659d03d/docs/quantization-and-export.md), [inference/server](https://github.com/a1cd/Shears/blob/2938a6903df24ed6f9550df221192408d659d03d/docs/inference-and-serve.md).

## Attribution, licenses, data and dependency boundaries

Verified root license: MIT, Copyright (c) 2026 Everett Wilber. Repository owner is a1cd. Reachable commit-author identities at the pinned revision are Everett Wilber and a1cd with the same GitHub noreply identifier; no additional co-author trailers were found. Do not treat GitHub's merge committer identity as authorship. No tracked AUTHORS, CONTRIBUTORS, CITATION, separate NOTICE, COPYING, or other license-named file exists at this revision; the tracked legal documents are LICENSE and THIRD_PARTY_NOTICES.md. Recursive text/header checks found the exceptions below, not a universal MIT-only repository.

Recommended research credit: “MoE pruning and teacher-guided low-rank healing informed by Shears, by Everett Wilber (a1cd), reviewed at 2938a6903df24ed6f9550df221192408d659d03d. Independently implemented from a behavioral specification; no Shears source or data incorporated.” Only use the final sentence if the implementation record confirms it. Research alone is not source incorporation or a legal clean-room guarantee. If source is later adopted, update notices to identify actual adapted components and preserve every applicable license/notice.

Exact upstream legal texts are retained in ThirdPartyNotices/Shears/LICENSE and THIRD_PARTY_NOTICES.md. SHA-256 of exact bytes:

* LICENSE (1071 bytes): `0d15676af34d68050f3f87b80c36bdbbd5429d44dfb643657efd33cb30ca0818`.
* THIRD_PARTY_NOTICES.md (4578 bytes): `e93a5445ea80632745f5e4e2a3ae2c23d2be45761337e1009a3cb71f8191947f`.

Exceptions and provenance statements verified IN THIS repository, without inspecting their upstreams:

* Gemma 4 model code and inference behavior are credited to mlx-swift-lm under MIT, Copyright (c) 2024 ml-explore; legal text is embedded in the notice. Other expert-bank comments identify mlx-lm ports, while the notice names mlx-swift-lm model/inference components. No independent verification of that underlying provenance was attempted.
* GGUF K-quant/Q5_0 quantizers and Q4_K_M tensor-type choices are credited to llama.cpp/ggml at a3a1c47 under MIT, Copyright (c) 2023-2026 The ggml authors; legal text is embedded in the notice.
* A Gemma 4 instruct chat-template test fixture is declared Apache License2.0, Google. Full Apache license text is not bundled in the two legal documents. No fixture was copied into Koda.
* Notebook translation data is declared Apache2.0 WMT24++ data, with authors Daniel Deutsch, Eleftheria Briakou, Isaac Caswell, Mara Finkelstein, Rebecca Galor, Juraj Juraska, Geza Kovacs, Alison Lui, Ricardo Rei, Jason Riesa, Shruti Rijhwani, Parker Riley, Elizabeth Salesky, Firas Trabelsi, Stephanie Winkler, Biao Zhang and Markus Freitag. Upstream cites their 2025 paper. Its data README pins dataset revision fd7405c06494bc66a57b25f55d217a72f96e60dc. It also includes generated Gemma translations via OpenRouter/NextBit and claims Apache2.0 model licensing. Those model/dataset terms were NOT independently verified; no model weights, tokenizer, templates, prompts, notebook data or generated translations were adopted. Do not infer redistribution/training permission for a separately obtained model or dataset from Shears' MIT license.
* swift-jinja is a dependency declared MIT by the notice; no copied source is claimed. Package also depends on mlx-swift and, off Apple platforms, swift-crypto. Their actual current licenses/transitive dependencies were outside this one-repository review and must be assessed if newly distributed.
* Linux CUDA packaging scripts obtain CUTLASS/CCCL headers and copy their licenses; docs describe BSD-3-Clause and Apache2.0 with LLVM exception. Release-binary packaging can also bundle system libraries and NVIDIA runtime dependencies. No release binary/dependency was downloaded or approved for distribution by this review.

The original Python/MLX healing recipe is described but no separate recipe author/license citation was found in this repository. Shears' own license is verified; underlying unstated recipe provenance is an uncertainty, not a basis to copy unseen code. All external author/model/data claims above are bounded by what the pinned repository declares.

Sources: [root license](https://github.com/a1cd/Shears/blob/2938a6903df24ed6f9550df221192408d659d03d/LICENSE), [exact notices](https://github.com/a1cd/Shears/blob/2938a6903df24ed6f9550df221192408d659d03d/THIRD_PARTY_NOTICES.md), [data provenance statement](https://github.com/a1cd/Shears/blob/2938a6903df24ed6f9550df221192408d659d03d/Notebooks/data/README.md), [package declarations](https://github.com/a1cd/Shears/blob/2938a6903df24ed6f9550df221192408d659d03d/Package.swift), [pinned tree](https://github.com/a1cd/Shears/tree/2938a6903df24ed6f9550df221192408d659d03d).
