# Jacobian lens: isolated behavioral and mathematical specification

Reviewed 2026-11-09 by an isolated research agent. The implementation coordinator must consume this specification and its provenance manifest without inspecting upstream implementation. This document supplies mathematical behavior and original implementation recommendations; it contains no copied implementation, translated code, upstream fixtures, or dependency internals.

The reviewed upstream is the public organization-owned [anthropics/jacobian-lens](https://github.com/anthropics/jacobian-lens), repository ID **1287583035**, commit **581d398613e5602a5af361e1c34d3a92ea82ba8e**, tree **e62c7b7cb72a4567fb2d5b3fcba13ccf6ec43494**. Package metadata names this repository and the companion paper, *Verbalizable Representations Form a Global Workspace in Language Models*. The commit is the initial release, committed 2026-07-02. Repository metadata, commit metadata, pinned tree, and text files were fetched through the GitHub connector. No checkout, raw-byte fallback, dependency repository, external model, or external corpus was needed. Every fetched text file's UTF-8 bytes matched its Git blob SHA-1 and byte count. Exact SHA-256 evidence is in the companion manifest.

## Scope and terminology

The upstream method is named **Jacobian lens**. A Koda feature may call its transported residual basis “J-space,” but that name must denote this fitted derivative transport rather than an arbitrary projection or ordinary logit lens. Upstream is reference code, explicitly unmaintained. Its broad model-layout compatibility is not evidence that every model family has been numerically validated.

The method estimates a dense linear map between two residual-stream sites using derivatives of a fixed model over a corpus. It does not learn vocabulary labels, minimize a supervised regression loss, reconstruct final activations by least squares, or fit a tokenizer-independent semantic embedding.

## Sites, axes, and indexing

Let a deterministic causal decoder have L residual blocks, constant residual width d, and vocabulary size K. Block indices are zero-based. H_l(x) has axes **[batch, token position, residual coordinate]** and is the output of block l, after that block's residual additions and before any final model normalization. It is not the embedding site, a block's input, an attention-only output, or an intermediate normalization result. One prompt is tokenized to integer IDs of shape [1,T]. The same prompt and positional context must produce identical activations across replicated batch elements.

Let t be the target block, by default L−1. Source indices l must satisfy 0≤l<t<L. Default sources are all blocks below t. Fitting accepts negative block indices resolved by adding L, then deduplicates and sorts sources. Explicit empty sources have no useful fit and should be rejected. The mathematical contract requires a nonempty source set. Upstream application requests use nonnegative block indices and reject unfitted sources when transport is enabled.

For a source l, regard the model tail as F_l^x(R), mapping a complete [T,d] residual sequence at the post-block-l site to the post-block-t sequence, with model weights and prompt-specific masks/position state fixed. Each source position is an independent differentiation coordinate. Define its block Jacobian:

\[
B_{l,x}(q,p)_{a b} = \frac{\partial H_t(x)[q,a]}{\partial H_l(x)[p,b]}.
\]

Rows a index target residual coordinates; columns b index source residual coordinates. Causality implies B(q,p)=0 for q<p. This is a **residual-to-residual derivative**. Neither final normalization nor the vocabulary head is differentiated to construct this operator.

## Exact fitting estimator

Choose a nonnegative leading-position exclusion s, default **16**. After tokenization and truncation, valid positions are

\[
V_x=\{s,s+1,\ldots,T_x-2\}, \qquad m_x=T_x-s-1.
\]

The first s positions and the last position are excluded on **both** source and target axes. A prompt is usable only if T_x>s+1. The final exclusion follows the upstream next-token-target convention even though fitting itself does not use next-token labels. The default fitting truncation limit is **128 tokens**.

For each accepted prompt, compute

\[
J_{l,x}[a,b]
=\frac{1}{m_x}\sum_{p\in V_x}\sum_{q\in V_x}B_{l,x}(q,p)_{a b}
=\frac{1}{m_x}\sum_{p\in V_x}\sum_{\substack{q\in V_x\\q\ge p}}B_{l,x}(q,p)_{a b}.
\]

Across N accepted prompts, the fitted operator is

\[
\bar J_l=\frac1N\sum_{x=1}^{N}J_{l,x}.
\]

Target cotangents are **summed**, source positions are averaged, and per-prompt matrices are averaged with **equal prompt weight**. There is no division by the count of source-target pairs, the number of future targets, the sequence length, or the residual dimension. Variable-length prompts do not receive token-count weight. A per-position estimator retaining only q=p is a different estimator and must carry a different identifier if offered.

This fit is the empirical mean of local derivatives at corpus activations. Dense matrices are accumulated in float32. No low-rank approximation, SVD truncation, identity subtraction, whitening, activation centering, fitted intercept, ridge regularization, singular-value normalization, or residual RMS rescaling is applied. Diagnostics that divide a matrix norm by sqrt(d) do not change the fitted operator. The empirical mean and floating-point arithmetic are approximations to a population derivative expectation; the reference derivative mechanism is automatic differentiation rather than numerical finite differences.

Skipped prompts do not increment N. Fitting fails when N=0. An independent native implementation should distinguish expected too-short prompts from invalid options or model failures rather than silently treating all failures as corpus skips.

For disjoint prompt shards i with counts N_i, merging is

\[
\bar J_l=\frac{\sum_i N_i\bar J_l^{(i)}}{\sum_i N_i}.
\]

Sources, target site, estimator settings, model/tokenizer binding, and width must agree. Matching matrix dimensions alone is insufficient, even though upstream merge validation is narrower.

## Exact derivative capabilities and bounded fitting

A model provider needs tokenization, deterministic residual forward, capture of the relevant post-block sites, exact model-tail continuation from an activation sequence, final decoding, and vocabulary decoding. Fitting keeps weights fixed and differentiates activations only. Training, optimizer state, next-token labels, and derivative access to the LM head are unnecessary.

For a VJP, seed target output coordinate a with cotangent

\[
C_a[q,c]=\mathbf1[q\in V_x]\mathbf1[c=a].
\]

The tail's VJP G_a[p,b]=∂〈C_a,F_l^x(R)〉/∂R[p,b], evaluated at the true residual sequence, supplies a row:

\[
J_{l,x}[a,b]=\frac1{m_x}\sum_{p\in V_x}G_a[p,b].
\]

An equivalent JVP construction seeds a source coordinate b simultaneously at every valid source position:

\[
D_b[p,c]=\mathbf1[p\in V_x]\mathbf1[c=b],\qquad
J_{l,x}[a,b]=\frac1{m_x}\sum_{q\in V_x}(DF_l^x(R)D_b)[q,a].
\]

Thus d VJPs or d JVPs are sufficient per source/target tail, without materializing a [T,d,T,d] Jacobian. Several coordinate seeds may be batched, with a final incomplete batch handled correctly. Multiple source sites can share a reverse graph. The upstream implementation uses output-dimension batches, default **8**, and repeats a prompt along the batch axis so each replica carries a different cotangent. Replicas must not interact. This batching is an execution technique, not an estimator parameter; changing batch size should change results only within numerical tolerance.

An API that returns detached hidden-state snapshots and final logits is enough to apply a prefit artifact, but is insufficient to fit. A native fitting provider must offer a differentiable exact tail or exact JVP/VJP itself. It must retain causal masks, token positions, rotary/relative positional state where applicable, and any required side state of the actual forward. Reusing detached or stale cached keys/values as constants can remove derivative paths and change the estimator. The reference disables generation caches during fitting. Arbitrary quantized or custom inference kernels cannot be assumed differentiable.

Finite differences are suitable as an independent derivative oracle on a small float64 model. If used to fit, declare an explicitly approximate estimator with step sizes and error diagnostics. Do not silently label finite differences, a synthetic linear map, or identity transport as upstream-equivalent fitting.

## Application and vocabulary decoding

For a column residual h∈R^d at fitted site l, transport is u=\bar J_l h. For a row-oriented tensor A of shape [...,d], transport is **A \bar J_l^T** and returns [...,d]. Matrix orientation is part of the artifact contract.

Define U(u) to mean the model's actual final residual decoder, including its final normalization and LM head. Typically

\[
U(u)=W_{out}\,\mathrm{Norm}_{final}(u)+b_{out}.
\]

If the model uses configured final logit softcapping, preserve it, for example S·tanh(z/S). Preserve tied or untied head weights, any head bias, normalization parameters/epsilon, and other actual output transforms. Upstream's adapter converts the residual to the head's dtype/device before final normalization and head evaluation. Its returned logits are converted to float32 for consumers.

The Jacobian-lens readout is **U(\bar J_l h)**. Ordinary logit lens is **U(h)**. Actual model logits are **U(H_{L−1}[p])**. Because U includes normalization, these expressions must not be replaced with an unnormalized vocabulary matrix projection, a precomputed linear product W_out J, or a Jacobian of logits. The fit and the final vocabulary decoder are distinct operations.

Application runs the prompt once and obtains selected layer/position residuals. With P selected positions it returns, per source layer, [P,K] float32 vocabulary logits, plus [P,K] actual final-layer logits and [1,T] input IDs. Positions preserve request order and may include Python-style negative indices or duplicates; absent selection means every position. Default application truncation is **512 tokens**. Fitting-position exclusions do not restrict later inspection positions. The prompt tokenization used at application must match the model and artifact binding.

The last block can be displayed as identity transport to show the actual model output. This is a comparison row, not a fitted source matrix. A fit to t<L−1 remains a map into that target site's basis; directly applying the final decoder then has a different interpretation. Upstream offers such a target option but does not retain target metadata in saved lenses. Native initial support should require t=L−1, or explicitly store and expose the nonfinal target and avoid describing it as a final-basis lens.

Top tokens are ranked by descending full-vocabulary logits. Upstream visualization assigns zero-based ranks through a descending sort; it does not specify portable tie-breaking. Native output should state rank origin and deterministic tie policy. Optional word-like display filtering must leave ranks relative to the full vocabulary. Softmax may be offered as a presentation transform, with its temperature stated; lens logits do not constitute calibrated truth probabilities.

## Artifact contracts and binding

The upstream fitted-lens serialization stores a mapping **J: layer index → [d,d]**, **n_prompts**, **source_layers**, and **d_model**. Save defaults to float16 storage; tensors become float32 when loaded. Serialized source_layers are redundant with the mapping's keys. There is no separate learned vocabulary projection. A fit checkpoint stores float32 running per-layer sums, accepted count, next prompt-list index, source layers, target layer, and skip_first. The next index is distinct from accepted count so skipped prompts cannot be counted twice after resume. Checkpoint writes are atomic. The upstream fitted artifact does not retain model revision, tokenizer fingerprint, target layer, maximum sequence length, corpus hash, fit dtype, or estimator version.

A native artifact should use a bounded, data-only format and record at least:

| Field group | Required meaning |
|---|---|
| Schema and method | Format version; estimator identifier for summed-valid-target, mean-valid-source, equal-prompt averaging; derivative engine and exact/approximate status |
| Tensor layout | Sorted nonempty source indices; target index; post-block site definition; d; matrix axes [target coordinate, source coordinate]; tensor dtype, endianness, shape, byte length, per-tensor checksum |
| Model identity | Model ID, immutable revision, effective config digest, exact weight/content digest or verified manifest, architecture/provider version, residual basis/site IDs, weight dtype and quantization status |
| Decoder identity | Final norm kind/parameters/epsilon, exact output head binding, optional bias/softcap or equivalent decoder fingerprint |
| Tokenizer identity | Tokenizer files/config and vocabulary digests, token-ID ordering, vocabulary size, normalization/pretokenization policy, special-token IDs, BOS/EOS insertion, truncation and chat-template policy |
| Fit conditions | s; maximum token length; N accepted and skipped counts; ordered corpus/tokenized-input digest; deterministic mode; numerical precision; target/source settings; implementation version and backend version |
| Resume state | Running sums/counts, next input index, fit-options and corpus identity; no reuse across incompatible bindings |

For a built-in demonstration model, bind an explicit deterministic weight-generation version and resulting weight digest plus byte/tokenizer policy rather than a nonexistent external checkpoint revision. A seed alone is insufficient if the generator/architecture can change. Persist full configuration and hashes. Reject artifacts with mismatched model revision, weights, tokenizer, residual site, target, width, or decoder; do not accept compatibility merely because d matches. Validate finite values, supported dtypes, expected byte counts, nonnegative counts, consistent tensor keys, and resource bounds before allocation.

This native format is a deliberate safety and reproducibility improvement, not a claim of upstream .pt binary interoperability. A .pt import feature would require an independently reviewed, data-only conversion path; executing general pickle payloads is outside the method contract.

## Model support and interpretation limits

The mathematical interface is a deterministic, causal, constant-width residual decoder with inspectable post-block sites and a matching final decoder. No specific architecture brand is mathematically required. The reviewed adapter recognizes common HuggingFace text-decoder layouts including Llama/Qwen/Mistral/Gemma-like families, Phi, GPT-2, GPT-NeoX, and some text decoders behind multimodal wrappers. Structural discovery alone is not proof of gradient correctness or of multimodal fitting semantics. Text-only forward is the reviewed path. Unsupported layouts or unavailable derivative tails need an explicit unsupported status.

Raw text is tokenized with truncation. The reviewed adapter may enable BOS insertion when a matching tokenizer exposes the setting; actual fast-tokenizer behavior can differ. Native fitting must record the effective IDs and BOS policy, not assume the flag guarantees a BOS. No external corpus or model weights are bundled upstream. README suggestions about corpus scale are descriptive: released experiments use 1000 sequences of 128 tokens and roughly 100 prompts are described as usable. These are not universal quality guarantees.

The readout describes a corpus-averaged local disposition of a residual vector through downstream computation. Applying a mean local derivative to an entire uncentered activation is not a guarantee that it reconstructs the actual final residual. It does not prove a token is present as a discrete internal concept, establish causal necessity, recover a model's private thoughts, or guarantee behavior under a large intervention. Corpus shift, context-dependent nonlinearities, tokenization, precision, target choice, and derivative outliers can affect interpretation. Identity-looking late-layer matrices are useful diagnostics, not universal correctness criteria.

## Independent native Swift implementation recommendation

Implement the estimator and application in first-party Swift. Use the already pinned MLX backend only through a provider whose differentiable activation-tail capability has been verified. This research did not inspect MLX sources or Koda implementation and makes no claim that an existing Koda generation interface already provides that capability. Keep ordinary logit lens, loaded fitted Jacobian lens, and locally fitted Jacobian lens distinguishable by method metadata and displayed provenance.

Genuine no-download fitting is feasible on a newly authored small causal decoder with deterministic fresh weights and a small vocabulary. Prefer actual cross-token attention and a smooth nonlinear residual transformation so the demonstration exercises both future-target summation and context-dependent derivatives. Use a complete prompt with enough valid positions for the selected s, or explicitly configure a smaller s in demo metadata. Differentiate the real demo forward with exact MLX activation derivatives or independent analytic Swift derivatives, accumulate dense float32 matrices, save the native artifact, reload it, and apply its readout. Such an artifact is a real fit for the demo model, not evidence of pretrained language semantics. A hardcoded identity or a convenient untrained projection is not a fit.

Avoid downloading external weights merely to demonstrate fitting. Initially mark pretrained model fitting unsupported unless the actual model provider supplies a correct derivative tail. Application of independently bound prefit artifacts may be supported separately. Fitting may allocate derivatives and write requested research artifacts while keeping model weights and user model files unchanged.

## Validation oracles and completion criteria

Use independently authored examples and mathematics rather than porting upstream fixtures. A useful validation suite covers these contracts:

1. **Exact derivative contraction:** on a tiny causal float64 model, form an explicit Jacobian independently and contract both position axes exactly as above. Match VJP and JVP fits to that result. Confirm q<p derivatives vanish.
2. **Axis orientation:** a non-symmetric known linear tail must produce the correctly oriented [target,source] matrix and row-tensor transport A J^T. A symmetric or identity-only case cannot reveal a transpose bug.
3. **Temporal normalization:** independently choose a causal linear temporal mixing operator. Its reference fit is the valid-source mean of valid-target derivative sums. The test must fail for same-position-only, pair averaging, and target averaging alternatives.
4. **Corpus weighting:** use variable-length prompts with distinct known derivatives and confirm equal prompt means, then verify count-weighted shard merge. Counting valid positions across all prompts is a different estimator.
5. **Real small-model fit:** run actual derivatives on an original nonlinear causal decoder with fixed deterministic weights, then reload/apply the produced artifact. Verify recorded actual output equals direct model final decoding, and baseline U(h) is distinguishable from U(Jh).
6. **Numerical derivative check:** compare randomly selected directional derivatives against central finite differences at several step sizes in high precision. Use this as an oracle, not the primary exact fitting implementation. For a nonlinear model, transport need not equal actual output.
7. **Precision and batching:** compare coordinate batch sizes including a remainder; verify float32 accumulation, finite outputs, and bounded serialization error for float16. Use declared absolute/relative tolerances rather than requiring backend bitwise equality.
8. **Binding and resume:** reject modified weights, tokenizer ordering, wrong site/target, mismatched corpus/options, malformed tensor metadata, and incompatible merge inputs. A skipped prompt followed by resume must not double-count later prompts. Reject zero accepted prompts.
9. **Readout behavior:** compare final norm/head/softcap decoding with actual model logits, test ordered/negative position selection and truncation, and state full-vocabulary rank/tie conventions.

Upstream tests support basic shape/dtype, orientation, layer-index validation, save/reload, position selection, merge weighting, resume, and skip handling. They do not establish pretrained semantic accuracy or cross-framework parity. The oracles above are recommended independent native evidence, not copied test data or a claim that those tests have already run in Koda.

## License and notice evidence

The repository license is **Apache-2.0**. Its README explicitly applies Apache-2.0 to code and Anthropic-authored synthetic prompt data. Models and corpora downloaded at runtime have separate licenses. The slice visualization names d3 under ISC and fetches it externally; that dependency was not inspected or downloaded and is unnecessary for a native view. No NOTICE or additional license/copyright file appears in the pinned recursive tree.

The 11,358-byte root LICENSE has SHA-256 **cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30**. The exact 69-byte Python notice header, including comment prefixes and trailing LF, has SHA-256 **0121edc9cf69e843d460427ac8b8ebaafc1799a88edcaac94041bd0a9c99110b**. Its text identifies Copyright 2026 Anthropic PBC and SPDX-License-Identifier: Apache-2.0. The HTML notice's two plain text lines plus final LF, excluding comment delimiters, have SHA-256 **0053ecf7b77686afcb2c5448d0091e887b3f23ee0ed18578650b47ce6bcc4302**. Exact occurrences and full-file hashes are in the manifest. No upstream source or fixture is delivered with this specification.

Primary pinned sources: [README](https://github.com/anthropics/jacobian-lens/blob/581d398613e5602a5af361e1c34d3a92ea82ba8e/README.md), [model interface](https://github.com/anthropics/jacobian-lens/blob/581d398613e5602a5af361e1c34d3a92ea82ba8e/jlens/protocol.py), [fitting contract](https://github.com/anthropics/jacobian-lens/blob/581d398613e5602a5af361e1c34d3a92ea82ba8e/jlens/fitting.py), [readout contract](https://github.com/anthropics/jacobian-lens/blob/581d398613e5602a5af361e1c34d3a92ea82ba8e/jlens/lens.py), [model adapter](https://github.com/anthropics/jacobian-lens/blob/581d398613e5602a5af361e1c34d3a92ea82ba8e/jlens/hf.py), and [LICENSE](https://github.com/anthropics/jacobian-lens/blob/581d398613e5602a5af361e1c34d3a92ea82ba8e/LICENSE). These are research evidence for the isolated analyst; the implementation coordinator should not open source links.
