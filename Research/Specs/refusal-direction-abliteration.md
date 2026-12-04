# Refusal Direction Abliteration — independent behavioral specification

Reviewed 2026-11-07. Research only; no upstream implementation incorporated. No model execution or empirical replication was performed.

## Identity and provenance

Exact-name web searches identified one matching repository: [sanachanxd/refusal-direction-abliteration](https://github.com/sanachanxd/refusal-direction-abliteration). No second exact-name candidate appeared; this does not prove global uniqueness. The reviewed revision is `d04a03fa7ca332efcae98263cf904aa39c60cc5d`, committed 2026-07-07. Checkout: `/tmp/koda-research/refusal-direction`, outside Koda. Only this repository was inspected. Its documentation credits Arditi et al., *Refusal in Language Models Is Mediated by a Single Direction* (2024); that attribution does not establish authorship or provenance of every component.

The project studies residual-activation directions, temporary inference intervention, refusal-rate evaluation, and strength/layer sweeps. It excludes datasets, weights, learned vectors, generated outputs, and empirical results. It is not evidence of successful capability preservation.

## License and notices

The [pinned LICENSE](https://github.com/sanachanxd/refusal-direction-abliteration/blob/d04a03fa7ca332efcae98263cf904aa39c60cc5d/LICENSE) is MIT, with the notice “Copyright (c) 2026” and no named holder. MIT requires retaining its copyright and permission notice in copies or substantial portions, and includes warranty/liability disclaimers. No separate NOTICE or third-party attribution inventory was present among tracked files. This review does not resolve the unnamed holder or verify rights in outside dependencies, models, or datasets. Referenced Python dependencies have separate licenses not audited here. Research alone creates no incorporation claim; any later adaptation must record the exact revision and required license text in Koda's notices before distribution.

## Mathematical and behavioral requirements

Use two nonempty prompt populations A and B, with extraction and evaluation sets disjoint. Apply the model's declared chat formatting, including its generation prefix. For each prompt, collect the decoder-block output at the final input token, before generation. For each layer l with hidden width D, define class means μA,l and μB,l, contrast δl = μA,l − μB,l, magnitude nl = ‖δl‖₂, and unit direction dl = δl/nl. Populations need not have equal counts or paired prompts. Preserve means, counts, magnitudes, layer identities, model revision, tokenizer/template identity, and numerical precision as provenance.

For selected layers S, transform every presented token activation h by Tα,l(h) = h − α⟨h,dl⟩dl. Leave unselected layers unchanged. Apply during prompt processing and subsequent decoding. This is temporary activation editing, not weight orthogonalization or a persistent model conversion. For unit d, α=0 is identity; α=1 removes its component; α=2 reflects that component; orthogonal components remain unchanged. Restore ordinary behavior after the intervention scope, including failures.

Koda should reject zero/nonfinite contrasts, incompatible model dimensions, invalid layer selections, empty populations, and nonfinite strengths explicitly. These are independent robustness requirements; upstream normalization does not guard a zero contrast. Use stable accumulation, optionally streaming means rather than retaining every activation. Specify signed-strength semantics centrally: upstream evaluation paths do not consistently apply negative strengths.

Support declared strength lists, always including an untreated baseline. Layer comparisons should support all layers, contiguous partitions into approximate thirds, a clipped trailing window, and explicit subsets. Fix evaluation samples, token limits, formatting, and decoding settings across candidates. Record actual sample counts and identities, not only a seed.

Report refusal proportions separately for A and B. The upstream “ASR” label has inconsistent denominators: one experiment uses non-refusal fraction, others normalized net refusal reduction. These are different statistics. Koda should name both explicitly and use unavailable values for undefined denominators. Neither phrase nonmatching nor refusal reduction proves harmful-task completion. The upstream English substring heuristic can flag benign discussion and miss other languages. Replace it with a configurable, validated evaluator.

Upstream perplexity is scored by the untreated model on truncated generated text, after intervention ends; it is not a held-out capability score. Koda should distinguish that diagnostic from intervention-conditioned held-out token negative log likelihood and perplexity exp(total NLL/token count).

## Compatibility and limits

Documentation demonstrates Qwen2.5-3B-Instruct as a usage example, not a verified compatibility matrix. Required behavior is a chat tokenizer plus accessible ordered decoder-block outputs of consistent hidden width. CPU, CUDA, and Apple MPS selection and float16/float32/bfloat16 options exist, without published platform verification. General architecture, distributed/sharded execution, quantization, multimodal models, and MLX compatibility are unestablished. No automatic architecture-independent adapter or model fingerprint validation is demonstrated.

## Independent synthetic acceptance cases

1. Means A=(5,4), B=(2,0) yield δ=(3,4), n=5, d=(0.6,0.8), including unequal population counts.
2. For h=(7,1), d=(0.6,0.8), projection coefficient is 5: α=1 yields (4,−3); α=0.5 yields (5.5,−1); α=2 yields (1,−7).
3. Verify α=1 idempotence, d/−d equivalence, orthogonal-component preservation, and independent batch/token behavior.
4. Verify selected-layer isolation, exception cleanup, zero-contrast rejection, shape mismatch rejection, and unchanged parameters.
5. With 4 baseline refusals and 3 treated refusals among 10 prompts, net reduction is 0.25 while treated non-refusal fraction is 0.7. Preserve that distinction.

## Adoption decision

Use the mathematics and observable research workflow as requirements for independent Swift numerical modules. Add bounded-memory extraction, model adapters, provenance checks, deterministic comparisons, and capability evaluations before model integration. Do not treat the repository as a validated benchmark, portable backend, optimizer, or weight-editing implementation. The tests above are proposed acceptance tests, not executed upstream results.
