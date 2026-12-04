# Weight-space programming: Koda assessment

Reviewed 2026-11-09. Primary paper: [Gradient-Free Weight Editing Reduces Overthinking in Qwen3.8-27B](https://concept.country/research/weight-space-programming.pdf), Concept Country, working paper v1, 8 November 2026. All six PDF pages were extracted and visually inspected. The coordinator read the published paper, not upstream repository implementation. The linked repository was assigned to a fresh isolated analyst; its separate source-free specification/provenance is listed below.

Exact downloaded PDF: 179,552 bytes, SHA-256 `8003956b1f9a4a461dbed067af7066a83389f44200ff9a6757a710dee6fa0f80`. A content-pinned copy is retained outside Koda in `~/Library/Caches/KodaResearch/weight-space-paper/weight-space-programming-8003956b1f9a4a46.pdf`. No paper/source implementation was copied into Koda-owned runtime during this review. This separation is not a legal clean-room guarantee.

## Recommendation

Add an independently authored **additive rank-one weight-edit primitive and controlled experiment protocol**. Existing contrast directions, scoped model ownership, scalar search, numerical checks, complete checkpoint materialization and audit separation supply much of the surrounding machinery. The new work is writer-input calibration, the additive operator, multi-matrix composition, randomized controls and generated-trace evaluation. This is a proposed implementation milestone, not a feature implemented by this review.

Full residual replacement is not a prerequisite for compiling this update into an actual downstream weight matrix. We do need genuine residual observations at a declared layer/boundary to fit a residual direction. The weight update then flows through the existing down-projection and residual addition. A Linear contribution must not be mislabeled as the whole residual stream.

The 27B Q8_0 experiment is outside this 16 GB Mac's practical exact-replication budget: the paper itself reports about 26.6 GB for the model before KV cache. Start with synthetic mathematical fixtures and a cached small dense checkpoint for numerical integration. A behavioral overthinking study needs a separately reviewed, compatible small reasoning checkpoint; success on the current non-thinking fixtures would not reproduce the paper's behavioral claim.

## What the paper reports

Sections 3–4 describe contrasts from generated reasoning traces, then an additive edit to nine MLP down-projections (even layers 32–48), selected on a separate training screen. The final experiment uses Q8_0 on the same GB10 inference setup across base, fitted edit and a norm-matched orthogonal random control. GPQA Diamond has 198 problems with two samples each; IFBench has 300 problems and LiveCodeBench v6 has 131, with one sample per problem on the latter two. These are author-reported results, not Koda measurements.

| Benchmark | Reported accuracy change, edit vs base | Thinking-token change |
| --- | --- | --- |
| GPQA Diamond | +4.3 percentage points, 95% CI [1.8, 7.1] | -30.0% |
| LiveCodeBench v6 | +13.0 points, [6.1, 20.6] | -29.2% |
| IFBench | +3.3 points, [-1.0, 7.7] | -54.1% |

IFBench's accuracy interval includes zero; its edit/control comparison is explicitly treated as borderline by the authors. The 54% number is not the GPQA token reduction. The paper supplies no measured joules/power protocol supporting an energy-efficiency percentage.

The method is gradient-free, but data-dependent: discovery uses 48 MATH training problems, six traces each (288 forward traces), correctness-based short/long comparisons and a further 64-problem screen. It does not establish a data-free edit or independence from selection data.

## Independently stated numerical contract

Use the Koda convention `W[output,input]`, finite unit output direction `d`, nonzero writer mean input `u`, positive calibration statistic `n = mean(norm(writer output))`, and finite scalar strength `alpha`. The proposed dense edit is:

```text
DeltaW = alpha * n * outer(d, u) / dot(u, u)
Wnew   = W + DeltaW
bnew   = b
```

For arbitrary input `x`, its exact-arithmetic output contribution is:

```text
DeltaY(x) = alpha * n * d * dot(u, x) / dot(u, u)
```

This is input-dependent steering. It equals `alpha*n*d` at `x=u`; it is not a constant vector added on every token. Mean output norm is distinct from the norm of mean output. Retain the original mean-input magnitude rather than silently replacing `u` by a unit vector without adjusting the coefficient.

For normalized `d`, the independent Frobenius identity is:

```text
normF(DeltaW) = abs(alpha) * n / norm(u)
```

A random unit `r` perpendicular to `d`, with identical `u`, `n`, strength and layer set, has the same pre-cast update norm. Reject degenerate/near-zero `u`, nonfinite inputs/outputs and invalid dimensions; explicitly normalize and record `d`. The paper does not fully specify every normalization/aggregation detail, so Koda must version these choices instead of claiming unverified bitwise upstream parity.

Synthetic tests should prove: the identity above; the response at `u`; arbitrary-input runtime/baked equivalence; orientation on a nonsquare matrix; unchanged bias; zero-strength identity; orthogonal control construction; equal pre-cast norms; and invalid/degenerate rejection. Independent Double reference tests precede native MLX validation. Float16/BF16 storage rounding and complete export/reload require separate measured tolerances. Matching analytical update norms does not guarantee matching realized post-cast or post-quantization deltas; measure both on reopened artifacts.

## Controls and experiment design to adopt

1. Freeze discovery IDs, contrast/calibration protocol, selected layers/strengths, primary acceptance criterion and audit sample manifest before confirmation. Calibration records must name the exact residual boundary, writer input/output axes, token masks, per-layer counts and weighting scheme.
2. Compare base, fitted edit and several seeded orthogonal random controls with the same matrices, numerical format, prompt/template, decoding parameters, cap and problem/sample identities. Store actual control vectors and realized matrix deltas, not only seeds.
3. Score complete per-problem paired effects. Repeated completions are nested samples, not independent problems; resample problems and retain all paired samples per problem. Validate exact `(problemID, sampleID, seed, arm)` coverage and reject duplicates, missing pairs, mixed caps/settings or incomplete arms.
4. Save one immutable result stream per arm/run and publish a census with every aggregate. The paper's appended-sample failure is directly relevant to Koda's provenance contracts; filtering only one downstream consumer is insufficient.
5. Retain termination reason, thinking-token and answer-token counts, cap hits and correctness. Treat censored/truncated outputs separately. A shorter capped trace does not alone establish more efficient successful reasoning.
6. Check dose response on discovery, then freeze it. Reopen exact exported variants and evaluate each quantization independently; an effect in Q8_0 does not establish an effect in BF16 or MLX 4-bit.

For projective edits, equal strength and unit directions do not by themselves match perturbation norms: the norm also depends on the original matrix. Measure and match the actual update rather than reusing the additive-control argument.

A confidence interval crossing zero is not evidence that a random control is equivalent to baseline. The paper's positive edit/control comparison supports a difference from that sampled control; multiple independent control seeds are needed to characterize the random-edit distribution. The paper itself identifies that limitation. Our controls should improve on that design.

## Limits and evidence gaps

The paper is a working study of one model size/family, one selected additive edit and one inference setup. The 32k confirmation cap causes substantial truncation; the longer-cap check is still incomplete (5 of 48 sample-pairs reported). All benchmark arms use Q8_0. The results do not establish uncapped reasoning improvement, arbitrary-model transfer, BF16/4-bit transfer, energy savings or general capability preservation.

At the isolated repository pin `01b8389db4884b467af8970cfb7f64a91abbd051`, the analyst verified Apache-2.0 plus NOTICE and found aggregate results/seed-stability output. The raw/graded run files, edit/control specifications, direction tensors and converted-weight digests described by the paper were not present in that snapshot. Aggregate arithmetic can be checked; the empirical pairing, grading, seeded bootstrap, actual matrix updates and final model deltas cannot be independently reproduced from that tree. This is an availability finding at the reviewed revision, not a claim that the artifacts cannot exist elsewhere.

The coordinator did not inspect the repository. See [isolated behavioral specification](Specs/weight-space-programming.md) and [repository provenance](Artifacts/weight-space-programming-repository.json). Repository licensing does not by itself settle the paper, benchmark datasets, base-model weights or separately distributed edited artifacts; no upstream code was incorporated here.

## Implementation follow-through

The first three implementation steps are complete: typed writer calibration and the independent additive operator/control generator; multi-matrix runtime/baked/reopened experiments with cancellation-safe restoration; and immutable generation ledgers with problem-level paired comparisons. The public MLX generation API was reviewed by a separate isolated analyst before use. See [the implemented contracts](../Documentation/AdditiveWeightEditing.md) and [local measurements](../Documentation/Validation-Additive-2026-11-09.md).

Small-model BF16 experiments preserved serialized weight bits and reproduced reopened logits/tokens exactly, but exceeded the declared runtime-versus-baked precision tolerance. They remain experimental patches. No paper reproduction or reasoning-efficiency benefit is established. A modest preregistered reasoning study on a compatible checkpoint within memory remains future work; keep ARC test data out of parameter/direction selection.
