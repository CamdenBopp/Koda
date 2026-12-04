# TPE behavioral specification for Koda

Status: research specification, not an implementation or a claim of numerical parity. Inspected 2026-11-07. Intended target: an independently authored, native Swift optimizer for model-weight editing experiments. This document describes mathematical behavior and public integration contracts; it contains no upstream implementation snippets, translations, or detailed internal code structure.

## Provenance and informational isolation

- Canonical repository: [sile/tpe](https://github.com/sile/tpe), corroborated by the repository's package metadata and README.
- Revision inspected: `276dc12037adf6a83203f2314ce3881e71d3e993`, committed 2026-05-21, subject “ci: pin GitHub Actions to commit SHA hashes”. Package metadata reports version 0.3.1, Rust edition 2024, minimum Rust 1.88.
- Research checkout: `/tmp/koda-research/tpe`, outside `~/Koda`. Checkout was clean after inspection. No Rust source was copied into Koda.
- Scope: only this repository's README, package manifest, license, and Rust source were inspected. No other repository source was inspected, especially no Heretic source. Search discovery results are not treated as implementation evidence.
- This is informational isolation, not legally guaranteed clean-room development: the specification's author inspected the upstream source. An implementer can work from this language-neutral document without reading it.
- Evidence labels below: **Verified** means established from this pinned repository; **Derived** means mathematical consequence or an independently calculated fixture; **Proposed** means Koda policy, not an upstream guarantee; **Absent** means not found in this inspected implementation, not a universal claim about TPE.

Stable evidence links: [README](https://github.com/sile/tpe/blob/276dc12037adf6a83203f2314ce3881e71d3e993/README.md), [package metadata](https://github.com/sile/tpe/blob/276dc12037adf6a83203f2314ce3881e71d3e993/Cargo.toml), [optimizer public contract](https://github.com/sile/tpe/blob/276dc12037adf6a83203f2314ce3881e71d3e993/src/lib.rs), [range contract](https://github.com/sile/tpe/blob/276dc12037adf6a83203f2314ce3881e71d3e993/src/range.rs), [continuous density evidence](https://github.com/sile/tpe/blob/276dc12037adf6a83203f2314ce3881e71d3e993/src/density_estimation/parzen.rs), [categorical evidence](https://github.com/sile/tpe/blob/276dc12037adf6a83203f2314ce3881e71d3e993/src/density_estimation/histogram.rs).

## License and notices

**Verified:** the manifest declares MIT and the repository includes the MIT license. Copyright notice: `Copyright (c) 2020 Takeru Ohta <phjgt308@gmail.com>`. [Pinned license](https://github.com/sile/tpe/blob/276dc12037adf6a83203f2314ce3881e71d3e993/LICENSE). SHA-256 of the inspected LICENSE file: `b4b64d85c90af75f989b13286b82da9059dd2e3428e3923608d20190af87aaa8`.

MIT permits modification, distribution, sublicensing, and commercial use, subject to including the copyright and permission notices in copies or substantial portions. It includes warranty and liability disclaimers. If Koda incorporates upstream code or substantial portions, preserve the complete original LICENSE text in distributed third-party notices and identify this package and revision. An independently written implementation of mathematical behavior should keep this research attribution; this document does not determine whether a particular implementation is legally derivative. Do not represent it as endorsed by the upstream author.

**Verified:** the only runtime dependency declared here is `rand` version 0.10. Development dependencies are `nojson` and `tempfile`. Their source and licenses were not audited. A native Swift implementation need not import them. Adopting a Rust binary or bridge would require a separate dependency and distribution-notice review.

## Optimizer behavior

**Verified:** each optimizer handles one scalar parameter and minimizes an objective. A caller can create one optimizer per parameter, ask each for a value, evaluate the combined configuration, then tell each optimizer the same resulting objective. This models marginal densities, not interactions or a joint posterior. The name “tree-structured” does not provide an automatic conditional search-space engine.

Let history contain N observations `(x, y)`. Sort by increasing objective. Let `gamma` be the good fraction and `C` the candidate count. Defaults are `gamma = 0.1` and `C = 24`. Reject gamma outside the inclusive interval [0,1], including NaN; require C to be a positive integer. Partition the first `ceil(gamma * N)` observations into good history and the remainder into bad history. Build densities `l(x)` and `g(x)` from the respective parameter values. Draw C independent candidate values from l and return a candidate maximizing:

`score(x) = log l(x) - log g(x)`.

**Derived:** maximizing this score maximizes `l/g`. Under the usual TPE decomposition, expected improvement is proportional to `1 / (gamma + (1-gamma) g/l)`; for interior gamma this produces the same ordering. The repository calls its score EI, but does not compute the objective-valued expected-improvement integral. Gamma endpoints are accepted even though this EI interpretation degenerates.

**Verified:** objective NaN is rejected; positive and negative infinity are accepted. A parameter outside its half-open range is rejected, except NaN parameter values are accepted to represent inactive conditional parameters. These observations still participate in objective sorting and the split, but their NaN parameters are excluded from fitting densities. Thus the split is based on total trial count, not active sample count. History can be enumerated for persistence; enumeration is not promised to preserve insertion order. Asking does not add a trial. There is no reservation or pending-trial mechanism.

**Proposed:** use typed inactive values instead of floating-point NaN. Preserve a stable trial identifier for objective ties. Adopt a documented total objective order, including infinities and signed zeros, or deliberately narrow the public contract to finite objectives plus an explicit failure outcome. Never silently turn evaluation failures into successful low objectives.

## Continuous domain and density

**Verified:** numeric domains are `[a,b)` with positive finite width `W=b-a`. Empty, reversed, NaN, infinite-width, and overflow-width ranges fail construction. There is no built-in logarithmic transform. Callers may transform parameters explicitly, provided fitting, scoring, and trial recording use consistent coordinates.

For one partition with n usable samples, add a prior mean at `(a+b)/2`, yielding `M=n+1` means. Sort them `m_0 ... m_(M-1)`, retaining duplicates. Assign Gaussian standard deviations as follows:

- For an interior mean use the larger distance to its adjacent means.
- If M is at least two, use the adjacent-mean distance for each outermost mean.
- If M is one, use the larger distance from the sole mean to either domain endpoint.
- Clamp every standard deviation to `[W/min(100,1+M), W]`.

This prevents repeated means from creating zero-width kernels. All M components have equal weight before restriction to the domain. Define standard normal density `phi` and cumulative distribution `Phi`. With `q(x) = sum_j phi((x-m_j)/sigma_j)/sigma_j` and `Z = sum_j [Phi((b-m_j)/sigma_j)-Phi((a-m_j)/sigma_j)]`, the in-domain density is:

`p(x) = q(x)/Z`, for `a <= x < b`.

**Derived:** sampling an equally weighted Gaussian component, drawing from that Gaussian, and rejecting the entire draw when it leaves the domain produces this density. It is a globally truncated mixture. Independently truncating every component and then giving all truncated components equal weight generally produces a different density. Implement either an equivalent rejection sampler or a mathematically equivalent direct sampler; candidate scoring must match its actual sampling law.

**Verified:** with no samples the prior is a single Gaussian centered at the midpoint with standard deviation W/2, restricted to the range. There is no uniform default continuous startup, no minimum-observation threshold, and no explicit random-startup trial count. Both partitions have this same prior when history is empty; all candidates therefore have equal scores. The repository recommends supplying initial random observations externally to reduce small-sample bias.

**Proposed:** evaluate log mixtures with a stable log-sum-exp operation and use an accurate standard-library or independently selected normal CDF. Upstream uses an approximate CDF, so do not claim bitwise parity. Define density outside support as zero/log density negative infinity; upstream direct density queries do not enforce this support restriction, so that stronger contract is a Koda improvement. Guard extreme finite bounds: `(a+b)/2` may overflow although W is finite, and very narrow W may underflow bandwidths. Use an overflow-resistant midpoint and reject numerically unrepresentable domains. Put cancellation or a bounded fallback around rejection sampling, with an explicit diagnostic if a numeric problem prevents progress.

## Categorical and integer domains

**Verified:** the intended categorical domain has K choices indexed by integers 0 through K-1. K must be nonzero. For one partition containing n categorical samples with category counts `c_k`, the probability is `P(k) = (c_k+1)/(n+K)`. Sampling returns an integral category index. This is additive-one smoothing, leaving every category possible; empty history gives the uniform distribution. Category ordering has no distance meaning in this density.

**Verified limitation:** categorical observations are represented as floating-point values. Fractional in-range values are grouped by their floor. The generic histogram facility assumes a zero-based category range and can be misused with other numeric ranges. **Proposed:** expose named category identifiers or validated integer indices, reject fractional values, require zero-based internal indices, bound cardinality and allocation size, and persist category mapping/order. Do not model choice labels as floating-point raw values.

**Absent:** a dedicated integer distribution, quantized numeric density, integer step size, and log-integer policy. **Proposed:** provide two explicit choices: unordered finite choices through the histogram, or ordered integer support through a separately specified quantized continuous model. For the latter, define cells around legal integers, integrate Gaussian mass over each clipped cell, normalize over legal cells, and sample/score those same masses. Do not simply round a continuous suggestion while scoring its unrounded density. Include endpoint and step-size rules; using a continuous exclusive upper bound without such rules can omit the final legal integer or overweight clipped endpoints. Integer support is an extension requiring its own acceptance tests, not a verified port feature.

## Startup, reproducibility, and operational limits

**Proposed:** expose an explicit startup budget (for example, a configurable number of uniform numeric and uniform categorical trials), separately recorded from density-guided trials. Treat this as a Koda policy with a version, not as upstream behavior. If matching the inspected behavior is desired, choose zero external startup and use the priors described above.

**Verified:** randomness is supplied by the caller on every ask; the optimizer has no internal seed setting. The README demonstrates a seeded RNG, but its exact numerical trajectory is not a portable contract. **Proposed:** select and document a Swift PRNG algorithm and version; persist full PRNG state, configuration, ordered observation identifiers, transform definitions, and category mappings. Identical history, random state, algorithm version, and tie rules should reproduce suggestions within the declared platform/math guarantees. A seed alone does not promise identical results across language runtimes or changed floating-point implementations. Parallel runs need deterministic independent streams or a fixed ask/evaluate/tell ordering.

**Absent:** batch diversity, asynchronous pending-trial handling, concurrency coordination, cross-parameter correlation modeling, constraints, automatic trees, multiobjective search, noisy-observation uncertainty, pruning, optimization stopping rules, and native checkpoint serialization. Adding these requires Koda policy. Candidate count controls a finite search of the acquisition score, not a guarantee of its global maximum. Repeated asks without new tells can repeat suggestions. The full observation history is retained; long searches need a performance budget and explicit retention policy. No upstream quality benchmark was run for this research artifact.

## Independently derived synthetic acceptance tests

These fixtures originate from the equations above and deliberately avoid upstream example outputs or copied tests. They are proposed tests for Swift; they have not been executed against a Swift implementation. Mathematical numerical values below were computed independently with Python's standard `math.erf`, not by running the Rust optimizer.

1. Domain validation: accept `[-3,2)`, include -3, exclude 2; reject `[2,2)`, `[3,2)`, NaN endpoints, infinite endpoints, and finite endpoints whose subtraction overflows. Add a very large same-sign endpoint pair to test midpoint safety.
2. Split counts: with N=13 and gamma=0.2, exactly three objectives enter the good partition. Gamma=0 yields zero good observations, gamma=1 yields all 13. Reject gamma=-0.01, 1.01, NaN, and C=0. Use unique objective values to avoid dependence on a tie policy.
3. Categorical prior: for K=4 and no observations, probabilities are `[1/4,1/4,1/4,1/4]`. For observations `[0,0,2]`, expected probabilities are `[3/7,1/7,2/7,1/7]`; their sum is one and unseen labels remain sampleable.
4. Candidate scoring: with two categories, good counts `[3,0]` and bad counts `[0,3]` produce ratios 4 and 1/4, hence scores `log(4)` and `-log(4)`. An injected candidate sequence containing both must choose category 0. Equal-score handling must follow Koda's documented tie rule.
5. Empty continuous prior: on `[0,1)` the mean and standard deviation are both 1/2; the density is symmetric about 1/2 and integrates to one. Empirical samples must remain in support. Its mean is 1/2, but it is not uniform.
6. Continuous mixture fixture: observations 1/4 and 3/4 on `[0,1)` plus the midpoint prior yield means `[1/4,1/2,3/4]`, all sigma=1/4. Z is approximately 2.6344894321774674 and rejection acceptance approximately 0.8781631440591559. Densities at 0, 1/4, 1/2, and 3/4 are respectively approximately 0.4560937474643610, 1.0550871268584436, 1.3405006961215937, and 1.0550871268584436. Use tolerance suited to the chosen CDF; 1e-6 allows the upstream-style approximation, while an accurate CDF should support tighter tolerances. The value at 1 is excluded from support even though the left-hand limiting density is positive.
7. Bandwidth floor: ten observations all equal to 1/2 on `[0,1)` plus the prior give M=11 identical means and every sigma=1/12. Verify positive finite density and termination. For M>=99, the bandwidth floor is W/100.
8. Conditional inactivity: include an inactive parameter paired with the lowest objective. It consumes a good-partition position but contributes no kernel/count; verify the resulting good density uses only its remaining active values plus prior. Objective NaN must fail without mutation; inactive parameters are allowed only through the explicit inactive representation.
9. Normalization and sampling: numerically integrate several independently specified bounded mixtures; compare empirical bin frequencies to integrated masses, using statistical confidence intervals rather than exact random sequences. For a categorical `[3/7,1/7,2/7,1/7]` distribution, use a multinomial goodness-of-fit test with a fixed independent seed and documented tolerance.
10. State behavior: ask without tell leaves observation count unchanged. Replaying a checkpoint with full RNG state reproduces subsequent suggestions under the same implementation version. Repeating only trial history with a different RNG state need not reproduce suggestions.
11. Proposed integer extension: support `{2,4,6}` has exactly three outcomes; verify cell masses sum to one and all sampled outcomes are legal. Test that quantization preserves the last endpoint and that score uses integer mass. This is not an upstream compatibility test.
12. Integration smoke test: minimize `(x-0.3)^2` on `[-1,1)` with an irrelevant named category and a fixed finite evaluation budget. Compare distributions of best loss across multiple predetermined seeds against uniform search. Report effect size and failure rate; avoid asserting a guaranteed optimum from one random run.

## Public API and Koda integration concepts

**Proposed:** keep the optimization engine independent of SwiftUI, model tensor formats, inference runtimes, and filesystem access. A domain value should represent bounded continuous, categorical, or an explicitly defined ordered-integer extension. Configuration should contain gamma, candidates, startup policy, objective direction, and algorithm version. An ask operation takes an RNG or owns a serializable random stream and returns a typed suggestion plus a trial identifier. Tell consumes a validated active/inactive value and scalar objective; a trial journal records provenance, evaluation metrics, and model/edit configuration. A density abstraction needs only fit, sample, and log probability/mass operations; it should not leak platform-specific implementation details.

Use TPE to suggest small sets of edit controls, such as interpolation strength, selected layer group, or bounded regularization scale, rather than one optimizer per model weight. Evaluate suggestions through Koda's existing model-validation workflow and store original model identity and deterministic evaluation configuration beside observations. Define objective normalization and direction once. Conditional parameter activation belongs in the experiment coordinator. Run state mutation in a serial actor, support evaluation cancellation, and persist completed trials separately from pending trials. A native engine can expose density/score diagnostics for analysis without promising that a higher acquisition score means a better realized model.

## Recommendation

Implement an independently authored Swift core from the behavioral equations and acceptance tests if TPE is needed. The upstream API is compact enough to serve as a behavioral reference, and MIT permits a direct port with preserved notices, but a Rust bridge adds a toolchain and dependency surface without solving integer domains, conditional coordination, or asynchronous evaluation. Start with continuous and categorical scalar domains; explicitly label integer, startup, and orchestration choices as Koda extensions. Keep reproducibility local to the versioned Swift implementation; do not promise Rust sequence parity. Before production adoption, validate numerical extremes, cancellation, density normalization, and multi-seed optimization quality on Koda-sized experiment spaces.
