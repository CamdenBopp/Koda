# abliteration-toolkit: isolated behavioral research

Reviewed 2026-11-07. Scope: this repository only; no referenced implementation was opened. No upstream code, translations, or internal decomposition is included here.

## Identity and provenance

The descriptor “MIT small documented projection/orthogonalization implementation” uniquely matches [doctum-consilium/abliteration-toolkit](https://github.com/doctum-consilium/abliteration-toolkit): its public description advertises a small documented library plus a tutorial, and the checked-in package identifies itself as version 0.1.0. Other similarly named search results were not inspected.

Pinned revision: `0bfcd42f5709ca82c8385c34ce51ad594e196eee` (commit dated 2026-06-21). Detached research checkout: `/tmp/koda-research/abliteration-toolkit`, outside Koda. Evidence is the pinned [README](https://github.com/doctum-consilium/abliteration-toolkit/blob/0bfcd42f5709ca82c8385c34ce51ad594e196eee/README.md), [package metadata](https://github.com/doctum-consilium/abliteration-toolkit/blob/0bfcd42f5709ca82c8385c34ce51ad594e196eee/pyproject.toml), license, and direct inspection at that revision.

The [LICENSE](https://github.com/doctum-consilium/abliteration-toolkit/blob/0bfcd42f5709ca82c8385c34ce51ad594e196eee/LICENSE) is MIT, copyright 2026 Yann Smatti. Copies or substantial portions require preservation of the copyright and permission notice; the license also contains warranty/liability disclaimers. No separate NOTICE file was found. The README acknowledges an article and earlier research/implementation influences; those acknowledgments are not independent license verification of the referenced works. Research alone does not imply incorporation. Any later actual adaptation needs its revision and complete required license text recorded in Koda's notices. Model weights and datasets have separate terms, unverified here.

## Language-neutral mathematical requirements

For two nonempty sets of residual vectors with common dimension d, form the difference of their means, r = mean(A) − mean(B). A unit candidate is u = r/||r|| when r is nonzero. This identifies a statistical contrast; it does not establish that the contrast exclusively represents refusal.

For a vector x, projection onto a nonzero direction r is r(x·r)/(r·r). Directional removal is x minus that projection. Apply this independently to every vector along a declared residual axis. Sign changes and nonzero rescaling of r should preserve the result within numerical tolerance.

For a linear map W whose outputs inhabit residual space, require W′ = (I − uuᵀ)W. If residual coordinates occupy the other storage axis, the equivalent transformation acts on that axis. Every transformed output must be orthogonal to u within dtype-aware tolerance. The map's orthogonal components must be preserved. These equations are independent mathematical requirements, not implementation instructions copied from upstream.

Observed numerical behavior uses small additive denominator regularization, so exact projection identities are only approximate and become weak near zero. Koda should explicitly define zero/near-zero, invalid-shape, empty-input, and nonfinite policies; upstream behavior should not silently become its contract.

Observable workflow: collect final real-token activations consistently across contrast sets; estimate candidates by layer; evaluate candidates before committing; support temporary activation intervention and persistent weight editing. Temporary intervention must be removable. Persistent edits affect residual-writing transformations, with orientation and model compatibility explicitly checked.

## Maturity and limitations

This revision has three commits and version 0.1.0. It includes lightweight numerical tests and documented examples; this review did not execute them or run a model. No performance or behavioral efficacy claim is validated here. The README notes possible capability degradation and excludes quality-recovery training.

Model editing assumes a particular decoder family rather than universal architecture compatibility. Biases, tied parameters, unsupported tensor layouts, quantization, and rollback need explicit Koda handling. Padding deserves attention: the reviewed final-token behavior assumes right padding; counting real tokens alone is insufficient for left padding. Candidate magnitude ranking and text-pattern refusal scoring are heuristics, not reliable behavioral certification. Retaining every layer's activations and materializing float32 weight edits can consume substantial memory. Projection does not guarantee elimination of any semantic behavior across all prompts.

## Original synthetic acceptance cases

Use only constructed vectors, with no model download:

- A = {(4,3), (2,5)}, B = {(0,3), (2,1)} gives raw contrast (2,2).
- Removing direction (1,1) from (7,1) yields (3,−3). Repeating the operation preserves that result; direction (−4,−4) produces the same result.
- For W with rows (6,2,−2) and (0,4,2), removing direction (1,1) yields rows (3,−1,−2) and (−3,1,2). Check both storage orientations and arbitrary input combinations.
- Verify zero-direction policy, rejection of empty/nonfinite inputs, batch equivalence, Float32 tolerance, and absence of unintended mutation.
- A mock sequence with left padding and one with right padding must select the same final real-token feature. Temporary intervention must restore baseline after an exception.

## Swift applicability

Implement these small operations independently using Swift arrays initially; Accelerate or MLX are candidates after measurement. Keep numerical contracts independent of model adapters. Use explicit residual-axis metadata, stable accumulation, and chunked edits with memory estimates. Stage persistent changes transactionally with rollback and alias detection. Evaluate capability and behavior separately from algebraic correctness. This report supplies research requirements for review, not approval to implement or distribute upstream material.
