# Initial Koda requirements

Status: initial requirements. The [first prototype](../Documentation/Prototype.md) now implements a bounded reference and real-model slice; remaining scope is documented there.

## Product boundary

Koda should support programmatic model weight editing, behavioral analysis, and mechanistic interpretability from Swift. Numerical computation, model adapters, activation instrumentation, interventions, optimization, scoring, evaluation, serialization, and command-line orchestration should have independent test boundaries.

The comparison framework is [Apple Evaluations](https://developer.apple.com/documentation/evaluations). See [comparison and integration direction](AppleEvaluations.md). Koda-owned implementation should use Swift wherever practical; some C++ is acceptable, including MLX's numerical backend. Keep Python outside the required core runtime. Competitive criteria still require measured validation.

## Initial functional slice

1. Load a supported small transformer and a reproducible input set.
2. Capture specified intermediate activations with explicit tensor axes and token selection.
3. Estimate a direction from two activation populations, with explicit normalization and degeneracy handling.
4. Apply reversible runtime interventions or parameter edits with documented differences.
5. Measure behavioral change and a separate preservation metric against a fixed baseline.
6. Search intervention parameters under a bounded trial and memory budget.
7. Export changed weights and a manifest sufficient to reproduce the result.

## Validation requirements

- Use independently derived small tensor cases for projections, rank and axis conventions, and zero/invalid inputs.
- Check restoration after every successful, failed, or canceled trial.
- Ensure baseline evaluation remains immutable throughout optimization.
- Record random seeds, data selection, model/tokenizer revisions, numerical precision, intervention coordinates, and metric definitions.
- Distinguish model-level evaluation from optimizer-only tests.
- Validate export by reopening it and checking tensor names, shapes, types and metadata.
- Measure peak memory and steady-state trial latency on actual hardware before making throughput or model-size claims.
- Treat model, tokenizer, task dataset, and software licenses separately.

## Open decisions

- Measured comparison criteria and optional interoperability with Apple Evaluations.
- First model family, model size, supported hardware, and minimum operating system.
- Which serialization and tokenizer components to adopt directly.
- Scope of first optimizer: independent parameters versus correlated/multivariate search.
- Advanced arbitrary-rank interventions require an independent mathematical specification and validation; no compatibility claim is established.
