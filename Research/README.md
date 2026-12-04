# Repository research

Each report records the exact upstream repository, reviewed commit, license evidence, capabilities, limitations, independent behavioral requirements, and validation ideas. Claims from the initial project suggestions are hypotheses until verified.

Assessment and implementation direction: [Assessment.md](Assessment.md), [Architecture.md](Architecture.md), and [Requirements.md](Requirements.md).

Reviewed candidates:

- MLX Swift: tensor computation and GPU execution.
- Lethe: directional interventions and behavioral optimization; exact identity to verify.
- sile/tpe: a compact TPE optimizer.
- Optuna: broader sampling, trial tracking and pruning.
- swift-safetensors: serialization; exact identity and tensor bridge to verify.
- TransformerLens: activation instrumentation and analysis.
- refusal-direction-abliteration: extraction and intervention methods; exact identity to verify.
- abliteration-toolkit: projection and orthogonalization; exact identity to verify.
- LM Evaluation Harness: tasks, scoring and aggregation.
- Hugging Face Evaluate: metrics and comparisons.
- Swift Transformers: tokenization and model interoperability.

Upstream source remains outside this project and is visible only to the assigned repository analyst. Reports must not include copied or translated implementation code. Ambiguous project names must remain unresolved until evidence supports a unique match. Heretic source is excluded.

These controls support information separation, not a legal clean-room certification. Research reports do not themselves indicate incorporated code. Required notices for dependencies or adaptations must be collected before incorporation or distribution.

Apple comparison: [AppleEvaluations.md](AppleEvaluations.md). Language direction: maximize Swift, permitting some C++ for justified native dependencies.

- [Kapitsa](Specs/kapitsa.md): separately reviewed native inference backend, numerical comparison workflows and cache/speculation constraints.
