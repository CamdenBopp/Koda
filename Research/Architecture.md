# Proposed Koda architecture

Status: provisional; based on isolated repository reports, not validated runtime integration.

## Module boundaries

| Module | Responsibility | Must remain independent of |
| --- | --- | --- |
| KodaCore | Tensor descriptors, model/artifact identity, experiment records, typed errors | GPU runtime, UI |
| KodaNumerics | Direction estimation, projection math, stable divergences, scalar reference oracles | Model loading |
| KodaOptimization | Typed domains, seeded search, scalar TPE, trial journal and replay | MLX, tokenizers, evaluation framework |
| KodaModels | Architecture adapters, tokenizer boundary, model/parameter metadata | Specific evaluation tasks |
| KodaActivations | Named observation/intervention sites, bounded capture, patch alignment | Search implementation |
| KodaEditing | Reversible edit sessions, bias/tied-weight policy, transaction validation | UI, external evaluation tooling |
| KodaScoring | Pluggable output scorers and aggregation | Weight mutation |
| KodaEvaluation | Baseline/candidate comparisons, datasets, task execution, final audit | Specific optimizer |
| KodaSerialization | Checkpoints, shards, edit bundles and manifests | Evaluation framework |
| KodaMLX | MLX-backed numerical and model execution adapters | Experiment policy |
| KodaCLI | Command orchestration and reproducible artifacts | UI |
| Koda | Public umbrella library | Application-specific policy |

These are ownership boundaries, not a commitment to create twelve empty package targets. Start with the smallest set needed for a working vertical slice and split targets when dependency isolation warrants it.

## Preliminary decisions

- Adopt the direction of MLX Swift behind an adapter: the user accepts some C++ while maximizing Swift. MLX already advertises Safetensors IO, so a second serialization dependency must demonstrate missing capabilities before adoption.
- Begin independent optimization work with bounded continuous/categorical domains and explicit trial state. The reviewed sile/tpe is a scalar density optimizer, not a full Optuna replacement. Integer/log domains, conditional spaces, startup and parallel scheduling need explicit specifications.
- Treat capture sites and tensor axes as model-adapter contracts. Generic automatic hooks and universal architecture support have not been established.
- Distinguish runtime block interventions, residual-branch interventions, and permanent parameter edits. Bias, tied parameters, normalization, and compiled execution can change their relationship.
- Use fixed baseline distributions and separate behavior/preservation measurements. Do not describe a keyword refusal score as semantic correctness or a final-token KL as general capability preservation.
- Make restoration and cancellation correctness a prerequisite for repeated candidate evaluation. Measure one-base-model runtime interventions before considering duplicate-model trial evaluation.
- Defer advanced arbitrary-rank algorithms until independent mathematical requirements and tests exist. No Heretic compatibility is claimed.

## Suggested build order

1. Independent scalar numerical oracles and typed experiment records.
2. Standalone optimizer with deterministic journal replay and explicit unsuccessful trial states.
3. One MLX model adapter, named activation sites, bounded streaming statistics and intervention restoration.
4. Paired evaluation with immutable baseline, content-disjoint extraction/validation/final-test sets, and a trial budget.
5. Validated export/reopen, provenance manifest and actual dependency notices.
6. Additional architectures, richer search and advanced analysis after measured correctness and memory results.

No engineering-savings percentages or competitive performance claims are established by the repository review.

## Research conflicts to resolve explicitly

The small TPE reference uses half-open continuous domains, an externally supplied random source, and no built-in uniform startup budget. Optuna exposes a broader domain and trial contract. Koda must choose its own versioned behavior rather than silently blend those contracts and call it parity. The initial recommendation is a compact independent scalar engine plus Koda-owned orchestration; exact Optuna parity is a separate potential project.

The current TransformerLens report describes a v4 interface and distinguishes raw-weight and transformed compatibility coordinates. Koda should preserve raw-weight execution first and define its own semantic activation identities. Copying familiar names does not establish equal observation sites or numerical coordinates.

The Safetensors candidate review does not establish strict validation, BF16, conventional index discovery, or bounded-memory export. MLX serialization capabilities also require independent interoperability tests; the existence of an IO API is insufficient to select an exporter.

## Apple Evaluations boundary

Use [Apple Evaluations](AppleEvaluations.md) as the evaluation feature comparison. Keep Koda-owned implementation in Swift where practical, with native backend dependencies permitted. A future KodaAppleEvaluations adapter should be separate from the independent evaluation engine, model editing and optimizer. Typed metrics, dataset streaming, per-sample results, Swift Testing integration and paired comparisons precede advanced judges and tool trajectories. SDK access and API mappings remain unverified.

## Optional Kapitsa provider

The isolated [Kapitsa report](Specs/kapitsa.md) supports evaluating it as an optional native inference provider, initially over HTTP in a separate worker process. This does not replace the MLX editing/instrumentation direction. Its C ABI may support later Swift interop, but engine lifetime, cooperative cancellation, GPU lock and host-terminating errors need integration tests first. Some optional Neural Engine functionality uses private interfaces; choose the backend path explicitly before adoption.

Adopt the independent requirement to compare backend numerical drift on identical teacher-forced prefixes, with stable softmax, explicit forward KL and top-1/margin diagnostics. Full-vocabulary logit dumps may be useful as an offline comparison artifact, but logit access is not exposed by the reviewed SDK streaming API. Validate any dump adapter separately.

Candidate identity must invalidate incompatible prefix, KV and speculative state. Measure a backend-specific baseline noise floor before attributing numerical change to a weight edit. Arbitrary edited-checkpoint support and activation hooks remain unverified in Kapitsa, so editing and capture cannot be assumed to work through its public inference interfaces.

## Execution provenance research extension — 2026-11-09

The isolated [TorchLens specification](Specs/torchlens.md) and [Koda assessment](TorchLensAssessment.md) add proposed requirements for per-execution operation/module/invocation identities, stable snapshot/value versions, explicit lazy completion, bounded retention and separately reported validation evidence. Keep current selected Linear-output snapshots distinct from a future operation graph. Preserve their single-invocation guard until explicit call selection has independent tests. The reviewed Python MLX preview is not Swift integration evidence; native interception, graph reuse, alias-aware mutation, gradients and visualization remain capability-gated future work. This extension adds research requirements and no runtime dependency or source adaptation.
