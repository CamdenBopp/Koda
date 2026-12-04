# Research-alpha feature status

All components belong to an experimental source release. “Validated” below describes the recorded checks, not production suitability, broad model compatibility or language-quality gains.

| Component | Available in this alpha | Validation and limits |
|---|---|---|
| Core math, scalar TPE and artifacts | Independent Swift libraries and synthetic reference | Analytic math, seeded replay, bounds and lifecycle tests; no Optuna sequence-parity claim |
| Safetensors | Inspection, hashing, exact-byte overlays and explicit-axis pruning | Payload/descriptor replay; supported byte-aligned dtypes only; model licenses remain separate |
| Evaluation | Generic subjects/scorers and optional native continuation scoring | Token/case metrics, frozen suites and oracle checks; local fixtures are not broad capability benchmarks |
| Weight editing | Dense Linear edits, bounded search, accepted patch materialization | Source binding, restoration and reopened weights checked; experimental candidates can be rejected |
| Activations and tracing | Selected Linear calls and pinned Llama/Qwen2 semantic observations/interventions | Scoped adapter coverage; neither a universal graph tracer nor a universal residual hook |
| Feature explorer | Local catalogs, signed heatmaps, collections and provenance | Synthetic and captured evidence remain distinct; no learned-concept or live steering claim |
| J-space | Actual corpus-averaged Jacobian fitting, readouts and held-out agreement benchmark | Read-only; tiny SmolLM2 fits are mixed; ordinary lens leads on hit@10; no cognitive interpretation claim |
| Expert pruning/healing | Routing statistics, keep sets, tensor surgery and low-rank teacher-state fitting | Untrained vector-MoE fixture only; held-out error worsens; no production Gemma/Qwen adapter or accepted pruning checkpoint |
| Apple Evaluations | Optional SDK metric comparison | Identical frozen outputs, not separate inference, model speed or a general platform competition |

Production MoE loaders, QAT/GGUF, an inference server, live feature/J-space steering, universal architecture instrumentation and native resume are outside this release. The generic Swift APIs do not imply that these integrations exist.

Models and local `Runs/` artifacts are excluded. Source-code licenses, compiled dependency notices and model/data rights are separate; retain the [notice inventory](../ThirdPartyNotices/README.md) and the adjacent ARC subset notice when distributing those files. The release is a source archive/tag; locally built `.app` bundles use ad hoc signing and are not a notarized application release.

See [setup](Setup.md), [expert pruning](ExpertPruning.md), [J-space](JSpace.md), [tracing](MetadataTracing.md), and [release notes](Release-0.1.0-alpha.md).
