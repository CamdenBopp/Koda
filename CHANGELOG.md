# Changelog

## 0.1.0-alpha — 2026-12-03

Initial public research-alpha source release. APIs, artifact formats and supported model adapters are experimental; consult each component's versioned contracts before relying on compatibility.

- Independent Swift libraries for evaluation, scalar TPE optimization, tensor serialization, activation/tracing artifacts, causal analysis, feature catalogs, Jacobian lenses and expert pruning/healing.
- Optional pinned MLX/C++/Metal integration for local Llama/Qwen2 model experiments, likelihood evaluation, reversible interventions, verified weight patches and accepted-checkpoint materialization.
- Native SwiftUI feature/J-space explorer, using local validated artifacts.
- Exact Float32 Jacobian fitting with ordinary-lens and actual-output controls, plus frozen held-out agreement benchmarks. Current tiny fits have mixed results; the ordinary control leads on hit@10.
- Shears-inspired expert importance, explicit-axis byte-preserving pruning and teacher-guided low-rank fitting, credited to Everett Wilber (a1cd), with exact MIT license and notices retained. The untrained fixture's training loss decreases while held-out error increases.
- Optional Apple Evaluations comparison of metric engines on matched outputs; it is not separate Apple model inference or an overall platform comparison.
- Locked staging, cooperative cancellation, no-overwrite publication, exact source identities, replay and attribution records.

This release distributes source, not model weights, local runs, a notarized application or a validated production editor. Production MoE architecture adapters, QAT/GGUF, live feature/J-space steering, automatic model-quality improvement and broad model compatibility are not claimed. See [release notes](Documentation/Release-0.1.0-alpha.md), [feature status](Documentation/FeatureStatus.md) and [notices](ThirdPartyNotices/README.md).
