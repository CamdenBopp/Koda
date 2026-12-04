# Koda repository assessment

Initial research: 2026-11-07; TorchLens extension: 2026-11-09. The coordinator reviewed only analyst specifications, not upstream source. Each repository was assigned to a separate fresh analyst. Checkouts are outside Koda, under `/tmp/koda-research`. No upstream implementation was copied into Koda-owned source during research. The subsequent prototype adopts pinned dependencies; see [implementation status](../Documentation/Prototype.md).

## Candidate decisions

| Candidate | Initial disposition | Reason / condition | Isolated specification |
| --- | --- | --- | --- |
| MLX Swift | Prefer adoption behind adapter | Strong numerical foundation; Swift API uses native C++/Metal. Already includes Safetensors IO. Build and backend validation remain necessary. | [Spec](Specs/mlx-swift.md) |
| Lethe | Use independent behavioral requirements | Useful direction/intervention/optimization coverage. Correct bias/runtime differences, scoring ambiguity, precision and holdout handling explicitly. | [Spec](Specs/lethe.md) |
| sile/tpe | Prefer compact independent Swift engine | Small scalar TPE scope; startup, integer domains, conditional coordination and journals need Koda contracts. | [Spec](Specs/tpe.md) |
| Optuna | Reference for orchestration and later features | Trial states, conditional domains, pruning and replay; avoid promising exact sampler parity. | [Spec](Specs/optuna.md) |
| swift-safetensors | Defer as default serializer | Reviewed Core ML library lacks BF16 and bounded-memory shard writing; bridge and interoperability need validation. | [Spec](Specs/swift-safetensors.md) |
| TransformerLens | Use instrumentation semantics | Typed sites, selective captures and patching; raw/processed coordinates and architecture capabilities must be explicit. | [Spec](Specs/transformerlens.md) |
| TorchLens | Use execution-provenance and validation requirements | Separate operation occurrences, module instances and invocations; preserve value/version semantics and report capture coverage. Apache-2.0 root license with additional notice/asset caveats. Its Python MLX preview establishes no Swift interception support. | [Spec](Specs/torchlens.md), [Koda recommendation](TorchLensAssessment.md) |
| refusal-direction-abliteration | Supplement mathematical/test requirements | Narrow runtime-intervention project; inconsistent metric labels and no demonstrated capability preservation. | [Spec](Specs/refusal-direction-abliteration.md) |
| abliteration-toolkit | Supplement mathematical/test requirements | Small projection reference with limited history and architecture/padding assumptions. | [Spec](Specs/abliteration-toolkit.md) |
| LM Evaluation Harness | Specify request/scoring interoperability | Likelihood, rolling likelihood and generation contracts; task/data permissions and executable Python conventions require separate treatment. | [Spec](Specs/lm-evaluation-harness.md) |
| Hugging Face Evaluate | Prefer native metric contracts | Review metric composition and sufficient statistics; arbitrary Python modules are outside native Swift scope. | [Spec](Specs/hugging-face-evaluate.md) |
| Swift Transformers | Candidate tokenizer/Hub dependency | Prefer pinned Tokenizers/Hub adapters; enforce commit-specific caches and exact tokenizer/template fixtures. Includes native C dependencies. | [Spec](Specs/swift-transformers.md) |
| Kapitsa | Optional isolated inference/evaluation provider | Native C++20 engine with HTTP/C ABI, logit-dump workflows and cache/speculation concerns. No supported editing or activation-hook API established; worker isolation preferred. | [Spec](Specs/kapitsa.md) |

Each specification contains the canonical repository, exact reviewed revision, license evidence, uncertainties and independent validation proposals. Top-level licenses are not complete dependency, model or dataset license inventories. Research attribution is not a substitute for distribution notices.

## What changes from the initial proposal

Use Koda naming and Swift ownership boundaries rather than reproduce an existing project's module layout. Keep optimization, numerical correctness and scoring testable without loading an LLM. Use one architecture adapter first; universal hooks, MoE/hybrid support and advanced arbitrary-rank methods remain separate projects.

Favor one numerical runtime and avoid overlapping serialization dependencies without a demonstrated requirement. Support reversible runtime experiments before persistent export. Preserve a baseline independently of candidate state, and audit restoration on cancellation and failure.

A contrast direction is not a semantic certificate. Behavioral scores, task performance, divergence and degeneration are separate measurements. Keep extraction, search validation and final evaluation content-disjoint. Record templates, tokenization, numerical precision and intervention coordinates as experimental inputs.

## Scope and validation limits

The reports are static analyses. They do not establish successful builds, cross-library numerical parity, benchmark quality, supported model sizes, memory peaks, throughput, or a competitive comparison with Apple's framework. The research itself ran no implementation tests; subsequent tests and real-model observations are recorded in [Prototype.md](../Documentation/Prototype.md). The available local toolchain reports Swift 6.4, arm64 macOS, with Xcode selected.

The next implementation slice is described in [Architecture.md](Architecture.md); product contracts are in [Requirements.md](Requirements.md). The user confirmed Apple Evaluations as the comparison framework and accepts some C++ while maximizing Swift. See [AppleEvaluations.md](AppleEvaluations.md) for documented capabilities, proposed integration and the limited SDK probe.

This is an information-separation workflow, not a legal certification. Heretic source was excluded. No claim about advanced Heretic compatibility or percentage engineering savings is made.

## Weight-space programming follow-up — 2026-11-09

The supplied Concept Country working paper suggests adding calibrated additive rank-one edits, multiple norm-matched orthogonal controls and immutable paired generation ledgers. This is distinct from the existing projection edits. See [paper/Koda assessment](WeightSpaceProgrammingAssessment.md), [isolated repository review](Specs/weight-space-programming.md) and exact source metadata under Research/Artifacts. Reported 27B results are not reproduced by Koda; missing raw artifacts in the reviewed repository limit independent verification. No runtime code was changed by the review.
