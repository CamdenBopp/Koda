# Koda initial platform audit — 2026-11-08

The [initial functional slice](../Research/Requirements.md) and the five hardening milestones in GoalStatus are implemented and exercised on the pinned SmolLM2 checkpoint. Koda is ready for local Swift model-editing/analysis work within this scope. This audit evaluates actual behavior and contracts; it does not establish broad benchmark quality or competitiveness with another framework.

## User direction

| Requirement | Result and evidence |
| --- | --- |
| New project at `~/Koda` | Swift package, optional native package, CLI tools, examples, tests, documentation and provenance records in `/Users/camden/Koda`. Models/runs/builds are ignored local artifacts. |
| Maximize Swift; C++ acceptable | All Koda-owned runtime implementation is Swift. MLX supplies C++/Metal. Setup/download helpers are shell; Python is not a required runtime. |
| One-repository analyst isolation | Upstream review passed through separate pinned analyst specifications. Implementer/coordinator used those specifications and public integration declarations, not upstream implementation. Dependency source storage is outside the project; Heretic source was excluded. See AGENTS and Research/Assessment. This is information separation, not a legal certification. |
| Mine permissive components carefully | Reviewed dependencies/notices are pinned; mathematical/behavioral requirements were implemented independently. The native package adopts MLX, mlx-swift-lm and Swift Transformers; serialization and TPE are Koda-owned Swift. Distribution and model licenses have separate inventories. |
| Apple Evaluations and Kapitsa considered | Isolated/public-API assessments exist. The evaluation library is independent and optional backends stay separate. As of 2026-11-09, an optional Apple package runs matched metric comparisons; independent Apple inference and a Kapitsa adapter remain outside scope. See PlatformExpansion-2026-11-09.md. |

## Initial functional slice

| Requirement | Implemented behavior | Evidence |
| --- | --- | --- |
| Load a supported transformer and reproducible data | Local pinned BF16 SmolLM2-135M-Instruct; exact file hashes, tokenizer identity, raw-text policy, bounds and no inference download | Validation.md, Validation-Continuation.md, Validation-Lifecycle.md |
| Observe intermediate activations with explicit axes/tokens | Bounded named Linear snapshots; `[batch,position,feature]`, dtype/width, token positions and source/model identity; explicitly aligned patching | Activations.md, Validation-Activations.md |
| Extract a normalized contrast direction | Independent mean contrasts, finite/degenerate rejection, stable normalization and numerical fixtures | Core numerical tests; Prototype.md |
| Reversible runtime and parameter edits | Scoped dense/quantized module wrappers, restoration on success/throw/cancellation; dense baked candidates; runtime/cast-weight differences recorded | Native interposition tests; Validation-BakedSearch.md |
| Behavior and preservation against immutable baseline | Complete teacher-forced continuation NLL/KL, all-target/token accuracy, token-weighted perplexity; validation/audit separated from extraction | Validation-Continuation.md; independent evaluation fixtures |
| Bounded parameter search | Seeded continuous/categorical TPE, explicit trial states, deterministic journal replay, native trial/cache guards, validation feasibility and post-selection audit | Optimizer tests; Validation-BakedSearch.md; Validation-2026-11-08.md |
| Export reproducibly | Reopened parameter patches; accepted/replay-matching full checkpoint materialization; exact untouched tensors/shards, provenance/license retention, fresh full-model reload | Validation-Materialization.md; final 272-tensor reload in Validation-Lifecycle.md |

## Hardening milestones

1. **Complete checkpoint export:** accepted nonzero edit, sharded control, lineage/license preservation and exact reopen. Final lifecycle regression reloaded 272 tensors with zero candidate NLL error.
2. **Full continuation scoring:** all targets included once, no silent truncation, explicit case/token weighting, per-token replay and historical first-token compatibility.
3. **Reusable activations:** typed/bounded snapshots, source recapture, explicit alignment, exact no-op self-patch and reproducible cross-prompt effect; dense/quantized fixtures and failure restoration.
4. **Independent evaluation:** a standalone product without optimizer/backend dependencies; generic subjects and async scorers, explicit outcomes, composition, versioned definitions, weighted aggregates, validated artifacts and native suites without search policy fields. Exact 46-token parity and fresh-process replay.
5. **Lifecycle/setup:** cooperative SIGINT/SIGTERM, real interrupted runs, synced trial diagnostics, kernel-locked ownership, live-owner refusal and preserved abandoned work. Fresh-directory builds/test execution and actual inference through a model-directory alias. Safe/idempotent external-source bootstrap and explicit failure diagnostics.

Final automated coverage: **68 passing tests** (40 core, seven independent evaluation, 21 native). The final corrected source was exercised in the fresh directory. The source-cache/model-cache roles are explicit; cached model checksums passed, and the fresh build produced identical per-token outputs, metric records and specification identity. See [lifecycle validation](Validation-Lifecycle.md).

## Boundaries for subsequent work

Current observation sites are named ordinary/quantized Linear outputs, with one unpadded batch and one site invocation per forward. Real-model coverage is the Llama-based SmolLM2 checkpoint. Qwen2/Qwen3 public vocabulary contracts are recognized, with no end-to-end architecture claim. Packed quantized weight export, complete residual/attention hooks, MoE/hybrid coverage and arbitrary-rank editing are future work.

Scalar TPE is an independent versioned optimizer, not Optuna sequence parity. Native search has synced diagnostic journals and recovery for inspection, with automatic resume still pending. Power-loss durability, generic streaming datasets, generation/judge/tool-call metrics, UI, Apple Evaluations/Kapitsa adapters and direct cross-framework comparisons are future work. Memory/timing observations apply to tested fixtures; larger model/throughput guarantees require measurements. Model-quality improvement is not inferred from a fixture or a lower validation objective.

Source/package/model notice inventories are retained for review before distribution; this work publishes no external repository, binary or weights. These future extensions do not change the verified initial local-platform behavior above.

## Expansion follow-up — 2026-11-09

All five subsequently approved priorities now have implementation and local evidence: all-position trace parity/durable failure provenance, selected-invocation values/patching, dense and complete 4-bit Qwen validation, actual residual/attention observation, and repeated benchmarks/CI with live Apple metric comparisons. See [current results and limits](PlatformExpansion-2026-11-09.md). Semantic captures remain observation-only, and Apple comparison uses identical frozen Koda inference outputs.
