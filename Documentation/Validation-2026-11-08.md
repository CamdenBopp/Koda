# Configuration, policy and replay validation — 2026-11-08

The core suite passed **14 tests**; the native suite passed **3 tests**. New coverage includes strict configuration decoding, split leakage, invalid thresholds, sample requirements, audit regression, optional runtime equivalence, wrong-base/patch/configuration identity, path traversal, legacy schemas and saved metric identity. Existing dense/quantized interposition and cancellation-restoration checks still pass.

Real-model observations use the same pinned SmolLM2-135M checkpoint, projection, dependencies and seed as the original prototype. Each search used 12 trials except the explicitly unchanged control, which used two trials with a near-zero strength bound. No thresholds were relaxed after observing audit results.

| Run | Cases per evaluation split | Baseline/runtime validation objective | Saved-patch decision |
| --- | ---: | --- | --- |
| Original smoke | 2 | 2.181750 → 2.154525 | Rejected: audit mean NLL regression 0.073207 |
| Expanded geography/arithmetic | 12 | 2.323753 → 2.295262 | Rejected: validation NLL regression 0.038283 and audit regression 0.031247 |
| Unchanged control | 2 | 2.181750 → 2.181750 | Accepted; strength zero |

The standalone verifier reproduced the baked scores and acceptance decisions for all three runs with **zero measured metric difference** and **zero restored logit difference**. Rejected cases returned exit 2, the accepted control returned 0. The control proves the accepted execution path, not a beneficial model edit.

A deliberately corrupted copy of a patch was rejected by SHA-256 before tensor loading (exit 1), without creating a verification output. An irrelevant CLI option was also rejected before model loading. Shell syntax checks passed.

Local diagnostic artifacts:

- [Expanded report](../Runs/policy-expanded-001/report.json), [independent replay](../Runs/policy-expanded-001-verification.json).
- [Smoke report](../Runs/policy-smoke-001/report.json), [independent replay](../Runs/policy-smoke-001-verification.json).
- [Unchanged control](../Runs/policy-noop-001/report.json), [independent replay](../Runs/policy-noop-001-verification.json).

These are small plumbing fixtures and ignored local artifacts, not general benchmark results. Search still optimizes runtime projection, so saved-patch policy rejection is a useful outcome. Scoring baked candidates during search is the next numerical improvement. See [configuration and verification](ExperimentConfiguration.md) for the API/CLI contract and limitations.
