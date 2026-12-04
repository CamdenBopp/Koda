# Full-continuation validation — 2026-11-08

**47 tests pass: 32 core + 15 native.** New tests cover gold target alignment, final-target exclusion, boundary/length failures, a two-token analytic probability product of 0.1, token-weighted versus case-weighted aggregation, sequence versus token accuracy, overflow, false summaries, legacy fingerprints and atomic result publication. Native synthetic logit tensors prove row selection excludes prefix loss. Token replay tests detect differing individual scores even when case averages and first-token predictions are identical.

## Real-model evidence

The independently written phrase fixture contains six validation and six audit cases, with 2–6 target tokens per case: **18 validation + 28 audit = 46 target positions**.

| Baseline statistic | Validation | Audit |
| --- | ---: | ---: |
| Token-weighted mean NLL | 1.606927783914229 | 1.518514210168225 |
| Token-weighted perplexity | 4.9874650960921425 | 4.565436873696929 |
| Whole-sequence greedy accuracy | 1/3 | 1/3 |
| Token accuracy | 11/18 | 19/28 |

A separate standard-library aggregation oracle recomputed token counts, total NLL, perplexity and sequence accuracy from the recorded per-token values. It matched within 1e-12. This checks aggregation; the independent analytic/synthetic tests check the scoring equations and row alignment. It is not a second pretrained-model implementation.

A predeclared 16-trial baked search selected strength 0.04655611110496211. Validation objective improved from 1.5243230630581899 to 1.5125198800954662, but audit case-mean NLL regressed by 0.010119771250714171. The saved patch was therefore **rejected**, with no threshold relaxation. Fresh replay reproduced all token-level metrics exactly and retained rejection (exit 2).

A separate unchanged-baseline control tested the accepted path. Its full-continuation patch materialized into a complete 272-tensor model directory and reloaded with **zero per-token NLL difference and matching predictions**. It is an integration control, not evidence of a beneficial edit.

Existing schema 2 (rejected) and schema 3 (accepted) reports were replayed through the new implementation with zero metric difference and their original policy outcomes. A too-short continuation bound produced a case-specific error, exit 1 and no output; no target was silently truncated.

Local evidence:

- [Read-only baseline evaluation](../Runs/continuation-baseline-001.json).
- [Search report](../Runs/continuation-search-001/report.json) and [fresh replay](../Runs/continuation-search-001-verification.json).
- [Full-continuation complete-checkpoint control](../Models/smollm2-full-continuation-control-001/koda-manifest.json).
- [Aggregation oracle](../Runs/continuation-aggregation-oracle.json).
- [Schema 2 replay](../Runs/policy-expanded-001-continuation-compat.json) and [schema 3 replay](../Runs/baked-expanded-001-continuation-compat.json).

The read-only baseline measured 417,529,856 bytes peak process RSS. The 16-trial search took 39.14 seconds excluding compilation and measured 557,580,288 bytes. Full-control materialization measured 547,782,656 bytes and exact reload agreement. These are local observations on the pinned 135M model, not general benchmarks. The small fixture does not establish general quality improvement or Apple Evaluations parity.
