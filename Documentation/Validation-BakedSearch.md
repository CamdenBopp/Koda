# Baked-weight search validation — 2026-11-08

Current tests: **16 core + 9 native = 25 passing tests**. Added coverage includes cached categorical KL, legacy execution/fingerprint compatibility, validation-only feasibility gates, ordinary/specialized projection discrimination, floating dtype/overflow handling, exact zero-strength identity, bias edits, candidate independence, baseline cache admission and search journal replay/tampering.

The expanded geography/arithmetic fixture used the same base model, projection, seed and acceptance thresholds as before, with 32 trials. New search mode: **bakedWeights**. Eight extraction prompts per population; twelve validation and twelve audit cases. Audit cases were scored only after selection.

| Measurement | Observed |
| --- | ---: |
| Eligible candidates | 6 / 32 |
| Selected nonzero strength | 0.013728050407719423 |
| Baseline validation objective | 2.3237529524783125 |
| Selected baked validation objective | 2.3107310558037173 |
| Saved validation NLL change | −0.014661392510576817 |
| Saved audit NLL change | −0.023678053138280346 |
| Validation / audit mean KL | 0.003278991671962576 / 0.0018100365239377958 |
| Validation / audit accuracy drop | 0 / 0 |
| Selected-to-reopened-export metric error | 0 |
| Fresh verification metric error | 0 |
| Original-model restoration logit error | 0 |
| Policy decision | accepted |

Local artifacts: [report](../Runs/baked-expanded-001/report.json), [independent verification](../Runs/baked-expanded-001-verification.json), and [parameter patch](../Runs/baked-expanded-001/parameter-edits.safetensors).

This demonstrates a nonzero edit selected and exported under the same numerical execution path, not a general language-quality improvement. Results remain limited to this small first-token fixture. The 101.7-second debug search preceded scoring-cache optimization; do not use it as a speed comparison. The independently reloaded verifier uses the newer cache path and reproduced the scores exactly.

Historical schema 2 reports retain their original configuration fingerprints and runtime semantics. A fresh schema 2 replay was also run against the updated implementation; see [legacy replay](../Runs/policy-expanded-v3-replay.json). The current verifier checks sampler RNG state, suggestions, objective records, validation eligibility and selected strength for schema 3 before model evaluation.
