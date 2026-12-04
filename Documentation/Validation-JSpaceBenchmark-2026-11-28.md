# J-space agreement validation — 2026-11-28

The frozen layer-14 comparison completed on cached SmolLM2-135M: 24 new first-party narrative prompts, eight positions each, two fixed fitted sources and three repetitions. All **144 captures** matched exactly across repetitions, and **48 source/prompt readouts reproduced exactly after a fresh model load**. Final structural checks recomputed metrics from the saved readouts. An independent scalar reduction of all saved rank evidence agreed with Swift aggregates.

| Readout | Top-1 agreement | Hit@10 | Mean rank ↓ | MRR ↑ |
|---|---:|---:|---:|---:|
| Ordinary logit lens | 14.06% | 47.40% | 2077.98 | 0.2294 |
| Jacobian, 2 calibration prompts | 4.17% | 12.50% | 1949.27 | 0.0729 |
| Jacobian, 6 calibration prompts | 15.10% | 28.12% | 1219.59 | 0.2058 |

The target is the final model's greedy next-token prediction at the same context position, not the next token in the corpus. Each fit has 192 paired positions, not 576 independent observations. Primary equal-prompt and separate token-weighted aggregates coincide conceptually here because each prompt has eight positions. The ordinary control is identical across both fits. Per-position evidence, scores, residuals and ranks remain in `Runs/jspace-benchmark-2026-11-28-002`.

The six-prompt fit has higher hit@10 than the two-prompt fit, but both trail the ordinary control on that metric. The six-prompt fit has better mean rank and slightly higher top-1 agreement than the ordinary control, while its MRR is lower. These mixed results do not establish overall superiority. Calibration composition changes along with count; no causal corpus-size claim or fit selection follows. This is a bounded descriptive fixture, not confirmation of useful concepts or reasoning. Future tuning must treat these prompts as development data and reserve fresh cases for audit.

## Resources

Debug executable on Mac14,10 with 16 GiB physical memory, macOS 27.2 and Swift 6.4. Median summed complete-readout time per 24-prompt repetition was **114.850 seconds** for the two-prompt fit and **116.271 seconds** for the six-prompt fit. These include parity/restoration forwards, decoder work, host transfers, ranking and labels, and exclude model loading, parameter promotion and file writes. They are not generation throughput, bare lens cost or incremental tracing overhead. Individual repetition totals varied from about 90 to 119 seconds; the small median difference between fits is not evidence of a speed advantage.

Model container load: 0.241 seconds. Recorded total elapsed time before final report write/revalidation: 666.351 seconds. Process-lifetime watermarks: 808,073,096 MLX bytes (770.6 MiB), and 853,753,856 resident bytes (814.2 MiB). Neither watermark isolates one lens or bounds total system memory.

## Verification and limits

- **86 core tests and 50 MLX integration tests passed**. New tests cover position/exclusion contracts, target alignment, full-vocabulary ties, equal-prompt weighting, layer selection, even-count median, repeated-evidence tampering and aggregate validation. Apple integration was unchanged and was not rerun.
- SIGINT after one capture exited **130**, published no destination and removed its unfinished benchmark stage/lease.
- Changed aggregates, changed rank evidence, missing captures, unknown schema, wrong source model, existing output and calibration overlap were rejected in disposable copies.
- Changing the same saved residual in all repetitions and updating enclosing hashes passed structural validation, as expected. Fresh inference rejected it. Structural consistency is not authentication.
- Fresh replay checks numerical readouts, not wall-clock timing, memory, a refit or every original derivative entry.
- The fixture covers short narrative prose with eight near-end positions. It is not a broad-domain, code, dialogue, long-context or generation benchmark. No confidence interval assumes independent tokens or repeated captures.
- Capture and final-checker binary hashes are recorded separately: final hardening added validation/caching and an even-count median correction after capture began. Numerical fitting/readout code did not change; the final source passed tests and reproduced all saved observations.
- No Metalscope implementation repository was inspected, and no source, assets or dependencies were incorporated. Only the public article informed this independently authored feature.

Configuration file SHA-256, recorded before inference and unchanged afterward: `a451bfa783dedbb07ade9c771bcc1595186c6beea79c3c5cdb2ff1a5b2f4cd45`. Complete source, binary, artifact provenance and adversarial results are in [the machine-readable record](Validation-JSpaceBenchmark-2026-11-28.json). See [commands and contracts](JSpaceBenchmark.md).
