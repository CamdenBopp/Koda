# Local validation — 2026-11-07

Environment: Apple silicon Mac, 16 GB memory, Swift 6.4, Xcode 27.1, macOS 27.2. These are prototype observations, not comparative benchmarks.

- Core: `swift test` passed all 9 Swift Testing tests.
- Native: `swift test --package-path Integrations/MLX` passed the dense/quantized interposition test (both paths exercised), including cancellation restoration. Rerun after final native code changes passed.
- Model: download-script checksum verification passed for all 7 pinned artifacts. No model code was downloaded or executed.
- Shell scripts: Bash syntax checks passed.
- Models, run artifacts and build directories are ignored by Git. Dependency implementation checkouts are physically outside Koda; only notices were mechanically captured from them.

The final native experiment used HuggingFaceTB/SmolLM2-135M-Instruct revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`, `model.layers.0.mlp.down_proj`, seed 42 and 12 trials. Results are retained locally at [report.json](../Runs/smollm2-final-001/report.json) and [parameter-edits.safetensors](../Runs/smollm2-final-001/parameter-edits.safetensors).

| Measurement | Observed |
| --- | ---: |
| Baseline validation objective | 2.181749925750636 |
| Selected runtime validation objective | 2.1545245641215436 |
| Selected strength | 0.018599711113883453 |
| Disabled wrapper maximum logit difference | 0 |
| Restored original maximum logit difference | 0 |
| MLX peak allocated bytes | 277,093,256 |
| Peak process resident bytes | 399,360,000 |
| Experiment seconds, excluding compilation | 7.05 |
| Saved patch versus runtime maximum logit difference | 0.625 |
| Runtime equivalence at absolute tolerance 0.0001 | false |

The exported dense patch reopened with identical names, shapes, dtypes and values. Its separately evaluated per-sample validation and audit results appear under `patch` in the report. BF16 weight casting changes its behavior relative to runtime projection; do not use the runtime score as the saved patch's score. The tiny fixture does not establish general task improvement, capability preservation or superiority over Apple Evaluations.

The synthetic reference run also completed, preserving baseline identity and reopening its edited JSON checkpoint with zero measured runtime/export difference. Its search retained strength zero, illustrating that retaining the untreated baseline is a valid outcome.
