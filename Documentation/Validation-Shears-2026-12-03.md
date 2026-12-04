# Shears-inspired pruning validation — 2026-12-03

The independent Swift pruning/healing foundation is implemented with credit to **Everett Wilber (a1cd)**, author of [Shears](https://github.com/a1cd/Shears), reviewed at `2938a6903df24ed6f9550df221192408d659d03d`. A fresh isolated analyst inspected the upstream repository; implementation used the behavioral report. Exact MIT license and third-party notices are retained. No upstream implementation, tests, data, weights, templates, quantizers or new dependency was adopted.

## Executed fixture

The frozen untrained vector MoE has two residual blocks with four gated SiLU experts each. It uses seed 614, 32 teacher-clean calibration/training inputs, 16 separate held-out inputs, two kept experts per block, rank-two residual adapters, direct scale2, learning rate.001, weight decay0, and 80 fixed updates per block. Selected original IDs were **[1,2]** and **[2,3]**. Expert count fell from eight to four. The numerical recipe was not changed after observing held-out results.

| Training pin | Before healing | After healing |
|---|---:|---:|
| Block 0 | 0.00942850 | 0.00659436 |
| Block 1 | 0.00967924 | 0.00619526 |

Final stacked-state held-out pin **worsened** from **0.02054995** to **0.03002352**. This fixture shows that training loss reduction does not establish generalization. No expert set, step count or checkpoint was chosen using held-out rows, and no model-quality improvement is claimed or accepted. This is not a language model or a production Gemma/Qwen reproduction.

All saved teacher, pruned and healed models reopened successfully. Expert observations/selection, seeded initialization, all optimizer updates, full loss histories, trained factors and held-out forwards replayed exactly. The initial five-file development fixture also remains readable; the final fixture's ten files include first-bank Safetensors, configurations and numeric evidence for the standalone commands.

## Tensor and adapter commands

The real `prune-experts` CLI ran on the first fixture bank, including router, gate/up/down projections and per-expert scales. It kept IDs **[1,2]**, reduced the weight payload from **1,568 to 784 bytes**, and replayed every retained byte against the exact source without dtype conversion. Tests independently cover non-leading expert axes, opaque BF16 storage and untouched tensors. The output is a credited experimental weights-only bundle; model configuration, architecture coverage and quality acceptance are separate.

The `heal-adapter` CLI trained from exported first-block samples and configuration. Its initialization, factors and 81-value loss history matched the corresponding fixture block exactly. This validates a fixed numeric teacher-state fitting path, not model recapture or production adapter installation. Its declared teacher SHA-256 equals the actual saved teacher JSON file hash.

## Checks

**96 core tests and 50 MLX integration tests passed**, including ten new pruning tests. They cover routing/normalization/scales/ties, REAP's per-pick denominator, pin and KL normalization, low-rank orientation/direct scale, central-difference A/B and pin gradients, uncorrected AdamW, transactional nonfinite rejection, a known linear teacher fit, keep-all/zero-adapter parity, top-k clamping, teacher preservation, fixed-step replay, explicit tensor axes and malformed configuration. Apple Evaluations code was unchanged and was not rerun.

Seven additional executable checks passed on disposable copies:

- Retained tensor bytes changed and enclosing hash updated: exact source-byte replay rejected them.
- Kept IDs changed and selection-file hash updated: statistic/selection replay rejected them.
- Empty keep set: configuration rejected before publication.
- Wrong source with matching descriptors: source fingerprint rejected.
- Adapter factors changed and enclosing hash updated: fixed-step training replay rejected them.
- Existing output: publication refused without overwriting.
- SIGINT during a 2,048-step healing attempt: exit **130**, no final directory and no remaining stage lease.

No production-language-model inference, performance benchmark, QAT/GGUF conversion or accepted checkpoint publication was performed. Float64 reductions, fixed learning rate, shared residual-adapter sites and separate block optimizers are explicit Koda contracts. They do not establish upstream Float32 parity, complete adapter coverage or cross-block/global-gradient equivalence. Replay proves consistency with supplied data; it cannot authenticate a self-consistent forged capture.

[Usage and scope](ExpertPruning.md) · [Machine-readable provenance/results](Validation-Shears-2026-12-03.json) · [Isolated specification](../Research/Specs/shears.md)
