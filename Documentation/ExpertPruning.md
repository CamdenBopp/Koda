# Expert pruning and teacher-guided healing

Koda's independent Swift `KodaPruning` product adds MoE routing, expert calibration/selection, tensor pruning, teacher-state objectives and low-rank adapter fitting. It depends only on KodaCore, KodaNumerics and KodaSerialization; no MLX, Python, Apple Evaluations or model download is required for the numerical fixture.

The original work is [Shears](https://github.com/a1cd/Shears) by **Everett Wilber (a1cd)**, MIT, reviewed at `2938a6903df24ed6f9550df221192408d659d03d`. A fresh isolated analyst inspected that repository; implementation used its [behavioral specification](../Research/Specs/shears.md). No upstream implementation, tests, datasets, weights, templates, quantizers or dependencies were adopted. Exact upstream [license](../ThirdPartyNotices/Shears/LICENSE) and [notices](../ThirdPartyNotices/Shears/THIRD_PARTY_NOTICES.md) are retained. Credit appears in source, CLI output, reports and pruned-weight metadata. This is information separation, not a legal clean-room guarantee.

## Run all three workflows

```sh
swift run koda pruning-demo --output Runs/my-pruning-demo
swift run koda check-pruning-demo --run Runs/my-pruning-demo

swift run koda prune-experts \
  --weights Runs/my-pruning-demo/teacher-weights.safetensors \
  --config Runs/my-pruning-demo/expert-pruning.json \
  --observations Runs/my-pruning-demo/expert-observations.json \
  --output Runs/my-pruned-weights
swift run koda check-expert-pruning \
  --weights Runs/my-pruning-demo/teacher-weights.safetensors \
  --run Runs/my-pruned-weights

swift run koda heal-adapter \
  --config Runs/my-pruning-demo/healing-configuration.json \
  --samples Runs/my-pruning-demo/healing-samples.json \
  --output Runs/my-adapter
swift run koda check-adapter-healing --run Runs/my-adapter
```

Use fresh outputs. The fixture freezes an **untrained vector MoE**, two blocks with four experts each, 32 training rows, 16 separate evaluation rows, two kept experts per block, rank-two residual adapters and 80 updates per block. It has no tokenizer or language task. Its JSON contains both blocks; the Safetensors sidecar contains the first bank. Reopened models, statistics, training, factors, loss histories and held-out forwards replay exactly. New runs contain ten files; the initial five-file development fixture remains readable. [Local validation](Validation-Shears-2026-12-03.md) records results and limits.

## Calibration and routing

`ExpertRouter` exposes full-router softmax with retained selected mass, full-router softmax renormalized among selected experts, and selected-logit softmax. Optional nonnegative scales multiply weights after normalization; default scales are one. Exact ties favor lower IDs; slots return in descending-logit order. This deliberate deterministic contract differs from upstream's backend-dependent partition ties. Model-specific normalized router inputs must be supplied by the model adapter.

`ExpertMoEBlock` evaluates bias-free gate/up `[expert,hidden,input]`, down `[expert,input,hidden]`, the weighted mixture, and an input residual addition. Activations are SiLU or explicitly named tanh-approximate GELU. This is a bounded reference block, not a Gemma transformer loader.

`ExpertObservation` requires unique row IDs, distinct selected IDs, matching nonnegative routing weights and **unweighted expert-output L2 norms**. Missing norms are rejected. `ExpertSelection` accumulates pick count, routing mass and sum of `weight × outputNorm`. REAP divides that last sum by `max(expertPickCount,1)`, not all token rows. Unpicked experts score zero. Count, mass or REAP selects a fixed set; ties favor lower IDs, retained IDs are ascending, the old-to-new map is explicit, and new top-k is `min(oldTopK,keepCount)`. Recalibrate after another structural change. Held-out rows never select experts or training settings in the fixture.

## Physical weights

`ExpertPruningConfiguration` explicitly declares expert count, top-k, keep count, criterion and each affected tensor name/axis. Include all expert-dependent router rows, projections, biases, scales and quantization state. No name-based architecture guessing occurs; the tool cannot prove that an arbitrary caller's declaration covers all model state.

`ExpertTensorPruner` binds the actual source file SHA-256, recomputes selection, slices every declared axis in ascending retained-ID order, and copies unlisted tensor payloads unchanged. Dtypes, retained bits and non-expert dimensions are preserved. Copy/hash buffers are at most 4 MiB; headers follow the existing 16 MiB Safetensors bound. Byte-aligned supported dtypes remain opaque, including BF16/F16; no precision conversion or packed-GGUF/sub-byte support is implied.

The bundle contains `experimental-weights.safetensors`, configuration, observations, selection and a credited report. Replay requires the exact source and independently hashes expected retained byte spans against every output tensor, including unmodified tensors and metadata. Source files are rehashed before publication and after replay.

**This is an experimental weights-only bundle**, requiring compatible architecture/configuration changes and inference/quality validation. The plan records new top-k but the command does not rewrite a model configuration or tokenizer. It does not bypass accepted-model materialization, which remains unchanged and does not accept shape-changing pruning bundles. Original model licensing is separate from Koda/Shears source licensing.

## Teacher-guided adapters

`LowRankAdapter` adds `scale × x A B`, with A `[input,rank]`, B `[rank,output]`; scale is direct, not divided by rank. Seeded A is input-width-normalized; zero B gives exactly zero correction. The base/teacher stay frozen. Double reference merging into `[output,input]` is available; storage-cast/export equivalence requires separate measurements.

`TeacherPin` uses per-dimension teacher RMS, floored at .001, and dimension-mean normalized squared error. It weights rows and divides by `max(sum(weights),1)`. RMS includes all real rows, even zero-weight rows; callers must remove padding explicitly. Koda rejects all-zero weights as empty evidence. An explicit answer-boundary ramp is available. Optional `KL(teacher || student)` instead divides by `sum(weights)` and requires actual complete-vocabulary logits supplied by the caller; raw arrays cannot prove vocabulary completeness. Koda reductions are Float64, not upstream Float32 parity.

`LowRankHealer` fits a single site from fixed input/base-output/teacher-output rows. Analytical A/B and pin gradients are tested by central differences. AdamW has **no bias correction**, beta1 .9, beta2 .999 and epsilon 1e-8. Learning rate, weight decay and step count are explicit and fixed. There is no clipping, skipped update, cosine schedule, early stopping or resume. Nonfinite steps fail transactionally; initial and every post-update loss are retained.

`AdapterHealing` saves the configuration, samples, factors and replayable training report. `sourceModelSHA256` is caller-declared, not authenticated by loading a model. `check-adapter-healing` recomputes initialization and every update exactly; it does not recapture language-model states or establish held-out quality. Model installation, particular adapter sites and accepted merged/cast model export remain separate work.

The reference trains one shared residual adapter per block using teacher-clean inputs, an intentionally smaller site set than upstream's per-expert/router/MLP/attention adapters. Each block owns its optimizer; no gradient crosses blocks and no equivalence with an averaged multi-block/global optimizer is claimed. Evaluation runs the student stack on its own states. Its training losses decrease while held-out error **increases**; no model-quality improvement is claimed or accepted.

## Limits

Calibration admits up to 4,096 experts, 64 slots and 65,536 observations. Reference banks admit 32 experts and 2,097,152 bank coefficients. Healing admits 256 samples, input width 1,024, output width 4,096, rank 128 bounded by both widths, 2,048 updates and at most 250 million factor-coordinate visits. Input/report JSON is bounded. These are component limits, not total memory/time guarantees or production CPU-performance claims.

Publication uses locked staging leases, fresh paths, atomic publication and cancellation-safe cleanup. SIGINT/SIGTERM use Koda's 130/143 conventions. Hashes/replay are consistency checks, not authentication of caller measurements. Frozen artifacts are not resume state.

Production Gemma 4 loading/inference, Qwen MoE adapters, quality-aware swap search, freerun/dirty/end/answer-KL phases, router-specific factors, streamed teacher prepasses, QAT, GGUF and an inference server are **not implemented here**. The upstream review also records that real-checkpoint Qwen healing was unvalidated. This release integrates the reusable pruning/healing foundation with explicit scope, rather than claiming to reproduce the entire upstream engine.
