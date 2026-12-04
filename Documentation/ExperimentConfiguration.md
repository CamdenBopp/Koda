# Configurable experiments and saved-patch acceptance

Use an existing example, or generate a complete editable configuration:

```sh
swift run --package-path Integrations/MLX koda-mlx init-config --output my-experiment.json
./Scripts/run-smollm2.sh Runs/my-experiment 12 my-experiment.json
```

`Examples/smoke.json` retains the original two-case smoke fixture. `Examples/geography-arithmetic.json` is an independently written larger plumbing fixture: eight prompts per extraction population, twelve validation cases and twelve audit cases. Neither is a general model-quality benchmark.

Each evaluation case has an ID, prefix and expected continuation. New configurations score the **full continuation** by gold-prefix teacher forcing. Explicit/historical first-token mode remains available. Neither mode is a semantic correctness judge. See [scoring definitions](ContinuationScoring.md). It uses raw text and explicit special-token insertion. Prefix/continuation retokenization that changes the prefix is rejected. Defaults bound prefixes to 64 tokens; configurations may allow up to 256. Each split contains 1–256 cases. Strict JSON loading rejects unknown fields and unsupported schema versions.

Extraction, validation and audit prefixes must be unique, including case/whitespace/Unicode-normalized duplicates. Encoded token sequences are also checked for collisions across every split. Evaluation IDs must be globally unique. These checks prevent direct duplicate leakage; they do not establish semantic independence or eliminate pretrained-model contamination.

## Policy

New configurations set `candidateExecution` to `bakedWeights`: each trial evaluates the actual cast weight edit, and the selected arrays are exported unchanged. `runtimeProjection` remains available for explicit runtime experiments. Historical configurations without this field retain runtime semantics so their canonical fingerprints and saved reports remain verifiable.

Candidate selection uses validation data only. Candidates that violate validation sample/NLL/KL/accuracy limits cannot win even if their combined objective is lower. Every measured trial still trains the scalar sampler and records its eligibility checks. Audit data gates the final saved artifact only.

The configuration fixes these thresholds **before** search:

- Maximum mean forward KL from the base model, per split.
- Maximum mean next-token NLL regression from the base model, per split.
- Maximum first-token accuracy drop, per split.
- Minimum number of samples in each evaluation split.
- Optional runtime-versus-baked absolute logit tolerance.

Acceptance uses the **reopened saved weight patch**, not the runtime-intervention score. Validation and audit each need to pass all their own checks. Gains on one split cannot cancel regression on the other. Audit scores do not select search candidates. Disabling required runtime equivalence still records numerical drift; it permits accepting an independently evaluated baked artifact even when runtime arithmetic differs.

Every completed experiment saves `configuration.json`, `acceptance.json`, `report.json` and `parameter-edits.safetensors`. Rejected patches remain diagnostic candidates; they are not promoted or installed. CLI exit codes are **0** for accepted/success, **1** for invalid inputs/integrity or score-replay failures, and **2** for policy rejection. A rejected run deliberately returns 2 after preserving its report.

## Verify a saved patch

```sh
swift run --package-path Integrations/MLX koda-mlx verify \
  --model Models/smollm2-135m-instruct \
  --run Runs/my-experiment \
  --output Runs/my-experiment-verification.json
```

The verifier checks the recorded base model/tokenizer hashes, configuration fingerprint, exact dependency revisions and patch checksum before loading tensors. It restricts the patch filename and tensor names; checks weight/bias shapes, dtypes and finite values; and applies the patch only inside a scoped module replacement. It replays the recorded cases, compares token identities, scores and top-token predictions, recomputes acceptance, and checks baseline restoration. Original checkpoint files remain untouched.

The optional `pinned-tree.json` download inventory is excluded from base identity because it is not a model/tokenizer input. Other JSON and Safetensors files in the model directory are fingerprinted conservatively. This implementation supports top-level checkpoint files, not arbitrary external shard paths. New reports use schema 4 and include execution mode, candidate eligibility checks and selected-to-export metric agreement. Schemas 2 and 3 remain verifiable; schema 1 should be regenerated. The verifier replays schema 3/4 sampler suggestions/state and checks that selection agrees with the recorded journal.

Checksums detect mismatches against a **trusted local report**; they do not authenticate a publisher or make arbitrary untrusted Safetensors inputs safe. Verification compares numerical metrics with absolute tolerance 0.0001 and requires matching categorical predictions. A numerically different backend can therefore fail replay even if its aggregate score looks similar.

Baked search scores cast weights directly and verifies the reopened export against the selected candidate. Runtime projection may still differ, so runtime diagnostics are reported separately. Explicit runtime-mode search can produce a rejected baked artifact; it must pass the same final gates. Policy acceptance describes only the supplied data and thresholds, never a general deployment approval.

Baseline raw logits, log probabilities and probabilities are cached for reuse, with a 256 MiB admission budget independent of model/device working memory. Dense edit preparation caches the original projection component and always rebuilds candidates from the original values. Storage overflow and unsupported specialized linear subclasses fail explicitly.
