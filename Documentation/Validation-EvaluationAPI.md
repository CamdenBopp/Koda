# Independent evaluation validation — 2026-11-08

The new `KodaEvaluation` product builds with only `KodaCore` and `KodaNumerics`: `swift build --target KodaEvaluation` succeeded. Its seven tests import those modules directly and require neither editing/optimization modules nor MLX/Apple Evaluations. The complete core package has 36 existing tests plus those seven. The optional native package has 20 tests including artifact validation and a round-trip of the real suite fixture: **63 tests total**.

Automated checks cover deterministic order; explicit pass/fail/score/ignored/error counts; subject and metric exceptions; nonfinite metric rejection; cancellation propagation; UTF8-exact matching of composed/decomposed Unicode and trailing whitespace; output adaptation; model/sample/metric-version/parameter fingerprints; atomic no-overwrite publication; aggregate corruption; duplicate sample IDs; strict native suite loading; weighted token likelihood/perplexity; log/weight overflow; native artifact identity and per-token/corpus consistency. Existing edit, optimizer, serialization, replay, materialization and activation tests remain in the run.

## Real native suite

`Runs/independent-suite-002.json` uses `Examples/continuation-suite.json`, containing the same twelve invented cases previously evaluated through an edit configuration. It has no extraction/search/policy fields. Model and dependency pins are unchanged from [continuation validation](Validation-Continuation.md).

An independent comparison found exact equality of prefix IDs and all **46 token comparisons** with `Runs/continuation-baseline-001.json`. Thus factoring the evaluation types and scorer preserved the previously measured full-continuation behavior. The final report was validated before atomic publication; `Fixtures/continuation-suite-report.json` in the native test target preserves that report for independent load/re-encode checks without loading model weights.

| Metric | Value |
| --- | ---: |
| Equal-case mean NLL | 1.44946598573106 |
| Token mean NLL | 1.5531108259818787 |
| Corpus perplexity | 4.726149567114989 |
| All-target greedy match | 0.3333333333333333 |
| Token accuracy | 0.6521739130434782 |

Every default metric had 12 eligible observations and no ignored/error outcomes. Perplexity was independently recomputed as `exp(sum(total NLL)/46)` and matched the metric and corpus summaries within `1e-12`. This small invented dataset is an integration fixture, not broad quality evidence.

The final run took **2.957 seconds** including model/hash/scoring work; MLX peak was **288,726,000 bytes**, process lifetime peak RSS **354,271,232 bytes**. These are machine observations, not process memory guarantees. The generic runner's own timing covers its portable subject/metric phase; the native outer timing includes model work.

`Runs/independent-suite-replay-002.json` reran the command in a fresh process. Its sample outputs, per-metric observations, summaries, suite, subject, metric definitions and specification fingerprint were exactly equal. Fingerprint: `89665a611a546cd8865623393c9c7f8ea22d61a1d9d25204d4fd16b5744a77ae`. Timings and memory differ by design and are outside this input fingerprint.

## Shared-prefix alternatives

`Runs/alternative-suite-002.json` uses `Examples/alternative-continuations.json`. Both cases share `The capital of France is`; one scores ` Paris.`, the other ` Lyon.`. The saved prefix IDs match exactly. Total NLLs were **1.4136640649758863** and **8.113080745445973**, respectively. This proves shared-prefix scoring works and the actual model assigns greater likelihood to the first continuation. No multiple-choice task aggregation or general model-quality conclusion is implied. Editing/search dataset disjointness remains separately enforced and tested.

## Limits

The generic library serializes declared metric identities/settings, not executable closure code. Custom logic must be versioned by the caller. Saved-result validation rederives aggregates and checks contracts; it does not authenticate results or reexecute a model. Apple Evaluations, judges, tool-call scoring, streaming ingestion and broad architecture parity remain unimplemented. See [the API contract](EvaluationAPI.md).
