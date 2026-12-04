# Independent Swift evaluation

`KodaEvaluation` is a standalone SwiftPM library product. It depends only on `KodaCore` and `KodaNumerics`, with no optimizer, editing, model backend or Apple Evaluations requirement. The umbrella `Koda` library continues exporting the same continuation/case types, and historical experiment JSON fingerprints are preserved.

## Generic subjects and scorers

```swift
import Foundation
import KodaEvaluation

let suite = EvaluationSuite(
    id: "echo-check", version: "1",
    samples: [EvaluationSample(id: "one", input: "Hello")])
let subject = EvaluationSubject<String, String>(
    identity: SubjectIdentity(id: "echo", revision: "1")) { input in input }
let exact = TextMetrics.exactMatch { (reference: String) in reference }
let result = try await EvaluationRunner.run(
    suite: suite, subject: subject, evaluators: [exact])
try result.writeNew(to: URL(fileURLWithPath: "echo-result.json"))
```

Inputs and outputs can be any `Codable & Sendable` types. The subject is a replaceable async throwing function. Each `Evaluator<Input,Output>` has a declared ID, version, direction, aggregation and parameters, plus an async throwing scorer. It can also be called directly. `mapOutput` adapts an evaluator to a containing output type; `withDefinition` gives the adapted policy its declared identity/parameters. Custom Swift closures are not serialized or automatically fingerprinted. Callers must version their code and record all captured settings/reference policies in sample data, suite/subject metadata or metric definitions. Changing a closure without changing its declared identity cannot be detected.

`MetricObservation` distinguishes pass (1), fail (0), numeric score, ignored and error, with optional rationale and a positive finite weight. Ignored/error observations require a rationale, carry no numeric value and are excluded from numeric aggregation. Summaries retain all five counts and the eligible count. A failed quality check is a valid outcome; it is distinct from a thrown subject/scorer error. All-ignored/all-error metrics have an unavailable numeric summary, not a zero score.

Aggregation supports equal-observation means, weighted means, and perplexity as the exponential of weighted mean NLL. Perplexity overflow retains the finite log metric and reports an unavailable transformed value with an aggregation error. Weight/mean overflow is explicit. `TextMetrics.exactMatch` compares exact UTF8 bytes: it does not trim whitespace, fold case or normalize Unicode.

Samples run sequentially in declared order. Subject errors become per-sample error rows; scorer errors/nonfinite observations become metric error outcomes while other metrics continue. Task cancellation is thrown, including cancellation noticed after a callback returns; it is never converted into a benchmark failure. The runner itself publishes nothing.

## Native continuation suites

The independent suite format contains only an ID/version, cases and scoring settings. It has no extraction prompts, trial controls, acceptance policy or audit split:

```sh
swift run --package-path Integrations/MLX koda-mlx evaluate-suite \
  --model Models/smollm2-135m-instruct \
  --suite Examples/continuation-suite.json \
  --output Runs/my-suite.json
```

`Examples/continuation-suite.json` contains twelve invented phrase continuations. `Examples/alternative-continuations.json` scores two alternatives under the same prompt; sharing a prefix is allowed in an evaluation suite. Editing/search configurations still enforce disjoint extraction/validation/audit prefixes.

The Swift entry point is `NativeExperiment.evaluate(directory:suite:metrics:)`. It accepts a `ContinuationSuite` and optional custom `[Evaluator<EvaluationCase,ConditionalLikelihood>]`. The adapter loads one model container, validates vocabulary bounds before inference, computes each conditional likelihood under exclusive access with fresh state, then runs the Swift metrics over portable CPU outputs. Llama, Qwen2 and Qwen3 public vocabulary contracts are recognized; only SmolLM2's Llama implementation has real-model validation. Invalid input/tokenization or model failures throw before result publication.

The default metrics are case mean NLL, token-weighted mean NLL, token-weighted corpus perplexity, all-target greedy match and token accuracy. Every `ConditionalLikelihood` retains prefix IDs and complete `ContinuationScores`; the baseline/candidate fields are equal in read-only scoring. The corpus independently summarizes the same outputs. Full-continuation and explicit first-token settings are supported. See [token alignment and metric definitions](ContinuationScoring.md).

The native report includes the original suite, exact model artifact hashes, adapter/backend/tokenizer identity, parameter dtypes, environment, timing and separate MLX/process memory observations. Its nested generic run contains samples, outputs, per-metric observations, summaries and a specification fingerprint. CLI exit 0 means evaluation completed without errors even if quality checks fail. Exit 1 means invalid input/inference failure, or a completed report containing metric/aggregation errors; completed diagnostic reports remain available. Existing outputs are refused. The older `evaluate --config` path remains compatible.

## Artifacts and bounds

`EvaluationRun<Input,Output>.load(_:)` checks the specification fingerprint, sample ordering, metric keys/outcomes and rederived summaries. `NativeSuiteEvaluation.load(_:)` additionally checks suite/model/adapter identity, per-token summary consistency, the read-only contract and corpus aggregation. These are consistency checks; they do not rerun custom closures or authenticate an artifact's author. Re-executing the subject/metrics is the independent replay oracle.

The specification fingerprint covers the suite/sample data and metadata, subject identity and metadata, and ordered metric definitions. Timings/environment/output values are outside that input fingerprint. Native subject identity includes the exact model artifact manifest hash and pinned adapter/backend metadata. Custom metrics must declare their own implementation versions and parameters.

Limits are 512 samples, 32 unique metric IDs, 8 MiB canonical suite JSON, 64 MiB encoded result rows and 80 MiB saved run JSON. Metadata is bounded to 128 entries/64 KiB total; each rationale is at most 4 KiB. The CLI reads suite JSON with a bounded file reader. Native scoring also applies the existing prefix/continuation, logit-tensor and probability-cache guards. Generic subjects can allocate memory before returning; JSON limits are not a process-memory sandbox or a generation-length policy. Publication uses a new staging file and never overwrites an existing artifact.

This provides an independent evaluation foundation. There is no Apple Evaluations bridge, model judge, transcript/tool-call evaluator, streaming dataset loader or claim of Apple/harness parity. See [the comparison direction](../Research/AppleEvaluations.md) and [measured validation](Validation-EvaluationAPI.md).
