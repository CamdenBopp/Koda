# Apple Evaluations: public API and matched deterministic execution

Verified 2026-11-09. Apple Evaluations runs the specified deterministic integer evaluation successfully on this Mac, directly from a command-line executable and from a SwiftPM test target. The earlier ordinary `swiftc` import failure was a framework search-path issue, not evidence that the framework was unavailable.

This investigation used only Apple's official documentation, installed public `.swiftinterface`, framework property-list/link metadata, and independently authored fixtures. No Koda implementation, Apple framework implementation, third-party source, model weights, or new dependency was consulted or downloaded. Probes live in `/tmp/koda-research/apple-evaluations`; durable research artifacts are in [AppleEvaluationsProbe](AppleEvaluationsProbe/).

## Environment and availability

| Item | Observed value |
|---|---|
| Host | macOS 27.2, build 26B118, Apple Silicon |
| Xcode | 27.1, build 27A9275 |
| `swift --version` | Apple Swift 6.4, swiftlang-6.4.0.34.1, clang-2100.3.34.1 |
| macOS SDK | 27.0 |
| Framework bundle | Evaluations 1.0, CFBundleVersion 1 |
| Swift interface module version | 25070 |
| Public API availability | `@available(anyAppleOS 27.0, *)`, `@available(tvOS, unavailable)` |

Apple's [framework availability](https://developer.apple.com/documentation/evaluations) lists Xcode 27.0+, macOS/iOS/iPadOS/Mac Catalyst/visionOS/watchOS 27.0+. The installed interface agrees on the OS 27 public API boundary. Framework build/deployment metadata mentions macOS 14.0; that does **not** override public declarations requiring 27.0.

Installed public interface inspected:

```text
/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/Library/Frameworks/Evaluations.framework/Modules/Evaluations.swiftmodule/arm64-apple-macos.swiftinterface
```

The framework is in Xcode's platform **Developer/Library/Frameworks**, rather than the ordinary macOS SDK framework search directory. `Testing` and `_Testing_Foundation` are linked developer-framework dependencies. No optional integration package or testing plug-in installation was needed for the successful executions below.

## Minimal public contract

The following are exact public signatures from the installed interface, with module qualification removed for readability. Availability attributes and generated conformances are omitted. The relationship is generic: a sample has typed input and expected output; an async subject produces the same value type; evaluators return metric values.

```swift
public protocol SampleProtocol: Decodable, Encodable, Sendable {
    associatedtype Input: CustomStringConvertible
    associatedtype ExpectedValue
    var input: Self.Input { get }
    var expected: Self.ExpectedValue? { get }
}
public protocol EvaluationSubject<Value> {
    associatedtype Value: Decodable, Encodable
    var value: Self.Value { get }
    var transcript: StructuredTranscript? { get }
}
public protocol Loader<Sample>: Sendable {
    associatedtype Sample: SampleProtocol
    var stream: any AsyncSequence<Self.Sample, any Error> { get }
}
public struct ArrayLoader<Sample>: Loader where Sample: SampleProtocol {
    public init(samples: [Sample])
    public var stream: any AsyncSequence<Sample, any Error> { get }
}
public protocol Evaluation: Sendable {
    associatedtype Sample where Self.Sample == Self.SampleLoader.Sample,
        Self.Sample.ExpectedValue == Self.Subject.Value
    associatedtype Subject: EvaluationSubject
    associatedtype SampleLoader: Loader
    var dataset: Self.SampleLoader { get }
    nonisolated(nonsending) func subject(from sample: Self.Sample) async throws -> Self.Subject
    @EvaluatorsBuilder<Self.Sample, Self.Subject> var evaluators: Self.Evaluators { get }
    func aggregateMetrics(using aggregator: inout MetricsAggregator)
}
public protocol EvaluatorProtocol<Input, Subject>: Sendable {
    associatedtype Input: SampleProtocol where Self.Input.ExpectedValue == Self.Subject.Value
    associatedtype Subject: EvaluationSubject
    nonisolated(nonsending) func metrics(subject: Self.Subject, input: Self.Input) async throws -> [Metric]
}
```

`Evaluation.Evaluators` is `[any EvaluatorProtocol<Self.Sample, Self.Subject>]`. `EvaluationSubject` supplies a default `transcript` implementation, so a custom integer subject need only provide `value`. A `ModelSubject<Value>` convenience wrapper supports any Codable, Sendable value and an optional transcript. The closure-based `Evaluator<Input>` convenience specifically uses `ModelSubject<Input.ExpectedValue>`:

```swift
public init(_ evaluate: nonisolated(nonsending) @escaping
    (Input, ModelSubject<Input.ExpectedValue>) async throws -> Metric)
```

That convenience restriction is **not** a restriction of the generic evaluation engine. The probe also runs `IntegerSubject: EvaluationSubject` plus `IntegerEvaluator: EvaluatorProtocol`, without a model or transcript, over the same four fixtures and produces identical means.

Apple's [introductory guide](https://developer.apple.com/documentation/evaluations/evaluating-language-model-responses) documents the sample → subject → evaluator → aggregator loop. [Evaluation](https://developer.apple.com/documentation/evaluations/evaluation), [SampleProtocol](https://developer.apple.com/documentation/evaluations/sampleprotocol), and [EvaluatorProtocol](https://developer.apple.com/documentation/evaluations/evaluatorprotocol) describe the public extension points.

## Outcomes and aggregation

```swift
public struct Metric: Sendable, Equatable {
    public let name: String
    public let value: Metric.Value
    public let rationale: String?
    public enum Value: Equatable, Sendable {
        case passing
        case failing
        case scoring(Double)
        case ignore
    }
    public init(_ name: String)
    public func passing(rationale: String? = nil) -> Metric
    public func failing(rationale: String? = nil) -> Metric
    public func scoring(_ value: Double, rationale: String? = nil) -> Metric
    public func ignore(rationale: String? = nil) -> Metric
    public var doubleValue: Double? { get }
}
```

Errors are represented separately from `Metric.Value`. `EvaluationRunErrors` exposes inference/evaluator failure counts, failing evaluator types, `anyInferenceProduced`, `metricsNotFound`, and `hasFailures`. There is no `.error` metric case. [Metric](https://developer.apple.com/documentation/evaluations/metric) and [EvaluationRunErrors](https://developer.apple.com/documentation/evaluations/evaluationrunerrors) are the relevant official contracts.

`MetricsAggregator` supports mean, median, mode, minimum, maximum, standard deviation, variance, named groups, and a custom single-metric aggregation:

```swift
public mutating func computeMean(of metric: Metric)
public mutating func custom(of metric: Metric, label: String, _ body: ([Double]) -> Double)
```

The installed public interface exposes no built-in weighted-mean operation or per-sample weight property. The custom closure receives numeric values for one metric; it does not receive the samples or a weights vector. A weighted comparison therefore requires a separately specified computation rather than claiming that Apple's ordinary mean is weighted. [MetricsAggregator](https://developer.apple.com/documentation/evaluations/metricsaggregator) and [custom aggregation](https://developer.apple.com/documentation/evaluations/metricsaggregator/custom(of:label:_:)) document this surface.

## Exact matched fixtures and observed results

The independently authored subject returns `sample.input * 2`. Both metrics explicitly ignore `id == "skip"` with rationale `fixture requests ignore`. Exact match is pass/fail; absolute error is `Double(abs(output - expected))`.

| id | input | expected | output | exact match | absolute error |
|---|---:|---:|---:|---|---:|
| a | 1 | 2 | 2 | pass | 0 |
| b | 2 | 5 | 4 | fail | 1 |
| c | -3 | -6 | -6 | pass | 0 |
| skip | 0 | 999 | 0 | ignore | ignore |

Four-case result: **4 rows, exact-match mean 2/3, absolute-error mean 1/3, no run errors.** Ignored cells do not contribute to these means. The same outcome was verified with the generic custom subject/evaluator path.

The subject-error variant adds `{id: "error", input: 999, expected: 1998}`. For that sample the subject throws the independently authored `FixtureError.subjectFailure`. Apple retains the fifth row, with `Response: null`, a `SubjectInferenceError` reason, and ignored metrics. `inferenceFailureCount == 1`; both numeric means remain unchanged. The thrown sample is therefore an error row **and** excluded from eligible metric values, rather than converted to a failing exact-match value.

A separate exploratory evaluator-error variant produces the fifth subject normally and throws only in its exact-match evaluator. Apple retains the row and `EvaluatorErrors`, reports `evaluatorFailureCount == 1`, ignores that exact-match cell, and still computes absolute error for that row. Exact mean remains 2/3; absolute error becomes 1/4. This is an additional error-isolation probe, not the four/five-case matched comparison.

Selected actual stdout:

```text
RUN clean rows=4 exactMatch.mean=0.6666666666666666 absoluteError.mean=0.3333333333333333
ERRORS inference=0 evaluator=0 anyInference=true metricsNotFound=[]
RUN subject-error rows=5 exactMatch.mean=0.6666666666666666 absoluteError.mean=0.3333333333333333
ERRORS inference=1 evaluator=0 anyInference=true metricsNotFound=[]
RUN evaluator-error rows=5 exactMatch.mean=0.6666666666666666 absoluteError.mean=0.25
ERRORS inference=0 evaluator=1 anyInference=true metricsNotFound=[]
RUN generic-subject rows=4 exactMatch.mean=0.6666666666666666 absoluteError.mean=0.3333333333333333
ERRORS inference=0 evaluator=0 anyInference=true metricsNotFound=[]
```

Full [source](AppleEvaluationsProbe/MatchedProbe.swift), [stdout](AppleEvaluationsProbe/matched-output.txt), [clean JSON](AppleEvaluationsProbe/clean.json), [subject-error JSON](AppleEvaluationsProbe/subject-error.json), and [evaluator-error JSON](AppleEvaluationsProbe/evaluator-error.json) are preserved. These are actual native framework executions; no compatibility implementation stands in for Apple.

## Working build/run settings

Run the saved probe:

```sh
/Users/camden/Koda/Research/AppleEvaluationsProbe/run.sh
```

Equivalent tested settings:

```sh
swiftc -parse-as-library -target arm64-apple-macosx27.0 \
  -sdk /Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk \
  -F /Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/Library/Frameworks \
  -Xlinker -rpath -Xlinker /Applications/Xcode.app/Contents \
  -Xlinker -rpath -Xlinker /Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/Library/Frameworks \
  /tmp/koda-research/apple-evaluations/MatchedProbe.swift \
  -o /tmp/koda-research/apple-evaluations/matched-probe
/tmp/koda-research/apple-evaluations/matched-probe
```

The first rpath is necessary because this installed Evaluations framework's public linker install name starts `@rpath/Developer/Platforms/...`. The second resolves developer test-framework dependencies. Using only the framework directory as rpath caused an actual dyld failure; adding Xcode's `Contents` resolved it. No binary patching was used.

### SwiftPM and Swift Testing

A dependency-free throwaway SwiftPM package with `.macOS("27.0")`, the same `-F`, and linker rpaths ran successfully:

```sh
swift test --package-path /tmp/koda-research/apple-evaluations/SwiftPM
```

Preserved [Package.swift](AppleEvaluationsProbe/SwiftPM/Package.swift), [test source](AppleEvaluationsProbe/SwiftPM/Tests/MatchedTests/MatchedTests.swift), and [test output](AppleEvaluationsProbe/swift-test-output.txt). The three Swift Testing tests verify clean means, error-row preservation/means, and native trait integration:

```swift
@Test(.evaluates(MatchedEvaluation())) func integratedTrait() async throws {
    let result = EvaluationContext.current.result
    #expect(result.aggregateValue(.mean(of: exactMatch)) == 2.0 / 3.0)
}
```

Actual output includes `Attached 'MatchedEvaluation.xcevalresult' to integratedTrait()` and `Test run with 3 tests in 0 suites passed`. SwiftPM also prints an XCTest discovery summary with zero XCTest tests; that is not the Swift Testing test count. Apple's [EvaluationTrait](https://developer.apple.com/documentation/evaluations/evaluationtrait) supports this integration. Xcode Report navigator UI was not independently exercised.

## Results and export contract, plus a reproduced reload limitation

```swift
nonisolated(nonsending) public func run(info: [String: String] = [:]) async throws -> EvaluationResult
public var summary: DataFrame { get }
public var detailed: DataFrame { get }
public let errors: EvaluationRunErrors
public func aggregateValue(_ operation: AggregationOperation) -> Double
public func jsonData(includeReportMetadata: Bool = false,
    includeTranscripts: Bool = false,
    jsonOptions: JSONSerialization.WritingOptions = [.prettyPrinted, .sortedKeys]) throws -> Data
@discardableResult public func saveJSON(to directory: URL,
    includeReportMetadata: Bool = false, includeTranscripts: Bool = false) throws -> URL
public static func loadJSON(from url: URL) throws -> EvaluationResult
public init(jsonData data: Data) throws
```

The DataFrame properties and export methods above are members of `EvaluationResult`; `run` is an `Evaluation` extension. Typed live DataFrame access is provided by `result.detailed[evaluation.inputColumn]`, `result.detailed[evaluation.responseColumn]`, `result.detailed[evaluation.expectedColumn]`, and `result.detailed[metric: metric]`. [run(info:)](https://developer.apple.com/documentation/evaluations/evaluation/run(info:)) documents error columns, while [EvaluationResult](https://developer.apple.com/documentation/evaluations/evaluationresult) documents results and export.

`jsonData()` successfully exports structured summary metrics, per-row pass/fail/score/ignore and rationale, expected/input/response representations, run identifiers/timestamps, and run-error details where present. Inputs/expected values are JSON/text representations within the report rather than fully preserving arbitrary generic Swift types.

**Observed Xcode 27.1 reload limitation:** `EvaluationResult(jsonData:)` accepts the exported JSON and preserves row counts, but reloads summary columns as `Column<String>`. Calling `aggregateValue(.mean(of: exactMatch))` on that reloaded result aborts with:

```text
Could not cast value of type 'TabularData.Column<Swift.String>' to 'TabularData.Column<Evaluations.AggregateMetric>'.
```

This was observed in a real process (exit 134), not inferred from signatures. A separate [ReloadCrash.swift](AppleEvaluationsProbe/ReloadCrash.swift) preserves the isolated reproduction; the normal matched probe avoids that crashing call and exits successfully. Live results aggregate correctly, and exported JSON contains correct numeric summaries, so downstream report consumers can read those JSON values directly. Full typed in-memory roundtrip cannot be claimed on this installed version.

The online `run` documentation also refers to phased evaluation types absent from this installed public interface. Treat the installed SDK as the executable contract for this comparison; no unverified online-only API was used.
