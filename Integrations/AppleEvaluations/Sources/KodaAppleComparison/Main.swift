import Foundation
import Evaluations
import KodaEvaluation
import KodaCore

struct Fixture: SampleProtocol {
    let id: String
    let input: Int
    let expected: Int?
}
enum FixtureFailure: Error { case subject }
let exact = Metric("exactMatch"), absolute = Metric("absoluteError")
let fixtures = [Fixture(id:"a",input:1,expected:2),Fixture(id:"b",input:2,expected:5),Fixture(id:"c",input:-3,expected:-6),Fixture(id:"skip",input:0,expected:999)]
struct AppleFixtureEvaluation: Evaluations.Evaluation {
    let dataset: ArrayLoader<Fixture>
    let subjectError: Bool
    init(subjectError: Bool) {
        self.subjectError = subjectError
        dataset = ArrayLoader(samples:fixtures+(subjectError ? [Fixture(id:"error",input:999,expected:1998)]:[]))
    }
    func subject(from sample: Fixture) async throws -> ModelSubject<Int> {
        if subjectError && sample.id == "error" { throw FixtureFailure.subject }
        return ModelSubject(value:sample.input*2)
    }
    var evaluators: Evaluators {
        Evaluations.Evaluator { input,subject in
            if input.id == "skip" { return exact.ignore(rationale:"fixture requests ignore") }
            return subject.value == input.expected ? exact.passing() : exact.failing()
        }
        Evaluations.Evaluator { input,subject in
            if input.id == "skip" { return absolute.ignore(rationale:"fixture requests ignore") }
            return absolute.scoring(Double(abs(subject.value-input.expected!)))
        }
    }
    func aggregateMetrics(using aggregator: inout MetricsAggregator) { aggregator.computeMean(of:exact); aggregator.computeMean(of:absolute) }
}
struct ComparedRow: Codable, Equatable {
    let id: String
    let exactOutcome: String
    let absoluteOutcome: String
    let absoluteValue: Double?
    let subjectFailed: Bool
}
struct MatchedComparison: Codable {
    let fixtureVersion: String
    let includesSubjectError: Bool
    let appleRows: [ComparedRow]
    let kodaRows: [ComparedRow]
    let appleMeans: [Double]
    let kodaMeans: [Double]
    let appleSubjectErrors: Int
    let kodaSubjectErrors: Int
    let appleSeconds: Double
    let kodaSeconds: Double
    let resultsMatch: Bool
    let environment: String
}
func runComparison(subjectError: Bool, directory: URL?) async throws -> MatchedComparison {
    let appleEvaluation = AppleFixtureEvaluation(subjectError:subjectError)
    let samples = fixtures+(subjectError ? [Fixture(id:"error",input:999,expected:1998)]:[])
    let start = ProcessInfo.processInfo.systemUptime
    let apple = try await appleEvaluation.run(info:["fixture":"koda-matched-integer-v1"])
    let appleSeconds = ProcessInfo.processInfo.systemUptime-start
    let suite = EvaluationSuite(id:"koda-matched-integer-v1",samples:samples.map { EvaluationSample(id:$0.id,input:$0) })
    let subject = EvaluationSubject<Fixture,Int>(identity:SubjectIdentity(id:"integer-double",revision:"1")) { input in
        if subjectError && input.id == "error" { throw FixtureFailure.subject }
        return input.input*2
    }
    let metrics: [KodaEvaluation.Evaluator<Fixture,Int>] = [
        KodaEvaluation.Evaluator(definition:MetricDefinition(id:"exactMatch",direction:.higherIsBetter)) { input,value in
            if input.id == "skip" { return .ignored("fixture requests ignore") }; return value == input.expected ? .pass():.fail()
        },
        KodaEvaluation.Evaluator(definition:MetricDefinition(id:"absoluteError",direction:.lowerIsBetter)) { input,value in
            if input.id == "skip" { return .ignored("fixture requests ignore") }; return .score(Double(abs(value-input.expected!)))
        }
    ]
    let koda = try await EvaluationRunner.run(suite:suite,subject:subject,evaluators:metrics)
    let inputs = apple.detailed[appleEvaluation.inputColumn], responses = apple.detailed[appleEvaluation.responseColumn]
    let exactValues = apple.detailed[metric:exact], absoluteValues = apple.detailed[metric:absolute]
    func outcome(_ value: Metric.Value?) -> String {
        switch value {
        case .passing?: return "pass"
        case .failing?: return "fail"
        case .scoring?: return "score"
        case .ignore?: return "ignored"
        case nil: return "missing"
        @unknown default: return "unknown"
        }
    }
    let appleRows = inputs.indices.map { i in
        // Apple has a separate inference-error channel; its error metric cells are
        // ignored. Normalize only rows whose response is absent, retaining that fact.
        let failed = responses[i] == nil
        return ComparedRow(id:inputs[i]!.id,exactOutcome:failed ? "error":outcome(exactValues[i]?.value),absoluteOutcome:failed ? "error":outcome(absoluteValues[i]?.value),absoluteValue:absoluteValues[i]?.doubleValue,subjectFailed:failed)
    }.sorted { $0.id < $1.id }
    let kodaRows = koda.results.map { row in ComparedRow(id:row.id,exactOutcome:row.metrics["exactMatch"]!.outcome.rawValue,absoluteOutcome:row.metrics["absoluteError"]!.outcome.rawValue,absoluteValue:row.metrics["absoluteError"]!.value,subjectFailed:row.subjectError != nil) }.sorted { $0.id < $1.id }
    let appleMeans = [apple.aggregateValue(.mean(of:exact)),apple.aggregateValue(.mean(of:absolute))]
    let kodaMeans = koda.summaries.map { $0.value! }
    let errors = koda.results.filter { $0.subjectError != nil }.count
    let match = appleRows == kodaRows && zip(appleMeans,kodaMeans).allSatisfy { abs($0-$1)<1e-12 } && apple.errors.inferenceFailureCount == errors
    let result = MatchedComparison(fixtureVersion:"koda-matched-integer-v1",includesSubjectError:subjectError,appleRows:appleRows,kodaRows:kodaRows,appleMeans:appleMeans,kodaMeans:kodaMeans,appleSubjectErrors:apple.errors.inferenceFailureCount,kodaSubjectErrors:errors,appleSeconds:appleSeconds,kodaSeconds:koda.elapsedSeconds,resultsMatch:match,environment:ProcessInfo.processInfo.operatingSystemVersionString)
    if let directory {
        try FileManager.default.createDirectory(at:directory,withIntermediateDirectories:false)
        let encoder = JSONEncoder(); encoder.outputFormatting = [.prettyPrinted,.sortedKeys]
        try encoder.encode(result).write(to:directory.appendingPathComponent("comparison.json"),options:.withoutOverwriting)
        try encoder.encode(koda).write(to:directory.appendingPathComponent("koda.json"),options:.withoutOverwriting)
        try apple.jsonData().write(to:directory.appendingPathComponent("apple.json"),options:.withoutOverwriting)
    }
    return result
}
@main struct ComparisonCLI {
    static func main() async throws {
        let args = Array(CommandLine.arguments.dropFirst())
        guard args.count == 2 || args.count == 4 else { print("Usage: koda-apple-compare --output DIRECTORY [--native-suite FILE]"); return }
        var options = [String:String]()
        for i in stride(from:0,to:args.count,by:2) {
            guard ["--output","--native-suite"].contains(args[i]) && options[args[i]] == nil else { throw CocoaError(.coderInvalidValue) }
            options[args[i]] = args[i+1]
        }
        guard let path = options["--output"] else { throw CocoaError(.coderInvalidValue) }
        let output = URL(fileURLWithPath:path)
        guard !FileManager.default.fileExists(atPath:output.path) else { throw CocoaError(.fileWriteFileExists) }
        let stage = try StagingDirectory(destination:output,kind:"apple-evaluation-comparison"); defer { stage.cleanup() }
        for errors in [false,true] {
            let result = try await runComparison(subjectError:errors,directory:stage.url.appendingPathComponent(errors ? "subject-error":"clean"))
            guard result.resultsMatch else { throw CocoaError(.coderInvalidValue) }
            print("\(errors ? "subject-error":"clean"): matched rows, errors and means \(result.appleMeans)")
        }
        if let native = options["--native-suite"] {
            try await compareFrozenNativeSuite(file:URL(fileURLWithPath:native),directory:stage.url.appendingPathComponent("native-metrics"))
        }
        try stage.publish()
    }
}
