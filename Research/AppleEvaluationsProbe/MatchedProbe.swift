import Foundation
import Evaluations

struct Fixture: SampleProtocol {
    let id: String
    let input: Int
    let expected: Int?
}
enum FixtureError: Error { case subjectFailure; case evaluatorFailure }
let fixtures = [
    Fixture(id: "a", input: 1, expected: 2),
    Fixture(id: "b", input: 2, expected: 5),
    Fixture(id: "c", input: -3, expected: -6),
    Fixture(id: "skip", input: 0, expected: 999),
]
let errorFixture = Fixture(id: "error", input: 999, expected: 1998)
let exactMatch = Metric("exactMatch")
let absoluteError = Metric("absoluteError")

struct MatchedEvaluation: Evaluation {
    let dataset: ArrayLoader<Fixture>
    let throwInSubject: Bool
    let throwInEvaluator: Bool
    init(subjectError: Bool = false, evaluatorError: Bool = false) {
        dataset = ArrayLoader(samples: fixtures + ((subjectError || evaluatorError) ? [errorFixture] : []))
        throwInSubject = subjectError
        throwInEvaluator = evaluatorError
    }
    func subject(from sample: Fixture) async throws -> ModelSubject<Int> {
        if throwInSubject && sample.id == "error" { throw FixtureError.subjectFailure }
        return ModelSubject(value: sample.input * 2)
    }
    var evaluators: Evaluators {
        Evaluator { input, subject in
            if throwInEvaluator && input.id == "error" { throw FixtureError.evaluatorFailure }
            if input.id == "skip" { return exactMatch.ignore(rationale: "fixture requests ignore") }
            guard let expected = input.expected else { return exactMatch.ignore(rationale: "missing expected") }
            return subject.value == expected ? exactMatch.passing() : exactMatch.failing()
        }
        Evaluator { input, subject in
            if input.id == "skip" { return absoluteError.ignore(rationale: "fixture requests ignore") }
            guard let expected = input.expected else { return absoluteError.ignore(rationale: "missing expected") }
            return absoluteError.scoring(Double(abs(subject.value - expected)))
        }
    }
    func aggregateMetrics(using aggregator: inout MetricsAggregator) {
        aggregator.computeMean(of: exactMatch)
        aggregator.computeMean(of: absoluteError)
    }
}

// Also establish that the core public API supports a generic app subject;
// the ModelSubject wrapper and closure-based Evaluator are conveniences.
struct IntegerSubject: EvaluationSubject, Codable, Sendable { let value: Int }
struct IntegerEvaluator: EvaluatorProtocol {
    func metrics(subject: IntegerSubject, input: Fixture) async throws -> [Metric] {
        if input.id == "skip" { return [exactMatch.ignore(), absoluteError.ignore()] }
        guard let expected = input.expected else { return [exactMatch.ignore(), absoluteError.ignore()] }
        return [subject.value == expected ? exactMatch.passing() : exactMatch.failing(),
                absoluteError.scoring(Double(abs(subject.value - expected)))]
    }
}
struct GenericEvaluation: Evaluation {
    let dataset = ArrayLoader(samples: fixtures)
    func subject(from sample: Fixture) async throws -> IntegerSubject { IntegerSubject(value: sample.input * 2) }
    var evaluators: Evaluators { IntegerEvaluator() }
    func aggregateMetrics(using aggregator: inout MetricsAggregator) {
        aggregator.computeMean(of: exactMatch)
        aggregator.computeMean(of: absoluteError)
    }
}

@main struct Main {
    static func main() async throws {
        let runs: [(String, EvaluationResult)] = [
            ("clean", try await MatchedEvaluation().run(info:["fixture":"matched-deterministic-v1"])),
            ("subject-error", try await MatchedEvaluation(subjectError:true).run()),
            ("evaluator-error", try await MatchedEvaluation(evaluatorError:true).run()),
            ("generic-subject", try await GenericEvaluation().run()),
        ]
        for (name, result) in runs {
            print("RUN \(name) rows=\(result.detailed.rows.count) exactMatch.mean=\(result.aggregateValue(.mean(of:exactMatch))) absoluteError.mean=\(result.aggregateValue(.mean(of:absoluteError)))")
            print("ERRORS inference=\(result.errors.inferenceFailureCount) evaluator=\(result.errors.evaluatorFailureCount) anyInference=\(result.errors.anyInferenceProduced) metricsNotFound=\(result.errors.metricsNotFound)")
            let inputs = result.detailed[MatchedEvaluation().inputColumn]
            let exactScores = result.detailed[metric: exactMatch]
            let numericScores = result.detailed[metric: absoluteError]
            for row in 0..<inputs.count {
                print("ROW id=\(inputs[row]?.id ?? "?") exact=\(String(describing:exactScores[row]?.value)) absolute=\(String(describing:numericScores[row]?.value))")
            }
            let data = try result.jsonData()
            try data.write(to: URL(fileURLWithPath:"/tmp/koda-research/apple-evaluations/\(name).json"))
            let loaded = try EvaluationResult(jsonData:data)
            print("JSON reload rows=\(loaded.detailed.rows.count); summary column type is String (aggregateValue after reload was observed to crash)")
        }
    }
}
