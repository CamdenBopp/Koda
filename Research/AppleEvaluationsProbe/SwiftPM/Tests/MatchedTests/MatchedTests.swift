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


import Testing
@Test func cleanMatchedRun() async throws {
    let result = try await MatchedEvaluation().run()
    #expect(result.detailed.rows.count == 4)
    #expect(result.aggregateValue(.mean(of:exactMatch)) == 2.0/3.0)
    #expect(result.aggregateValue(.mean(of:absoluteError)) == 1.0/3.0)
    #expect(!result.errors.hasFailures)
}
@Test func subjectErrorPreservesRowsAndMeans() async throws {
    let result = try await MatchedEvaluation(subjectError:true).run()
    #expect(result.detailed.rows.count == 5)
    #expect(result.errors.inferenceFailureCount == 1)
    #expect(result.aggregateValue(.mean(of:exactMatch)) == 2.0/3.0)
    #expect(result.aggregateValue(.mean(of:absoluteError)) == 1.0/3.0)
}
@Test(.evaluates(MatchedEvaluation())) func integratedTrait() async throws {
    let result = EvaluationContext.current.result
    #expect(result.aggregateValue(.mean(of:exactMatch)) == 2.0/3.0)
}
