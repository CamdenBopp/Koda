import Foundation
import Testing
import KodaCore
import KodaNumerics
import KodaEvaluation

private func textSuite(_ values: [String] = ["alpha","beta"]) -> EvaluationSuite<String> {
    EvaluationSuite(id:"fixture",samples:values.enumerated().map { EvaluationSample(id:"case-\($0.offset)",input:$0.element) })
}
private let identity = SubjectIdentity(id:"fixture-subject",revision:"1",metadata:["policy":"deterministic"])

@Test func independentEvaluationRetainsOrderFailuresAndIgnoredCounts() async throws {
    let suite = textSuite(["same","different","skip","subject-error"])
    let subject = EvaluationSubject<String,String>(identity:identity) { value in
        if value == "subject-error" { throw KodaError.invalid("fixture failure") }
        return value == "different" ? "changed" : value
    }
    let exact = TextMetrics.exactMatch { (input: String) in input }
    let optional = Evaluator<String,String>(definition:MetricDefinition(id:"optional",direction:.higherIsBetter)) { input,_ in
        input == "skip" ? .ignored("not applicable") : .score(4)
    }
    let result = try await EvaluationRunner.run(suite:suite,subject:subject,evaluators:[exact,optional])
    try result.validate()
    #expect(result.results.map(\.id) == suite.samples.map(\.id))
    #expect(result.summaries[0].eligibleCount == 3 && result.summaries[0].errorCount == 1)
    #expect(result.summaries[0].passCount == 2 && result.summaries[0].failCount == 1)
    #expect(abs(result.summaries[0].value!-2.0/3) < 1e-12)
    #expect(result.summaries[1].ignoredCount == 1 && result.summaries[1].errorCount == 1)
    #expect(result.summaries[1].eligibleCount == 2 && result.summaries[1].value == 4)
    #expect(result.hasErrors)
    let reopened = try EvaluationRun<String,String>.load(JSONArtifact.encode(result))
    #expect(reopened.specificationSHA256 == result.specificationSHA256)
    #expect(reopened.summaries == result.summaries)
}
@Test func invalidMetricValuesBecomeErrorsAndDoNotCountAsFailures() async throws {
    let subject = EvaluationSubject<String,String>(identity:identity) { $0 }
    let invalid = Evaluator<String,String>(definition:MetricDefinition(id:"invalid",direction:.lowerIsBetter)) { _,_ in .score(.nan) }
    let thrown = Evaluator<String,String>(definition:MetricDefinition(id:"thrown",direction:.informational)) { _,_ in throw KodaError.invalid("scorer failed") }
    let result = try await EvaluationRunner.run(suite:textSuite(),subject:subject,evaluators:[invalid,thrown])
    for summary in result.summaries {
        #expect(summary.eligibleCount == 0 && summary.errorCount == 2 && summary.failCount == 0)
        #expect(summary.value == nil && summary.mean == nil)
    }
    try result.validate()
}
@Test func evaluationCancellationPropagatesAndPublishesNothing() async throws {
    let subject = EvaluationSubject<String,String>(identity:identity) { _ in throw CancellationError() }
    await #expect(throws: CancellationError.self) { try await EvaluationRunner.run(suite:textSuite(),subject:subject,evaluators:[TextMetrics.exactMatch(reference:{$0})]) }
    let good = EvaluationSubject<String,String>(identity:identity) { $0 }
    let metric = Evaluator<String,String>(definition:MetricDefinition(id:"cancel",direction:.informational)) { _,_ in throw CancellationError() }
    await #expect(throws: CancellationError.self) { try await EvaluationRunner.run(suite:textSuite(),subject:good,evaluators:[metric]) }
}
@Test func weightedNLLAndPerplexityUseTokenDenominators() async throws {
    func output(_ p: Double, count: Int) throws -> ConditionalLikelihood {
        let distribution = try CategoricalDistribution(logits:[log(p),log(1-p)])
        let tokens = try (0..<count).map { _ in try TokenComparison(targetID:0,baseline:distribution,candidate:distribution) }
        return try ConditionalLikelihood(prefixTokenIDs:[1],scores:ContinuationScores(tokens:tokens))
    }
    let a = try output(0.5,count:1), b = try output(0.25,count:3)
    let cases = [EvaluationCase(id:"a",prefix:"A",continuation:" a"),EvaluationCase(id:"b",prefix:"A",continuation:" b")]
    let suite = ContinuationSuite(id:"conditional",cases:cases)
    try suite.validate() // Alternative continuations may share a prefix.
    let subject = EvaluationSubject<EvaluationCase,ConditionalLikelihood>(identity:identity) { $0.id == "a" ? a : b }
    let result = try await EvaluationRunner.run(suite:suite.evaluationSuite,subject:subject,evaluators:ContinuationMetrics.standard())
    let metrics = Dictionary(uniqueKeysWithValues:result.summaries.map { ($0.definition.id,$0.value!) })
    let corpus = try ContinuationCorpus([a.scores,b.scores])
    #expect(abs(metrics["caseMeanNLL"]!-corpus.candidateCaseMeanNLL)<1e-12)
    #expect(abs(metrics["tokenMeanNLL"]!-corpus.candidateTokenMeanNLL)<1e-12)
    #expect(abs(metrics["perplexity"]!-corpus.candidatePerplexity!)<1e-12)
    #expect(metrics["tokenAccuracy"] == corpus.candidateTokenAccuracy)
    #expect(metrics["greedyMatch"] == corpus.candidateGreedyAccuracy)
    #expect(abs(metrics["perplexity"]!-3)>0.1)
}
@Test func specFingerprintsBindParametersSubjectAndSamplesAndArtifactsValidate() async throws {
    let subject = EvaluationSubject<String,String>(identity:identity) { $0 }
    let exact = TextMetrics.exactMatch { (s: String) in s }
    let original = try await EvaluationRunner.run(suite:textSuite(),subject:subject,evaluators:[exact])
    let repeatRun = try await EvaluationRunner.run(suite:textSuite(),subject:subject,evaluators:[exact])
    #expect(original.specificationSHA256 == repeatRun.specificationSHA256)
    let changedInput = try await EvaluationRunner.run(suite:textSuite(["alpha ","beta"]),subject:subject,evaluators:[exact])
    #expect(original.specificationSHA256 != changedInput.specificationSHA256)
    let changedSubject = EvaluationSubject<String,String>(identity:SubjectIdentity(id:identity.id,revision:"2")) { $0 }
    let changed = try await EvaluationRunner.run(suite:textSuite(),subject:changedSubject,evaluators:[exact])
    #expect(original.specificationSHA256 != changed.specificationSHA256)
    let revised = exact.withDefinition(MetricDefinition(id:"exactMatch",version:"2",direction:.higherIsBetter,parameters:["referencePolicy":"declared-v2"]))
    let changedMetric = try await EvaluationRunner.run(suite:textSuite(),subject:subject,evaluators:[revised])
    #expect(original.specificationSHA256 != changedMetric.specificationSHA256)
    let file = FileManager.default.temporaryDirectory.appendingPathComponent("koda-evaluation-\(UUID().uuidString).json")
    defer { try? FileManager.default.removeItem(at:file) }
    try original.writeNew(to:file)
    #expect(throws: KodaError.self) { try original.writeNew(to:file) }
    var raw = try JSONSerialization.jsonObject(with:JSONArtifact.encode(original)) as! [String:Any]
    var summaries = raw["summaries"] as! [[String:Any]]; summaries[0]["value"] = 0.125; raw["summaries"] = summaries
    #expect(throws: KodaError.self) { try EvaluationRun<String,String>.load(JSONSerialization.data(withJSONObject:raw)) }
    let duplicate = EvaluationSuite(id:"dupe",samples:[EvaluationSample(id:"same",input:"a"),EvaluationSample(id:"same",input:"b")])
    #expect(throws: KodaError.self) { try duplicate.validate() }
}
@Test func genericExactMatchAndOutputCompositionHaveDeclaredSemantics() async throws {
    let composed = "é", decomposed = "e\u{301}"
    #expect(composed == decomposed)
    let suite = textSuite([composed,"trailing "])
    let subject = EvaluationSubject<String,[String]>(identity:identity) { input in [input == composed ? decomposed : "trailing"] }
    let exact = TextMetrics.exactMatch { (s: String) in s }.mapOutput { (values: [String]) in values[0] }
    let result = try await EvaluationRunner.run(suite:suite,subject:subject,evaluators:[exact])
    #expect(result.summaries[0].failCount == 2)
    #expect(result.hasErrors == false)
}
@Test func aggregationOverflowRetainsLogMetricAndSuiteLoaderRejectsUnknownFields() throws {
    let summary = try MetricSummary(definition:MetricDefinition(id:"ppl",direction:.lowerIsBetter,aggregation:.perplexity),observations:[.score(10000,weight:2)])
    #expect(summary.mean == 10000 && summary.value == nil && summary.aggregationError != nil)
    let overflow = try MetricSummary(definition:MetricDefinition(id:"weighted",direction:.informational,aggregation:.weightedMean),observations:[.score(1,weight:1e308),.score(1,weight:1e308)])
    #expect(overflow.totalWeight == nil && overflow.value == nil && overflow.aggregationError != nil)
    let suite = ContinuationSuite(id:"fixture",cases:[EvaluationCase(id:"a",prefix:"A",continuation:" a")])
    #expect(try ContinuationSuite.load(JSONArtifact.encode(suite)) == suite)
    var raw = try JSONSerialization.jsonObject(with:JSONArtifact.encode(suite)) as! [String:Any]
    raw["maximumStrength"] = 1
    #expect(throws: KodaError.self) { try ContinuationSuite.load(JSONSerialization.data(withJSONObject:raw)) }
}
