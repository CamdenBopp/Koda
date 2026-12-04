import Foundation
import Evaluations
import KodaEvaluation
import KodaCore

struct FrozenScore: Codable, Sendable { let nll: Double; let correct: Bool }
struct FrozenSample: SampleProtocol {
    let input: String
    let expected: FrozenScore? = nil
}
let frozenNLL = Metric("negativeLogLikelihood"), frozenCorrect = Metric("correct")
struct FrozenEvaluation: Evaluations.Evaluation {
    let dataset: ArrayLoader<FrozenSample>
    let outputs: [String:FrozenScore]
    init(_ values: [FrozenScore]) {
        let ids = values.indices.map(String.init)
        dataset = ArrayLoader(samples:ids.map { FrozenSample(input:$0) })
        outputs = Dictionary(uniqueKeysWithValues:zip(ids,values))
    }
    func subject(from sample: FrozenSample) async throws -> ModelSubject<FrozenScore> { ModelSubject(value:outputs[sample.input]!) }
    var evaluators: Evaluators {
        Evaluations.Evaluator { _,subject in frozenNLL.scoring(subject.value.nll) }
        Evaluations.Evaluator { _,subject in subject.value.correct ? frozenCorrect.passing():frozenCorrect.failing() }
    }
    func aggregateMetrics(using aggregator: inout MetricsAggregator) { aggregator.computeMean(of:frozenNLL); aggregator.computeMean(of:frozenCorrect) }
}
private struct NativeEnvelope: Decodable { let evaluation: EvaluationRun<EvaluationCase,ConditionalLikelihood>; let corpus: ContinuationCorpus }
struct FrozenMetricComparison: Codable {
    let comparisonScope: String
    let sourceSpecificationSHA256: String
    let caseCount: Int
    let tokenCount: Int
    let appleCaseMeanNLL: Double
    let kodaCaseMeanNLL: Double
    let appleTokenMeanNLL: Double
    let kodaTokenMeanNLL: Double
    let applePerplexity: Double?
    let kodaPerplexity: Double?
    let appleSequenceAccuracy: Double
    let kodaSequenceAccuracy: Double
    let appleTokenAccuracy: Double
    let kodaTokenAccuracy: Double
    let matched: Bool
}
func compareFrozenNativeSuite(file: URL, directory: URL) async throws {
    let data = try JSONArtifact.readData(from:file,maximumBytes:80*1024*1024)
    let native = try JSONDecoder().decode(NativeEnvelope.self,from:data); try native.evaluation.validate()
    let scores = try native.evaluation.results.map { row -> ContinuationScores in
        guard let output = row.output else { throw CocoaError(.coderInvalidValue) }; try output.scores.validate(); return output.scores
    }
    let corpus = try ContinuationCorpus(scores)
    try require(corpus == native.corpus,"Frozen native corpus mismatch")
    let caseResult = try await FrozenEvaluation(scores.map { FrozenScore(nll:$0.candidateMeanNLL,correct:$0.candidateGreedyMatch) }).run()
    let tokens = scores.flatMap(\.tokens)
    let tokenResult = try await FrozenEvaluation(tokens.map { FrozenScore(nll:$0.candidateNLL,correct:$0.candidateTopToken == $0.targetID) }).run()
    let caseNLL = caseResult.aggregateValue(.mean(of:frozenNLL)), tokenNLL = tokenResult.aggregateValue(.mean(of:frozenNLL))
    let sequenceAccuracy = caseResult.aggregateValue(.mean(of:frozenCorrect)), tokenAccuracy = tokenResult.aggregateValue(.mean(of:frozenCorrect))
    let ppl = exp(tokenNLL)
    let matched = abs(caseNLL-corpus.candidateCaseMeanNLL)<1e-12 && abs(tokenNLL-corpus.candidateTokenMeanNLL)<1e-12 && abs(sequenceAccuracy-corpus.candidateGreedyAccuracy)<1e-12 && abs(tokenAccuracy-corpus.candidateTokenAccuracy)<1e-12
    let result = FrozenMetricComparison(comparisonScope:"metric engines on identical frozen native inference outputs; no independent Apple inference or throughput comparison",sourceSpecificationSHA256:native.evaluation.specificationSHA256,caseCount:corpus.caseCount,tokenCount:corpus.tokenCount,appleCaseMeanNLL:caseNLL,kodaCaseMeanNLL:corpus.candidateCaseMeanNLL,appleTokenMeanNLL:tokenNLL,kodaTokenMeanNLL:corpus.candidateTokenMeanNLL,applePerplexity:ppl.isFinite ? ppl:nil,kodaPerplexity:corpus.candidatePerplexity,appleSequenceAccuracy:sequenceAccuracy,kodaSequenceAccuracy:corpus.candidateGreedyAccuracy,appleTokenAccuracy:tokenAccuracy,kodaTokenAccuracy:corpus.candidateTokenAccuracy,matched:matched)
    try require(matched,"Apple and Koda frozen-model metrics differ")
    try FileManager.default.createDirectory(at:directory,withIntermediateDirectories:false)
    try JSONArtifact.write(result,to:directory.appendingPathComponent("comparison.json"))
    try caseResult.jsonData().write(to:directory.appendingPathComponent("apple-cases.json"))
    try tokenResult.jsonData().write(to:directory.appendingPathComponent("apple-tokens.json"))
    print("Frozen model metrics: \(corpus.caseCount) cases / \(corpus.tokenCount) tokens matched")
}
