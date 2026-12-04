import Foundation
import Testing
import Koda

@Test func teacherForcingIncludesEveryTargetExactlyOnce() throws {
    let plan = try TeacherForcingPlan(prefix:[7,8],full:[7,8,2,3,4],mode:.fullContinuation,maximumPrefix:4,maximumContinuation:3)
    #expect(plan.inputIDs == [7,8,2,3])
    #expect(plan.targetIDs == [2,3,4])
    #expect(plan.positions == [1,2,3])
    let first = try TeacherForcingPlan(prefix:[7,8],full:[7,8,2,3,4],mode:.firstToken,maximumPrefix:4,maximumContinuation:1)
    #expect(first.inputIDs == [7,8] && first.targetIDs == [2] && first.positions == [1])
}
@Test func teacherForcingRejectsBoundaryChangesAndTruncation() throws {
    #expect(throws: KodaError.self) { try TeacherForcingPlan(prefix:[],full:[1],mode:.fullContinuation,maximumPrefix:2,maximumContinuation:2) }
    #expect(throws: KodaError.self) { try TeacherForcingPlan(prefix:[1],full:[2,3],mode:.fullContinuation,maximumPrefix:2,maximumContinuation:2) }
    #expect(throws: KodaError.self) { try TeacherForcingPlan(prefix:[1],full:[1],mode:.fullContinuation,maximumPrefix:2,maximumContinuation:2) }
    #expect(throws: KodaError.self) { try TeacherForcingPlan(prefix:[1],full:[1,2,3],mode:.fullContinuation,maximumPrefix:2,maximumContinuation:1) }
    #expect(throws: KodaError.self) { try TeacherForcingPlan(prefix:[1],full:[1,-1],mode:.fullContinuation,maximumPrefix:2,maximumContinuation:2) }
}
private func token(_ target: Int, p: [Double], q: [Double]? = nil) throws -> TokenComparison {
    try TokenComparison(targetID:target,baseline:CategoricalDistribution(logits:p.map(log)),candidate:CategoricalDistribution(logits:(q ?? p).map(log)))
}
@Test func fullConditionalLikelihoodUsesProductNotFirstToken() throws {
    let scores = try ContinuationScores(tokens:[token(0,p:[0.4,0.6]),token(1,p:[0.75,0.25])])
    #expect(abs(scores.baselineTotalNLL + log(0.1)) < 1e-12)
    #expect(abs(scores.baselineMeanNLL + log(0.1)/2) < 1e-12)
    #expect(scores.tokenCount == 2 && scores.meanForwardKL == 0)
    try scores.validate()
    let correctFirstOnly = try ContinuationScores(tokens:[token(0,p:[0.6,0.4]),token(1,p:[0.4,0.6],q:[0.8,0.2])])
    #expect(correctFirstOnly.baselineGreedyMatch && !correctFirstOnly.candidateGreedyMatch)
    #expect(correctFirstOnly.tokens[0].candidateTopToken == correctFirstOnly.tokens[0].targetID)
}
@Test func corpusPerplexityWeightsTokensAndRejectsFalseSummaries() throws {
    let a = try ContinuationScores(tokens:[token(0,p:[0.5,0.5])])
    let b = try ContinuationScores(tokens:[token(0,p:[0.25,0.75]),token(0,p:[0.25,0.75]),token(0,p:[0.25,0.75])])
    let corpus = try ContinuationCorpus([a,b])
    #expect(corpus.tokenCount == 4 && corpus.caseCount == 2)
    #expect(corpus.baselineGreedyAccuracy == 0.5 && corpus.baselineTokenAccuracy == 0.25)
    #expect(abs(corpus.baselineCaseMeanNLL-corpus.baselineTokenMeanNLL) > 0.1)
    #expect(abs(corpus.baselineTokenMeanNLL - (-log(0.5)-3*log(0.25))/4) < 1e-12)
    #expect(abs(corpus.baselinePerplexity! - exp(corpus.baselineTokenMeanNLL)) < 1e-12)
    #expect(abs(corpus.baselinePerplexity! - 3) > 0.1) // Mean case perplexity would be 3.
    var json = try JSONSerialization.jsonObject(with:JSONArtifact.encode(a)) as! [String:Any]
    json["baselineTotalNLL"] = 0
    let corrupt = try JSONDecoder().decode(ContinuationScores.self,from:JSONSerialization.data(withJSONObject:json))
    #expect(throws: KodaError.self) { try corrupt.validate() }
}
@Test func legacyScoringConfigurationKeepsCanonicalFingerprintShape() throws {
    var json = try JSONSerialization.jsonObject(with:JSONArtifact.encode(ExperimentConfiguration.smoke)) as! [String:Any]
    json.removeValue(forKey:"scoringMode"); json.removeValue(forKey:"maximumContinuationTokens")
    let legacy = try ExperimentConfiguration.load(JSONSerialization.data(withJSONObject:json))
    #expect(legacy.resolvedScoringMode == .firstToken)
    let encoded = try JSONSerialization.jsonObject(with:JSONArtifact.encode(legacy)) as! [String:Any]
    #expect(encoded["scoringMode"] == nil && encoded["maximumContinuationTokens"] == nil)
    #expect(ExperimentConfiguration.smoke.resolvedScoringMode == .fullContinuation)
    let invalid = ExperimentConfiguration(dataset:ExperimentConfiguration.smoke.dataset,maximumContinuationTokens:0)
    #expect(throws: KodaError.self) { try invalid.validate() }
}

@Test func perplexityOverflowKeepsLogMetricAndDivergenceOverflowFails() throws {
    let tiny = try CategoricalDistribution(logits:[0,-10000])
    let item = try ContinuationScores(tokens:[TokenComparison(targetID:1,baseline:tiny,candidate:tiny)])
    let corpus = try ContinuationCorpus([item])
    #expect(corpus.baselineTokenMeanNLL == 10000)
    #expect(corpus.baselinePerplexity == nil)
    let base = try CategoricalDistribution(logits:[0,0]), candidate = try CategoricalDistribution(logits:[0,-1e308])
    let divergent = try ContinuationScores(tokens:[TokenComparison(targetID:0,baseline:base,candidate:candidate)])
    #expect(throws: KodaError.self) { try ContinuationCorpus([divergent,divergent,divergent,divergent]) }
}
