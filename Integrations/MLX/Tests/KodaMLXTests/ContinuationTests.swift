import Foundation
import Testing
import Koda
import MLX
@testable import KodaMLX

@Test func nativeRowsAlignWithGoldTargetsAndExcludePrefixPositions() throws {
    let plan = try TeacherForcingPlan(prefix:[0,1],full:[0,1,0,1],mode:.fullContinuation,maximumPrefix:8,maximumContinuation:4)
    let values = [Float(9),-9,Float(log(0.4)),Float(log(0.6)),Float(log(0.75)),Float(log(0.25))]
    let tensor = MLXArray(values,[1,3,2])
    let rows = try selectedLogitRows(tensor,inputLength:plan.inputIDs.count,positions:plan.positions)
    let comparisons = try zip(plan.targetIDs,rows).map { target,logits in
        let p = try CategoricalDistribution(logits:logits)
        return try TokenComparison(targetID:target,baseline:p,candidate:p)
    }
    let result = try ContinuationScores(tokens:comparisons)
    #expect(abs(result.baselineTotalNLL + log(0.1)) < 1e-6)
    #expect(rows.count == 2)
    #expect(throws: KodaError.self) { try selectedLogitRows(tensor,inputLength:3,positions:[-1]) }
    #expect(throws: KodaError.self) { try selectedLogitRows(MLXArray(values,[3,2]),inputLength:3,positions:[1]) }
}
@Test func nativeReplayCannotHideErrorsInLaterContinuationTokens() throws {
    func record(_ second: [Double]) throws -> NativeRecord {
        let p = try CategoricalDistribution(logits:[log(0.6),log(0.4)])
        let q = try CategoricalDistribution(logits:second.map(log))
        let sequence = try ContinuationScores(tokens:[TokenComparison(targetID:0,baseline:p,candidate:p),TokenComparison(targetID:1,baseline:p,candidate:q)])
        return NativeRecord(id:"case",prefixTokens:[9],expectedNextToken:0,baselineNLL:sequence.baselineMeanNLL,candidateNLL:sequence.candidateMeanNLL,forwardKL:sequence.meanForwardKL,baselineTopToken:0,candidateTopToken:0,continuation:sequence)
    }
    let a = try record([0.3,0.7]), b = try record([0.2,0.8])
    #expect(try recordedMetricError(actual:[a],recorded:[a]) == 0)
    #expect(try recordedMetricError(actual:[a],recorded:[b]) > 0.1)
    let reload = try candidateReloadError(actual:[a],expected:[b])
    #expect(reload.0 > 0.1)
    #expect(qualityRows([a])[0].candidateCorrect)
    #expect(qualityRows([a])[0].baselineCorrect == false)
}

@Test func tokenReplayDetectsCancellationHiddenByIdenticalAverages() throws {
    func record(_ probabilities: [Double]) throws -> NativeRecord {
        let base = try CategoricalDistribution(logits:[0,0])
        let tokens = try probabilities.map { value in
            try TokenComparison(targetID:0,baseline:base,candidate:CategoricalDistribution(logits:[log(value),log(1-value)]))
        }
        let summary = try ContinuationScores(tokens:tokens)
        return NativeRecord(id:"swapped",prefixTokens:[9],expectedNextToken:0,baselineNLL:summary.baselineMeanNLL,candidateNLL:summary.candidateMeanNLL,forwardKL:summary.meanForwardKL,baselineTopToken:0,candidateTopToken:0,continuation:summary)
    }
    let a = try record([0.8,0.6]), b = try record([0.6,0.8])
    #expect(a.candidateNLL == b.candidateNLL && a.forwardKL == b.forwardKL)
    #expect(try recordedMetricError(actual:[a],recorded:[b]) > 0.2)
    #expect(try candidateReloadError(actual:[a],expected:[b]).0 > 0.2)
}
