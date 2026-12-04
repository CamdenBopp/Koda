import Foundation
import Testing
import Koda
import MLX
@testable import KodaMLX

@Test func nativeReductionsMatchDoubleOnOffsetsTiesLargeVocabularyAndKL() throws {
    for values: [Float] in [[0,0,0],[1e8,1e8,1e8],[-1000,0,1000],(0..<151936).map { Float(($0*29)%101)/7-8 }] {
        let reference = try CategoricalDistribution(logits:values.map(Double.init)), array = MLXArray(values)
        for target in [0,values.count-1] {
            let reduced = try reducedTokenComparison(target:target,baseline:array)
            #expect(abs(reduced.baselineNLL-(try reference.negativeLogLikelihood(of:target))) <= 5e-5+5e-6*reduced.baselineNLL)
            #expect(reduced.baselineTopToken == reference.topIndex && reduced.forwardKL == 0)
        }
    }
    for dtype in [DType.float32,.float16,.bfloat16] {
        let input = MLXArray([Float(0),1.001,1.002,-4]).asType(dtype)
        let reference = try CategoricalDistribution(logits:input.asArray(Float.self).map(Double.init))
        let reduced = try reducedTokenComparison(target:2,baseline:input)
        let expected = try reference.negativeLogLikelihood(of:2)
        #expect(reduced.baselineTopToken == reference.topIndex && abs(reduced.baselineNLL-expected)<5e-5)
    }
    let a: [Float] = [0,1,2,-3], b: [Float] = [3,-2,0,1]
    let reference = try CategoricalDistribution(logits:a.map(Double.init)), candidate = try CategoricalDistribution(logits:b.map(Double.init))
    let reduced = try reducedTokenComparison(target:2,baseline:MLXArray(a),candidate:MLXArray(b))
    #expect(abs(reduced.forwardKL-(try reference.forwardKL(to:candidate)))<1e-5)
    #expect(reduced.baselineTopToken == 2 && reduced.candidateTopToken == 0)
    for invalid: Float in [.nan,.infinity,-.infinity] {
        #expect(throws: KodaError.self) { try reducedTokenComparison(target:0,baseline:MLXArray([Float(0),invalid])) }
    }
    #expect(throws: KodaError.self) { try reducedTokenComparison(target:0,baseline:MLXArray([-Float.greatestFiniteMagnitude,Float.greatestFiniteMagnitude])) }
}

@Test func batchedLikelihoodRowsPreserveTargetOrderAcrossChunksAndMatchDoubleKL() throws {
    let vocabulary = 211, count = 37
    let targets = (0..<count).map { ($0*7)%vocabulary }
    let plan = try TeacherForcingPlan(prefix:[1,2],full:[1,2]+targets,mode:.fullContinuation,maximumPrefix:2,maximumContinuation:128)
    var original = [Float](repeating:.nan,count:vocabulary), changed = original
    for row in 0..<count {
        original += (0..<vocabulary).map { Float((row*17+$0*13)%113)/11-3 }
        changed += (0..<vocabulary).map { Float((row*19+$0*3)%101)/13-2 }
    }
    let a = MLXArray(original,[1,count+1,vocabulary]), b = MLXArray(changed,[1,count+1,vocabulary])
    let actual = try scoreLikelihoodRows(b,plan:plan,baseline:a,backend:.mlxBatchedFloat32)
    let reference = try scoreLikelihoodRows(b,plan:plan,baseline:a,backend:.referenceDouble)
    #expect(actual.tokens.map(\.targetID) == targets)
    for (x,y) in zip(actual.tokens,reference.tokens) {
        #expect(x.baselineTopToken == y.baselineTopToken && x.candidateTopToken == y.candidateTopToken)
        #expect(abs(x.candidateNLL-y.candidateNLL)<5e-5 && abs(x.baselineNLL-y.baselineNLL)<5e-5 && abs(x.forwardKL-y.forwardKL)<1e-4)
    }
    #expect(throws: KodaError.self) { try batchedTokenComparisons(targets:[Int](repeating:0,count:17),baseline:MLXArray([Float](repeating:0,count:17),[17,1])) }
    #expect(throws: KodaError.self) { try batchedTokenComparisons(targets:[2],baseline:MLXArray([Float(0),1],[1,2])) }
    #expect(throws: KodaError.self) { try batchedTokenComparisons(targets:[0,0],baseline:MLXArray([Float(0),1,0,.nan],[2,2])) }
}
@Test func batchedReductionsHandleLargeOffsetsWideVocabulariesAndLowPrecisionTies() throws {
    for dtype in [DType.float32,.float16,.bfloat16] {
        let values: [Float] = [0,1.001,1.002,-4, 1,1,1,1, -1000,0,1000,0]
        let matrix = MLXArray(values,[3,4]).asType(dtype)
        let actual = try batchedTokenComparisons(targets:[2,3,0],baseline:matrix)
        let rounded = matrix.asArray(Float.self)
        for row in 0..<3 {
            let distribution = try CategoricalDistribution(logits:rounded[(row*4)..<(row*4+4)].map(Double.init))
            let expected = try distribution.negativeLogLikelihood(of:[2,3,0][row])
            #expect(actual[row].candidateTopToken == distribution.topIndex && abs(actual[row].candidateNLL-expected)<5e-5+5e-6*abs(expected))
        }
    }
    let width = 151936, rows = 3
    let matrix = MLXArray([Float](repeating:1e8,count:width*rows),[rows,width])
    let actual = try batchedTokenComparisons(targets:[0,width-1,width/2],baseline:matrix)
    #expect(actual.allSatisfy { $0.candidateTopToken == 0 && abs($0.candidateNLL-log(Double(width)))<5e-5 })
    let longTargets = (0..<17).map { ($0*7919)%width }
    let longPlan = try TeacherForcingPlan(prefix:[1,2],full:[1,2]+longTargets,mode:.fullContinuation,maximumPrefix:2,maximumContinuation:128)
    let longLogits = MLXArray([Float](repeating:1e8,count:18*width),[1,18,width])
    let acrossWideChunks = try scoreLikelihoodRows(longLogits,plan:longPlan,backend:.mlxBatchedFloat32)
    #expect(acrossWideChunks.tokens.map(\.targetID) == longTargets && acrossWideChunks.tokens.allSatisfy { $0.candidateTopToken == 0 && abs($0.candidateNLL-log(Double(width)))<5e-5 })
    #expect(throws: KodaError.self) { try likelihoodChunkSize(vocabulary:1_000_001) }
    for width in [1,151936,1_000_000] {
        let count = try likelihoodChunkSize(vocabulary:width)
        #expect(count > 0 && count <= 16 && count*width <= 2_097_152)
    }
}
