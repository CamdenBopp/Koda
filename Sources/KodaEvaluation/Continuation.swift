import Foundation
import KodaCore
import KodaNumerics

public enum ContinuationScoring: String, Codable, Sendable {
    case firstToken
    case fullContinuation
}

public struct ScoringSettings: Codable, Equatable, Sendable {
    public let mode: ContinuationScoring
    public let maximumPrefixTokens: Int
    public let maximumContinuationTokens: Int
    public init(mode: ContinuationScoring = .fullContinuation, maximumPrefixTokens: Int = 64, maximumContinuationTokens: Int = 32) {
        self.mode = mode; self.maximumPrefixTokens = maximumPrefixTokens; self.maximumContinuationTokens = maximumContinuationTokens
    }
    public func validate() throws {
        try require((1...256).contains(maximumPrefixTokens) && (1...128).contains(maximumContinuationTokens),"Invalid scoring token bounds")
    }
}

/// Unpadded, gold-prefix teacher forcing: target i is scored at prefix.count-1+i.
/// The final target is not fed back as an input, and no target is silently truncated.
public struct TeacherForcingPlan: Sendable, Equatable {
    public let inputIDs: [Int]
    public let targetIDs: [Int]
    public let positions: [Int]
    public init(prefix: [Int], full: [Int], mode: ContinuationScoring, maximumPrefix: Int, maximumContinuation: Int) throws {
        try require(maximumPrefix > 0 && maximumContinuation > 0 && !prefix.isEmpty && prefix.count <= maximumPrefix,"Prefix outside teacher-forcing bound")
        try require(prefix.allSatisfy { $0 >= 0 } && full.allSatisfy { $0 >= 0 },"Negative token ID")
        try require(full.count > prefix.count && Array(full.prefix(prefix.count)) == prefix,"Continuation changes tokenization boundary or has no tokens")
        let continuation = Array(full.dropFirst(prefix.count))
        if mode == .fullContinuation {
            try require(continuation.count <= maximumContinuation,"Continuation exceeds token bound; truncation is not permitted")
            targetIDs = continuation
            inputIDs = Array(full.dropLast())
        } else {
            targetIDs = [continuation[0]]
            inputIDs = prefix
        }
        positions = targetIDs.indices.map { prefix.count-1+$0 }
    }
}

public struct TokenComparison: Codable, Equatable, Sendable {
    public let targetID: Int
    public let baselineNLL: Double
    public let candidateNLL: Double
    public let forwardKL: Double
    public let baselineTopToken: Int
    public let candidateTopToken: Int
    public init(targetID: Int, baseline: CategoricalDistribution, candidate: CategoricalDistribution) throws {
        self.targetID = targetID
        baselineNLL = try baseline.negativeLogLikelihood(of:targetID)
        candidateNLL = try candidate.negativeLogLikelihood(of:targetID)
        forwardKL = try baseline.forwardKL(to:candidate)
        baselineTopToken = baseline.topIndex; candidateTopToken = candidate.topIndex
    }
    public init(targetID: Int, baselineNLL: Double, candidateNLL: Double, forwardKL: Double, baselineTopToken: Int, candidateTopToken: Int) throws {
        self.targetID = targetID; self.baselineNLL = baselineNLL; self.candidateNLL = candidateNLL
        self.forwardKL = forwardKL; self.baselineTopToken = baselineTopToken; self.candidateTopToken = candidateTopToken
        try validate()
    }
    public func validate() throws {
        try require(targetID >= 0 && baselineTopToken >= 0 && candidateTopToken >= 0 && [baselineNLL,candidateNLL,forwardKL].allSatisfy { $0.isFinite && $0 >= 0 },"Invalid token comparison")
    }
}
public struct ContinuationScores: Codable, Equatable, Sendable {
    public let tokens: [TokenComparison]
    public let tokenCount: Int
    public let baselineTotalNLL: Double
    public let candidateTotalNLL: Double
    public let baselineMeanNLL: Double
    public let candidateMeanNLL: Double
    public let meanForwardKL: Double
    public let baselineGreedyMatch: Bool
    public let candidateGreedyMatch: Bool
    public init(tokens: [TokenComparison]) throws {
        try require(!tokens.isEmpty,"Empty continuation scores")
        for token in tokens { try token.validate() }
        self.tokens = tokens; tokenCount = tokens.count
        baselineTotalNLL = tokens.reduce(0) { $0+$1.baselineNLL }
        candidateTotalNLL = tokens.reduce(0) { $0+$1.candidateNLL }
        baselineMeanNLL = baselineTotalNLL/Double(tokens.count)
        candidateMeanNLL = candidateTotalNLL/Double(tokens.count)
        meanForwardKL = tokens.reduce(0) { $0+$1.forwardKL }/Double(tokens.count)
        baselineGreedyMatch = tokens.allSatisfy { $0.baselineTopToken == $0.targetID }
        candidateGreedyMatch = tokens.allSatisfy { $0.candidateTopToken == $0.targetID }
        try require([baselineTotalNLL,candidateTotalNLL,meanForwardKL].allSatisfy(\.isFinite),"Continuation metric overflow")
    }
    public func validate() throws {
        try require(self == ContinuationScores(tokens:tokens),"Continuation summary disagrees with token-level evidence")
    }
}

/// Token-weighted corpus statistics. Optimization separately uses an equal-case mean
/// of each case's token-mean NLL/KL; those are intentionally distinct aggregations.
public struct ContinuationCorpus: Codable, Equatable, Sendable {
    public let caseCount: Int
    public let tokenCount: Int
    public let baselineTotalNLL: Double
    public let candidateTotalNLL: Double
    public let baselineTokenMeanNLL: Double
    public let candidateTokenMeanNLL: Double
    public let baselineCaseMeanNLL: Double
    public let candidateCaseMeanNLL: Double
    public let caseMeanForwardKL: Double
    public let tokenMeanForwardKL: Double
    public let baselineGreedyAccuracy: Double
    public let candidateGreedyAccuracy: Double
    public let baselineTokenAccuracy: Double
    public let candidateTokenAccuracy: Double
    public let baselinePerplexity: Double?
    public let candidatePerplexity: Double?
    public init(_ cases: [ContinuationScores]) throws {
        try require(!cases.isEmpty,"Empty continuation corpus")
        for item in cases { try item.validate() }
        caseCount = cases.count
        var count = 0
        for item in cases {
            let (sum,overflow) = count.addingReportingOverflow(item.tokenCount)
            try require(!overflow,"Corpus token count overflow"); count = sum
        }
        tokenCount = count
        baselineTotalNLL = cases.reduce(0) { $0+$1.baselineTotalNLL }
        candidateTotalNLL = cases.reduce(0) { $0+$1.candidateTotalNLL }
        try require(baselineTotalNLL.isFinite && candidateTotalNLL.isFinite,"Corpus likelihood overflow")
        baselineTokenMeanNLL = baselineTotalNLL/Double(count)
        candidateTokenMeanNLL = candidateTotalNLL/Double(count)
        baselineCaseMeanNLL = cases.reduce(0) { $0+$1.baselineMeanNLL }/Double(cases.count)
        candidateCaseMeanNLL = cases.reduce(0) { $0+$1.candidateMeanNLL }/Double(cases.count)
        caseMeanForwardKL = cases.reduce(0) { $0+$1.meanForwardKL }/Double(cases.count)
        tokenMeanForwardKL = cases.reduce(0) { $0+$1.tokens.reduce(0) { $0+$1.forwardKL } }/Double(count)
        baselineGreedyAccuracy = Double(cases.filter(\.baselineGreedyMatch).count)/Double(cases.count)
        candidateGreedyAccuracy = Double(cases.filter(\.candidateGreedyMatch).count)/Double(cases.count)
        baselineTokenAccuracy = Double(cases.reduce(0) { $0+$1.tokens.filter { $0.targetID == $0.baselineTopToken }.count })/Double(count)
        candidateTokenAccuracy = Double(cases.reduce(0) { $0+$1.tokens.filter { $0.targetID == $0.candidateTopToken }.count })/Double(count)
        try require([caseMeanForwardKL,tokenMeanForwardKL].allSatisfy(\.isFinite),"Corpus divergence overflow")
        let base = exp(baselineTokenMeanNLL), candidate = exp(candidateTokenMeanNLL)
        baselinePerplexity = base.isFinite ? base : nil
        candidatePerplexity = candidate.isFinite ? candidate : nil
    }
}
