import Foundation
import KodaCore

/// Normalized categorical distribution. Caching baseline probabilities avoids repeated
/// exponentiation when many candidates are compared against the same original model.
public struct CategoricalDistribution: Sendable {
    public let logProbabilities: [Double]
    public let probabilities: [Double]
    public let topIndex: Int
    public init(logits: [Double]) throws {
        logProbabilities = try Numerics.logSoftmax(logits)
        probabilities = logProbabilities.map(exp)
        topIndex = logits.indices.max { logits[$0] < logits[$1] }!
    }
    public func negativeLogLikelihood(of target: Int) throws -> Double {
        try require(logProbabilities.indices.contains(target),"Target outside vocabulary")
        return -logProbabilities[target]
    }
    public func forwardKL(to candidate: Self) throws -> Double {
        try require(probabilities.count == candidate.probabilities.count,"Vocabulary mismatch")
        var value = 0.0
        for i in probabilities.indices {
            value += probabilities[i] * (logProbabilities[i]-candidate.logProbabilities[i])
        }
        try require(value.isFinite,"KL overflow")
        return max(0,value)
    }
}
