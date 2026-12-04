import Foundation
import KodaCore

public struct ConfidenceInterval: Codable, Equatable, Sendable {
    public let lower: Double
    public let upper: Double
    public let confidence: Double
    public let method: String
}
public enum Uncertainty {
    /// Fixed two-sided 95% Wilson score interval for independent Bernoulli cases.
    public static func wilson95(successes: Int, total: Int) throws -> ConfidenceInterval {
        try require(total > 0 && successes >= 0 && successes <= total,"Invalid binomial counts")
        let z = 1.959963984540054, n = Double(total), p = Double(successes)/n
        let denominator = 1+z*z/n, center = (p+z*z/(2*n))/denominator
        let radius = z*sqrt(p*(1-p)/n+z*z/(4*n*n))/denominator
        return ConfidenceInterval(lower:successes == 0 ? 0:max(0,center-radius),upper:successes == total ? 1:min(1,center+radius),confidence:0.95,method:"Wilson score; independent cases; z=1.959963984540054")
    }
    /// Paired effects are resampled as complete cases, not independent tokens.
    public static func bootstrapMean95(_ values: [Double], seed: UInt64, repetitions: Int = 2000) throws -> ConfidenceInterval {
        try require(!values.isEmpty && values.count <= 4096 && values.allSatisfy(\.isFinite) && (100...10000).contains(repetitions),"Invalid bootstrap sample/budget")
        var rng = SeededRandom(seed:seed), means = [Double]()
        for _ in 0..<repetitions {
            try Task.checkCancellation()
            var sum = 0.0
            for _ in values { sum += values[Int(rng.uniform()*Double(values.count))] }
            let mean = sum/Double(values.count); try require(mean.isFinite,"Bootstrap mean overflow"); means.append(mean)
        }
        means.sort()
        return ConfidenceInterval(lower:means[Int(Double(repetitions-1)*0.025)],upper:means[Int(Double(repetitions-1)*0.975)],confidence:0.95,method:"paired-case percentile bootstrap; SplitMix64; seed=\(seed); repetitions=\(repetitions); floor quantiles; exploratory after selection")
    }
}
