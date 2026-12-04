import Foundation
import KodaCore
import KodaNumerics

public enum SearchDomain: Codable, Equatable, Sendable {
    case continuous(lower: Double, upper: Double)
    case categorical([String])
    public func validate() throws {
        switch self {
        case let .continuous(a,b):
            try require(a.isFinite && b.isFinite && a < b && (b-a).isFinite && (b-a) > Double.leastNormalMagnitude, "Invalid continuous domain")
        case .categorical(let labels):
            try require(!labels.isEmpty && labels.count == Set(labels).count && labels.allSatisfy { !$0.isEmpty }, "Invalid categories")
        }
    }
    public func contains(_ value: SearchValue) -> Bool {
        switch (self, value) {
        case let (.continuous(a,b), .number(x)): return x.isFinite && x >= a && x < b
        case let (.categorical(labels), .category(label)): return labels.contains(label)
        default: return false
        }
    }
}
public enum SearchValue: Codable, Equatable, Sendable { case number(Double), category(String) }
public struct Trial: Codable, Equatable, Sendable {
    public enum Status: String, Codable, Sendable { case running, complete, failed, cancelled }
    public let id: Int
    public let value: SearchValue
    public fileprivate(set) var status: Status
    public fileprivate(set) var objective: Double?
    public fileprivate(set) var reason: String?
}

/// Sequential, univariate minimization. Half-open continuous bounds; finite objectives only.
public struct Sampler: Codable, Sendable {
    public let algorithmVersion: String
    public let domain: SearchDomain
    public let startup: Int
    public let candidates: Int
    public let goodFraction: Double
    public private(set) var random: SeededRandom
    public private(set) var trials: [Trial] = []
    public init(domain: SearchDomain, seed: UInt64, startup: Int = 8, candidates: Int = 24, goodFraction: Double = 0.2) throws {
        self.algorithmVersion = "koda-scalar-tpe-1"
        self.domain = domain; self.startup = startup; self.candidates = candidates; self.goodFraction = goodFraction
        random = SeededRandom(seed: seed)
        try validate()
    }
    private func validate() throws {
        try domain.validate()
        try require(algorithmVersion == "koda-scalar-tpe-1" && startup >= 2 && candidates > 0 && candidates <= 10000 && goodFraction > 0 && goodFraction < 1, "Invalid sampler policy")
        for (i,t) in trials.enumerated() {
            try require(t.id == i && domain.contains(t.value), "Invalid trial journal")
            try require(t.status == .complete ? t.objective?.isFinite == true : t.objective == nil, "Invalid trial objective/state")
        }
        try require(trials.filter { $0.status == .running }.count <= 1, "Multiple pending sequential trials")
    }
    public static func restore(from data: Data) throws -> Self {
        let sampler = try JSONDecoder().decode(Self.self, from: data)
        try sampler.validate()
        return sampler
    }
    public mutating func ask() throws -> Trial {
        try validate()
        try require(!trials.contains { $0.status == .running }, "Finish the pending trial before asking")
        var rng = random
        let completed = trials.filter { $0.status == .complete }.sorted {
            $0.objective! == $1.objective! ? $0.id < $1.id : $0.objective! < $1.objective!
        }
        let suggestion: SearchValue
        if completed.count < startup {
            switch domain {
            case let .continuous(a,b): suggestion = .number(min(a + (b-a) * rng.uniform(), b.nextDown))
            case .categorical(let labels): suggestion = .category(labels[min(Int(rng.uniform()*Double(labels.count)), labels.count-1)])
            }
        } else {
            let split = min(completed.count-1, max(1, Int(ceil(Double(completed.count)*goodFraction))))
            let good = Array(completed.prefix(split)), bad = Array(completed.dropFirst(split))
            switch domain {
            case let .continuous(a,b):
                let l = try GaussianMixture(lower: a, upper: b, observations: good.compactMap { if case .number(let x) = $0.value { x } else { nil } })
                let g = try GaussianMixture(lower: a, upper: b, observations: bad.compactMap { if case .number(let x) = $0.value { x } else { nil } })
                var best = try l.sample(using: &rng)
                var score = try l.logDensity(best) - g.logDensity(best)
                for _ in 1..<candidates {
                    let x = try l.sample(using: &rng), s = try l.logDensity(x) - g.logDensity(x)
                    if s > score { best = x; score = s }
                }
                suggestion = .number(best)
            case .categorical(let labels):
                func probabilities(_ history: [Trial]) -> [Double] {
                    labels.map { label in Double(1 + history.filter { $0.value == .category(label) }.count) / Double(labels.count + history.count) }
                }
                let l = probabilities(good), g = probabilities(bad)
                var best = 0, score = -Double.infinity
                for _ in 0..<candidates {
                    let u = rng.uniform(); var sum = 0.0; var selected = labels.count-1
                    for i in labels.indices { sum += l[i]; if u < sum { selected = i; break } }
                    let s = log(l[selected]) - log(g[selected])
                    if s > score { best = selected; score = s }
                }
                suggestion = .category(labels[best])
            }
        }
        let trial = Trial(id: trials.count, value: suggestion, status: .running)
        random = rng; trials.append(trial)
        return trial
    }
    public mutating func finish(_ id: Int, objective: Double) throws {
        try require(objective.isFinite, "Objective must be finite")
        try terminal(id, status: .complete, objective: objective, reason: nil)
    }
    public mutating func fail(_ id: Int, reason: String, cancelled: Bool = false) throws {
        try terminal(id, status: cancelled ? .cancelled : .failed, objective: nil, reason: reason)
    }
    private mutating func terminal(_ id: Int, status: Trial.Status, objective: Double?, reason: String?) throws {
        try require(trials.indices.contains(id) && trials[id].status == .running, "Trial is not running")
        trials[id].status = status; trials[id].objective = objective; trials[id].reason = reason
    }
}

public struct GaussianMixture: Sendable {
    public let lower: Double, upper: Double, means: [Double], sigmas: [Double]
    private let logNormalizer: Double
    public init(lower: Double, upper: Double, observations: [Double]) throws {
        try SearchDomain.continuous(lower: lower, upper: upper).validate()
        try require(observations.allSatisfy { $0.isFinite && $0 >= lower && $0 < upper }, "Observation out of bounds")
        self.lower = lower; self.upper = upper
        let width = upper-lower
        means = (observations + [lower + width/2]).sorted()
        var widths = [Double]()
        for i in means.indices {
            let left = i > 0 ? means[i]-means[i-1] : 0
            let right = i+1 < means.count ? means[i+1]-means[i] : 0
            let raw = means.count == 1 ? width/2 : max(left,right)
            widths.append(max(width/Double(min(100, means.count+1)), min(width,raw)))
        }
        sigmas = widths
        let mass = zip(means,widths).reduce(0.0) { sum,pair in
            sum + Self.cdf((upper-pair.0)/pair.1) - Self.cdf((lower-pair.0)/pair.1)
        }
        try require(mass > 0 && mass.isFinite, "Unrepresentable density")
        logNormalizer = log(mass)
    }
    private static func cdf(_ x: Double) -> Double { 0.5 * erfc(-x / sqrt(2)) }
    public func logDensity(_ x: Double) throws -> Double {
        guard x >= lower && x < upper else { return -.infinity }
        let terms = zip(means,sigmas).map { mean,sigma in
            let z = (x-mean)/sigma
            return -0.5*z*z - log(sigma) - 0.5*log(2 * .pi)
        }
        let peak = terms.max()!
        try require(peak.isFinite, "Unrepresentable log density")
        return peak + log(terms.reduce(0) { $0 + exp($1-peak) }) - logNormalizer
    }
    public func sample(using rng: inout SeededRandom) throws -> Double {
        for _ in 0..<10000 {
            let index = min(Int(rng.uniform()*Double(means.count)), means.count-1)
            let x = means[index] + sigmas[index]*rng.normal()
            if x >= lower && x < upper { return x }
        }
        throw KodaError.invalid("Density sampler failed to produce an in-bounds candidate")
    }
}
