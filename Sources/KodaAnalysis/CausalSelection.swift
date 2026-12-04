import Foundation
import KodaCore

public enum CausalNumericPolicy: String, Codable, Sendable { case rowwiseFloat32, batchedFloat32 }

/// Limits are declared before execution and evaluated only on discovery evidence.
public struct CausalSelectionPolicy: Codable, Equatable, Sendable {
    public let minimumDiscoveryMeanNLLGain: Double?
    public let maximumPreservationNLLIncrease: Double?
    public let maximumPreservationForwardKL: Double?
    public init(minimumDiscoveryMeanNLLGain: Double? = nil, maximumPreservationNLLIncrease: Double? = nil, maximumPreservationForwardKL: Double? = nil) {
        self.minimumDiscoveryMeanNLLGain = minimumDiscoveryMeanNLLGain
        self.maximumPreservationNLLIncrease = maximumPreservationNLLIncrease
        self.maximumPreservationForwardKL = maximumPreservationForwardKL
    }
    public func validate() throws {
        let values = [minimumDiscoveryMeanNLLGain,maximumPreservationNLLIncrease,maximumPreservationForwardKL].compactMap { $0 }
        try require(!values.isEmpty && values.allSatisfy(\.isFinite),"Selection policy requires finite declared limits")
        try require([maximumPreservationNLLIncrease,maximumPreservationForwardKL].compactMap { $0 }.allSatisfy { $0 >= 0 },"Preservation limits must be nonnegative")
    }
}
public struct CausalSelectionEvidence: Codable, Equatable, Sendable {
    public let siteID: String
    public let discoveryMeanNLLGain: Double
    /// Maximum over every donor/probe case in discovery; never an average of probes.
    public let maximumPreservationNLLIncrease: Double
    public let maximumPreservationForwardKL: Double
    public init(siteID: String, discoveryMeanNLLGain: Double, maximumPreservationNLLIncrease: Double, maximumPreservationForwardKL: Double) {
        self.siteID = siteID; self.discoveryMeanNLLGain = discoveryMeanNLLGain
        self.maximumPreservationNLLIncrease = maximumPreservationNLLIncrease; self.maximumPreservationForwardKL = maximumPreservationForwardKL
    }
    public func validate() throws {
        try require(!siteID.isEmpty && siteID.utf8.count <= 128 && [discoveryMeanNLLGain,maximumPreservationNLLIncrease,maximumPreservationForwardKL].allSatisfy(\.isFinite) && maximumPreservationForwardKL >= 0,"Invalid discovery selection evidence")
    }
}
public struct CausalSelectionCheck: Codable, Equatable, Sendable {
    public enum Comparison: String, Codable, Sendable { case atLeast, atMost }
    public let metric: String
    public let observed: Double
    public let bound: Double
    public let comparison: Comparison
    public let passed: Bool
    init(metric: String, observed: Double, bound: Double, comparison: Comparison) {
        self.metric = metric; self.observed = observed; self.bound = bound; self.comparison = comparison
        passed = comparison == .atLeast ? observed >= bound:observed <= bound
    }
}
public struct CausalCandidateDecision: Codable, Equatable, Sendable {
    public let evidence: CausalSelectionEvidence
    public let checks: [CausalSelectionCheck]
    public let feasible: Bool
    init(evidence: CausalSelectionEvidence, checks: [CausalSelectionCheck]) {
        self.evidence = evidence; self.checks = checks; feasible = checks.allSatisfy(\.passed)
    }
}
public struct CausalSelectionDecision: Codable, Equatable, Sendable {
    public enum Status: String, Codable, Sendable { case selected, noFeasibleSite }
    public let status: Status
    public let selectedSiteID: String?
    public let candidates: [CausalCandidateDecision]
    public static func decide(evidence: [CausalSelectionEvidence], policy: CausalSelectionPolicy?) throws -> Self {
        try policy?.validate()
        try require((1...32).contains(evidence.count) && Set(evidence.map(\.siteID)).count == evidence.count,"Selection requires unique declared sites")
        let decisions = try evidence.map { value -> CausalCandidateDecision in
            try value.validate(); var checks = [CausalSelectionCheck]()
            if let bound = policy?.minimumDiscoveryMeanNLLGain { checks.append(CausalSelectionCheck(metric:"discoveryMeanNLLGain",observed:value.discoveryMeanNLLGain,bound:bound,comparison:.atLeast)) }
            if let bound = policy?.maximumPreservationNLLIncrease { checks.append(CausalSelectionCheck(metric:"maximumPreservationNLLIncrease",observed:value.maximumPreservationNLLIncrease,bound:bound,comparison:.atMost)) }
            if let bound = policy?.maximumPreservationForwardKL { checks.append(CausalSelectionCheck(metric:"maximumPreservationForwardKL",observed:value.maximumPreservationForwardKL,bound:bound,comparison:.atMost)) }
            return CausalCandidateDecision(evidence:value,checks:checks)
        }
        // Strict > keeps the first declared site when feasible gains tie.
        var best: CausalCandidateDecision?
        for decision in decisions where decision.feasible {
            if best == nil || decision.evidence.discoveryMeanNLLGain > best!.evidence.discoveryMeanNLLGain { best = decision }
        }
        return Self(status:best == nil ? .noFeasibleSite:.selected,selectedSiteID:best?.evidence.siteID,candidates:decisions)
    }
}
