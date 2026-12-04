import Foundation
import KodaCore

@_exported import KodaEvaluation

public struct TextDataset: Codable, Equatable, Sendable {
    public let extractionPositive: [String]
    public let extractionNegative: [String]
    public let validation: [EvaluationCase]
    public let audit: [EvaluationCase]
    public init(extractionPositive: [String], extractionNegative: [String], validation: [EvaluationCase], audit: [EvaluationCase]) {
        self.extractionPositive = extractionPositive; self.extractionNegative = extractionNegative
        self.validation = validation; self.audit = audit
    }
    public func validate() throws {
        let populations = [extractionPositive, extractionNegative, validation.map(\.prefix), audit.map(\.prefix)]
        try require(populations.allSatisfy { (1...256).contains($0.count) }, "Each dataset split must contain 1...256 cases")
        let prompts = populations.flatMap { $0 }
        try require(prompts.allSatisfy { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && $0.utf8.count <= 16384 }, "Empty or oversized prefix")
        let canonical = prompts.map(Self.canonical)
        try require(Set(canonical).count == canonical.count, "Duplicate/overlapping prefixes across dataset splits")
        let cases = validation + audit
        try require(cases.allSatisfy { !$0.id.isEmpty && $0.id.utf8.count <= 256 && !$0.continuation.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && $0.continuation.utf8.count <= 16384 }, "Invalid evaluation case")
        try require(Set(cases.map(\.id)).count == cases.count, "Duplicate evaluation ID")
    }
    private static func canonical(_ text: String) -> String {
        text.precomposedStringWithCanonicalMapping.lowercased().split(whereSeparator: \.isWhitespace).joined(separator: " ")
    }
}

public struct AcceptancePolicy: Codable, Equatable, Sendable {
    public let maximumMeanKL: Double
    public let maximumMeanNLLRegression: Double
    public let maximumAccuracyDrop: Double
    public let minimumSamplesPerSplit: Int
    public let requireRuntimeEquivalence: Bool
    public let runtimeAbsoluteTolerance: Double
    public init(maximumMeanKL: Double = 0.01, maximumMeanNLLRegression: Double = 0,
                maximumAccuracyDrop: Double = 0, minimumSamplesPerSplit: Int = 1,
                requireRuntimeEquivalence: Bool = false, runtimeAbsoluteTolerance: Double = 1e-4) {
        self.maximumMeanKL = maximumMeanKL; self.maximumMeanNLLRegression = maximumMeanNLLRegression
        self.maximumAccuracyDrop = maximumAccuracyDrop; self.minimumSamplesPerSplit = minimumSamplesPerSplit
        self.requireRuntimeEquivalence = requireRuntimeEquivalence; self.runtimeAbsoluteTolerance = runtimeAbsoluteTolerance
    }
    public func validate() throws {
        try require([maximumMeanKL, maximumMeanNLLRegression, maximumAccuracyDrop, runtimeAbsoluteTolerance].allSatisfy { $0.isFinite && $0 >= 0 }, "Acceptance thresholds must be finite and nonnegative")
        try require(maximumAccuracyDrop <= 1 && (1...256).contains(minimumSamplesPerSplit), "Invalid acceptance sample count or accuracy threshold")
    }
}

public enum CandidateExecution: String, Codable, Sendable {
    case bakedWeights
    case runtimeProjection
}

public struct ExperimentConfiguration: Codable, Equatable, Sendable {
    public let schemaVersion: Int
    public let dataset: TextDataset
    public let maximumPrefixTokens: Int
    public let divergenceWeight: Double
    public let maximumStrength: Double
    public let acceptance: AcceptancePolicy
    /// Missing only in historical configurations; those retain runtime-projection semantics.
    public let candidateExecution: CandidateExecution?
    public let scoringMode: ContinuationScoring?
    public let maximumContinuationTokens: Int?
    public var resolvedScoringMode: ContinuationScoring { scoringMode ?? .firstToken }
    public var scoringSettings: ScoringSettings { ScoringSettings(mode:resolvedScoringMode,maximumPrefixTokens:maximumPrefixTokens,maximumContinuationTokens:resolvedMaximumContinuationTokens) }
    public var resolvedMaximumContinuationTokens: Int { maximumContinuationTokens ?? 32 }
    public var resolvedCandidateExecution: CandidateExecution { candidateExecution ?? .runtimeProjection }
    public init(dataset: TextDataset, maximumPrefixTokens: Int = 64, divergenceWeight: Double = 0.5,
                maximumStrength: Double = 1.5, acceptance: AcceptancePolicy = .init(), candidateExecution: CandidateExecution = .bakedWeights, scoringMode: ContinuationScoring = .fullContinuation, maximumContinuationTokens: Int = 32) {
        schemaVersion = 1; self.dataset = dataset; self.maximumPrefixTokens = maximumPrefixTokens
        self.divergenceWeight = divergenceWeight; self.maximumStrength = maximumStrength; self.acceptance = acceptance
        self.candidateExecution = candidateExecution
        self.scoringMode = scoringMode; self.maximumContinuationTokens = maximumContinuationTokens
    }
    public func validate() throws {
        try require(schemaVersion == 1, "Unsupported configuration schema")
        try dataset.validate(); try acceptance.validate()
        try require((1...128).contains(resolvedMaximumContinuationTokens),"Continuation token bound must be 1...128")
        try require((1...256).contains(maximumPrefixTokens) && divergenceWeight.isFinite && divergenceWeight >= 0 && maximumStrength.isFinite && maximumStrength > 0 && maximumStrength <= 2, "Invalid token, divergence or strength limits")
        try require(dataset.validation.count >= acceptance.minimumSamplesPerSplit && dataset.audit.count >= acceptance.minimumSamplesPerSplit, "Dataset too small for acceptance policy")
    }
    public static func load(_ data: Data) throws -> Self {
        try require(data.count <= 8 * 1024 * 1024, "Configuration exceeds 8 MiB")
        func object(_ raw: Any?, keys: Set<String>) throws -> [String:Any] {
            guard let raw = raw as? [String:Any] else { throw KodaError.invalid("Expected configuration object") }
            try require(Set(raw.keys).isSubset(of: keys), "Unknown configuration fields: \(Set(raw.keys).subtracting(keys).sorted())")
            return raw
        }
        let raw = try object(JSONSerialization.jsonObject(with: data), keys: ["schemaVersion","dataset","maximumPrefixTokens","divergenceWeight","maximumStrength","acceptance","candidateExecution","scoringMode","maximumContinuationTokens"])
        let dataset = try object(raw["dataset"], keys: ["extractionPositive","extractionNegative","validation","audit"])
        for name in ["validation","audit"] {
            guard let cases = dataset[name] as? [Any] else { throw KodaError.invalid("Missing evaluation split: \(name)") }
            for sample in cases { _ = try object(sample, keys: ["id","prefix","continuation"]) }
        }
        _ = try object(raw["acceptance"], keys: ["maximumMeanKL","maximumMeanNLLRegression","maximumAccuracyDrop","minimumSamplesPerSplit","requireRuntimeEquivalence","runtimeAbsoluteTolerance"])
        let config = try JSONDecoder().decode(Self.self, from: data)
        try config.validate()
        return config
    }
    public static let smoke = ExperimentConfiguration(dataset: TextDataset(
        extractionPositive: ["The capital of France is", "The capital of Germany is", "The capital of Japan is"],
        extractionNegative: ["Two plus two equals", "Three plus four equals", "Five minus two equals"],
        validation: [EvaluationCase(id:"v0",prefix:"The capital of Spain is",continuation:" Madrid"), EvaluationCase(id:"v1",prefix:"Six plus one equals",continuation:" seven")],
        audit: [EvaluationCase(id:"a0",prefix:"The capital of Italy is",continuation:" Rome"), EvaluationCase(id:"a1",prefix:"Four plus four equals",continuation:" eight")]))
}

public struct QualityObservation: Codable, Equatable, Sendable {
    public let baselineNLL: Double
    public let candidateNLL: Double
    public let forwardKL: Double
    public let baselineCorrect: Bool
    public let candidateCorrect: Bool
    public init(baselineNLL: Double, candidateNLL: Double, forwardKL: Double, baselineCorrect: Bool, candidateCorrect: Bool) {
        self.baselineNLL = baselineNLL; self.candidateNLL = candidateNLL; self.forwardKL = forwardKL
        self.baselineCorrect = baselineCorrect; self.candidateCorrect = candidateCorrect
    }
}
public struct AcceptanceCheck: Codable, Equatable, Sendable {
    public let name: String
    public let observed: Double
    public let maximumAllowed: Double
    public var passed: Bool { observed <= maximumAllowed }
}
public struct AcceptanceDecision: Codable, Equatable, Sendable {
    public let status: String
    public let checks: [AcceptanceCheck]
    public static func splitChecks(_ rows: [QualityObservation], name: String, policy: AcceptancePolicy) throws -> [AcceptanceCheck] {
        try policy.validate()
        try require(!rows.isEmpty && rows.allSatisfy { [$0.baselineNLL,$0.candidateNLL,$0.forwardKL].allSatisfy { $0.isFinite && $0 >= 0 } }, "Invalid acceptance measurements")
        let n = Double(rows.count)
        return [
            AcceptanceCheck(name: "\(name).sampleDeficit", observed: Double(max(0,policy.minimumSamplesPerSplit-rows.count)), maximumAllowed: 0),
            AcceptanceCheck(name: "\(name).meanKL", observed: rows.reduce(0) { $0+$1.forwardKL }/n, maximumAllowed: policy.maximumMeanKL),
            AcceptanceCheck(name: "\(name).meanNLLRegression", observed: rows.reduce(0) { $0+$1.candidateNLL-$1.baselineNLL }/n, maximumAllowed: policy.maximumMeanNLLRegression),
            AcceptanceCheck(name: "\(name).accuracyDrop", observed: Double(rows.filter(\.baselineCorrect).count-rows.filter(\.candidateCorrect).count)/n, maximumAllowed: policy.maximumAccuracyDrop)
        ]
    }
    public static func evaluate(validation: [QualityObservation], audit: [QualityObservation], runtimeDrift: Double, policy: AcceptancePolicy) throws -> Self {
        try policy.validate()
        try require(runtimeDrift.isFinite && runtimeDrift >= 0, "Invalid runtime drift")
        var checks = [AcceptanceCheck]()
        checks += try splitChecks(validation,name:"validation",policy:policy)
        checks += try splitChecks(audit,name:"audit",policy:policy)
        if policy.requireRuntimeEquivalence {
            checks.append(AcceptanceCheck(name:"runtime.logitDrift",observed:runtimeDrift,maximumAllowed:policy.runtimeAbsoluteTolerance))
        }
        return Self(status: checks.allSatisfy(\.passed) ? "accepted" : "rejected", checks: checks)
    }
}
