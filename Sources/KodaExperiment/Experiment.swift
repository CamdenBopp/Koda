import Foundation
import Darwin
@_exported import KodaCore
import KodaNumerics
import KodaOptimization

public struct ExperimentSample: Codable, Equatable, Sendable {
    public let id: String
    public let tokens: [Int]
    public let expected: Int
    public init(id: String, tokens: [Int], expected: Int) { self.id = id; self.tokens = tokens; self.expected = expected }
}
public struct SampleScore: Codable, Equatable, Sendable {
    public let id: String
    public let baselineNLL: Double
    public let candidateNLL: Double
    public let forwardKL: Double
    public let baselineCorrect: Bool
    public let candidateCorrect: Bool
}
public struct EvaluationSummary: Codable, Equatable, Sendable {
    public let samples: [SampleScore]
    public let meanNLL: Double
    public let meanKL: Double
    public let accuracy: Double
    public var objective: Double { meanNLL + 0.5*meanKL }
}
public enum ReferenceEvaluation {
    public static func run(model: ReferenceTransformer, samples: [ExperimentSample], direction: [Double], strength: Double, baked: Bool = false) throws -> EvaluationSummary {
        try require(!samples.isEmpty && Set(samples.map(\.id)).count == samples.count, "Empty/duplicate evaluation IDs")
        let candidate = baked ? try model.edited(direction: direction, strength: strength) : model
        let rows = try samples.map { sample in
            try Task.checkCancellation()
            try require(model.vocabulary.indices.contains(sample.expected), "Expected token out of range")
            let base = try model.logits(tokens: sample.tokens)
            let edited = baked ? try candidate.logits(tokens: sample.tokens) : try model.logits(tokens: sample.tokens, direction: direction, strength: strength)
            let p = try Numerics.logSoftmax(base), q = try Numerics.logSoftmax(edited)
            // First vocabulary index wins ties.
            let baseTop = base.indices.max { base[$0] < base[$1] }!
            let candidateTop = edited.indices.max { edited[$0] < edited[$1] }!
            return SampleScore(id: sample.id, baselineNLL: -p[sample.expected], candidateNLL: -q[sample.expected], forwardKL: try Numerics.forwardKL(baseline: base, candidate: edited), baselineCorrect: baseTop == sample.expected, candidateCorrect: candidateTop == sample.expected)
        }
        let count = Double(rows.count)
        return EvaluationSummary(samples: rows, meanNLL: rows.reduce(0) { $0+$1.candidateNLL }/count, meanKL: rows.reduce(0) { $0+$1.forwardKL }/count, accuracy: Double(rows.filter(\.candidateCorrect).count)/count)
    }
}
public struct ReferenceDataset: Codable, Sendable {
    public let extractionPositive: [[Int]]
    public let extractionNegative: [[Int]]
    public let validation: [ExperimentSample]
    public let audit: [ExperimentSample]
    public static let fixture = ReferenceDataset(
        extractionPositive: [[0,0],[0,1],[1,0],[1,1]],
        extractionNegative: [[6,6],[6,7],[7,6],[7,7]],
        validation: [ExperimentSample(id:"v0",tokens:[0,2],expected:3), ExperimentSample(id:"v1",tokens:[1,3],expected:4), ExperimentSample(id:"v2",tokens:[6,4],expected:5), ExperimentSample(id:"v3",tokens:[7,5],expected:6)],
        audit: [ExperimentSample(id:"a0",tokens:[2,0],expected:1), ExperimentSample(id:"a1",tokens:[3,1],expected:2), ExperimentSample(id:"a2",tokens:[4,6],expected:7), ExperimentSample(id:"a3",tokens:[5,7],expected:0)])
}
public struct ReferenceRun: Codable, Sendable {
    public let schemaVersion: Int
    public let kind: String
    public let modelSHA256: String
    public let datasetSHA256: String
    public let exportedModelSHA256: String
    public let modelSeed: UInt64
    public let searchSeed: UInt64
    public let activationSite: String
    public let direction: [Double]
    public let directionAxes: String
    public let precision: String
    public let objectiveDefinition: String
    public let selectedStrength: Double
    public let baselineValidation: EvaluationSummary
    public let candidateValidation: EvaluationSummary
    public let finalAudit: EvaluationSummary
    public let sampler: Sampler
    public let baselineRestored: Bool
    public let exportMaxLogitError: Double
    public let elapsedSeconds: Double
    public let peakResidentBytes: UInt64
    public let environment: String
}
public enum ExperimentRunner {
    public static func runReference(output: URL, seed: UInt64 = 42, trials: Int = 24) throws -> ReferenceRun {
        try require((1...1000).contains(trials), "Trial budget must be 1...1000")
        let manager = FileManager.default
        try require(!manager.fileExists(atPath: output.path), "Output already exists; choose a new run directory")
        let started = Date()
        let model = try ReferenceTransformer()
        let data = ReferenceDataset.fixture
        let modelBytes = try JSONArtifact.encode(model)
        let direction = try Numerics.direction(positive: data.extractionPositive.map { try model.activation(tokens: $0) }, negative: data.extractionNegative.map { try model.activation(tokens: $0) })
        let baseline = try ReferenceEvaluation.run(model: model, samples: data.validation, direction: direction, strength: 0)
        var best = baseline, strength = 0.0
        var sampler = try Sampler(domain: .continuous(lower: 0, upper: 1.5), seed: seed)
        for _ in 0..<trials {
            try Task.checkCancellation()
            let trial = try sampler.ask()
            guard case .number(let alpha) = trial.value else { throw KodaError.invalid("Unexpected search type") }
            do {
                let scores = try ReferenceEvaluation.run(model: model, samples: data.validation, direction: direction, strength: alpha)
                try sampler.finish(trial.id, objective: scores.objective)
                if scores.objective < best.objective { best = scores; strength = alpha }
            } catch {
                try sampler.fail(trial.id, reason: String(describing: error), cancelled: error is CancellationError)
                throw error
            }
        }
        let restored = try ReferenceEvaluation.run(model: model, samples: data.validation, direction: direction, strength: 0)
        try require(restored == baseline && (try JSONArtifact.encode(model)) == modelBytes, "Baseline changed during search")
        let audit = try ReferenceEvaluation.run(model: model, samples: data.audit, direction: direction, strength: strength)
        let exported = try model.edited(direction: direction, strength: strength)
        let exportData = try JSONArtifact.encode(exported)
        try manager.createDirectory(at: output.deletingLastPathComponent(), withIntermediateDirectories: true)
        let stage = try StagingDirectory(destination:output,kind:"synthetic-experiment")
        defer { stage.cleanup() }; let staging = stage.url
        let checkpoint = staging.appendingPathComponent("model.koda.json")
        try exportData.write(to: checkpoint, options: .atomic)
        let reopened = try JSONDecoder().decode(ReferenceTransformer.self, from: Data(contentsOf: checkpoint))
        try reopened.validate()
        try require(reopened == exported, "Checkpoint failed exact parameter round-trip")
        var maximumError = 0.0
        for sample in data.validation + data.audit {
            let runtime = try model.logits(tokens: sample.tokens, direction: direction, strength: strength)
            let baked = try reopened.logits(tokens: sample.tokens)
            maximumError = max(maximumError, zip(runtime,baked).map { abs($0-$1) }.max()!)
        }
        try require(maximumError < 1e-12, "Exported behavior differs from runtime intervention")
        var usage = rusage(); getrusage(RUSAGE_SELF, &usage)
        let result = ReferenceRun(schemaVersion: 1, kind: "synthetic-untrained-transformer", modelSHA256: sha256(modelBytes), datasetSHA256: sha256(try JSONArtifact.encode(data)), exportedModelSHA256: sha256(exportData), modelSeed: 17, searchSeed: seed, activationSite: ReferenceTransformer.activationSite, direction: direction, directionAxes: "residual-width; readout weight [vocabulary,residual-width]", precision: "Float64 scalar CPU", objectiveDefinition: "validation mean next-token NLL + 0.5 * mean KL(original || candidate), nats", selectedStrength: strength, baselineValidation: baseline, candidateValidation: best, finalAudit: audit, sampler: sampler, baselineRestored: true, exportMaxLogitError: maximumError, elapsedSeconds: Date().timeIntervalSince(started), peakResidentBytes: UInt64(max(0,usage.ru_maxrss)), environment: ProcessInfo.processInfo.operatingSystemVersionString)
        try JSONArtifact.write(data, to: staging.appendingPathComponent("dataset.json"))
        try JSONArtifact.write(model, to: staging.appendingPathComponent("baseline.koda.json"))
        try JSONArtifact.write(result, to: staging.appendingPathComponent("report.json"))
        try Task.checkCancellation()
        try stage.publish()
        return result
    }
}
