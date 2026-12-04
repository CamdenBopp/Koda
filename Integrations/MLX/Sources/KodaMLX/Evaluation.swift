import Foundation
import Darwin
import Koda
import MLX
import MLXLLM

public struct ModelEvaluation: Codable, Sendable {
    public let schemaVersion: Int
    public let configuration: ExperimentConfiguration
    public let configurationSHA256: String
    public let artifactSHA256: [String:String]
    public let scoringSemantics: String
    public let mlxRevision: String
    public let mlxLMRevision: String
    public let tokenizerRevision: String
    public let parameterDTypes: [String]
    public let environment: String
    public let validation: [NativeRecord]
    public let audit: [NativeRecord]
    public let validationCorpus: ContinuationCorpus?
    public let auditCorpus: ContinuationCorpus?
    public let elapsedSeconds: Double
    public let peakProcessResidentBytes: UInt64
    public let peakMLXBytes: Int
}

extension NativeExperiment {
    /// Read-only scoring without applying an intervention or running a search.
    public static func evaluate(directory: URL, configuration: ExperimentConfiguration) async throws -> ModelEvaluation {
        let directory = try localModelDirectory(directory)
        try configuration.validate()
        let started = Date(), hashes = try localArtifactHashes(directory)
        let container = try await LLMModelFactory.shared.loadContainer(from:directory,using:LocalTokenizerLoader())
        let rows = try await container.perform { context in
            let scoring = try NativeScoring(context:context,configuration:configuration)
            return try (scoring.records(scoring.validationIndices,useBaseline:true),scoring.records(scoring.auditIndices,useBaseline:true),Set(context.model.parameters().flattened().map { String(describing:$0.1.dtype) }).sorted())
        }
        try require(localArtifactHashes(directory) == hashes,"Model artifacts changed during evaluation")
        var usage = rusage(); getrusage(RUSAGE_SELF,&usage)
        return ModelEvaluation(schemaVersion:1,configuration:configuration,configurationSHA256:sha256(try JSONArtifact.encode(configuration)),artifactSHA256:hashes,scoringSemantics:"\(configuration.resolvedScoringMode.rawValue); gold-prefix teacher forcing, raw text, addSpecialTokens=true, no truncation, fresh nil cache. Case NLL/KL are token means; corpus perplexity is token-weighted. Accuracy is all-target greedy match in full mode. Logits exported through Float32; probability metrics computed in Double.",mlxRevision:"7ede4fd6d05f63305c1c0ebf4f8c1909a637c574",mlxLMRevision:"4ab267996c83a1ae60789850cddfe646043cc36d",tokenizerRevision:"bd29696aa427a913812c7ef5cb03874633b04bfa",parameterDTypes:rows.2,environment:ProcessInfo.processInfo.operatingSystemVersionString,validation:rows.0,audit:rows.1,validationCorpus:try continuationCorpus(rows.0),auditCorpus:try continuationCorpus(rows.1),elapsedSeconds:Date().timeIntervalSince(started),peakProcessResidentBytes:UInt64(max(0,usage.ru_maxrss)),peakMLXBytes:Memory.peakMemory)
    }
}
