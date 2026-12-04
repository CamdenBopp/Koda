import Foundation
import Darwin
import Koda
import MLX
import MLXLLM

public struct NativeSuiteEvaluation: Codable, Sendable {
    public let schemaVersion: Int
    public let configuration: ContinuationSuite
    public let artifactSHA256: [String:String]
    public let scoringSemantics: String
    public let evaluation: EvaluationRun<EvaluationCase,ConditionalLikelihood>
    public let corpus: ContinuationCorpus
    public let parameterDTypes: [String]
    public let elapsedSeconds: Double
    public let peakMLXBytes: Int
    public let peakProcessResidentBytes: UInt64
    public let caseTimings: [NativeCaseTiming]?
    public let modelLoadSeconds: Double?
    public func validate() throws {
        try configuration.validate(); try evaluation.validate()
        try require(schemaVersion == 1 && elapsedSeconds.isFinite && elapsedSeconds >= 0,"Invalid native suite report schema/timing")
        try require(JSONArtifact.encode(configuration.evaluationSuite) == JSONArtifact.encode(evaluation.suite),"Native suite differs from evaluation specification")
        try require(!artifactSHA256.isEmpty && artifactSHA256.allSatisfy { !$0.key.isEmpty && $0.value.utf8.count == 64 && $0.value.utf8.allSatisfy { (48...57).contains($0) || (97...102).contains($0) } },"Invalid native model fingerprints")
        try require(evaluation.subject.revision == sha256(JSONArtifact.encode(artifactSHA256)),"Native artifact manifest identity mismatch")
        try require(["koda-native-conditional-likelihood-1","koda-native-conditional-likelihood-2","koda-native-conditional-likelihood-3"].contains(evaluation.subject.metadata["adapter"] ?? "") && evaluation.subject.metadata["backend"] == activationProducer && evaluation.subject.metadata["parameterDTypes"] == parameterDTypes.joined(separator:","),"Native adapter/dtype identity mismatch")
        if evaluation.subject.metadata["adapter"] == "koda-native-conditional-likelihood-2" { try require(evaluation.subject.metadata["numericPolicy"] == NativeLikelihoodBackend.mlxFloat32.policy,"Native reduction policy mismatch") }
        if evaluation.subject.metadata["adapter"] == NativeLikelihoodBackend.mlxBatchedFloat32.adapter { try require(evaluation.subject.metadata["numericPolicy"] == NativeLikelihoodBackend.mlxBatchedFloat32.policy,"Native batched reduction policy mismatch") }
        let scores = try evaluation.results.map { row in
            guard let output = row.output else { throw KodaError.invalid("Native subject output missing") }
            _ = try ConditionalLikelihood(prefixTokenIDs:output.prefixTokenIDs,scores:output.scores)
            try require(output.prefixTokenIDs.count <= configuration.scoring.maximumPrefixTokens,"Native prefix exceeds configured bound")
            let tokens = output.scores.tokens
            try require(configuration.scoring.mode == .firstToken ? tokens.count == 1 : tokens.count <= configuration.scoring.maximumContinuationTokens,"Native targets exceed configured bound")
            try require(tokens.allSatisfy { $0.baselineNLL == $0.candidateNLL && $0.baselineTopToken == $0.candidateTopToken && $0.forwardKL == 0 },"Read-only native output contains an intervention")
            return output.scores
        }
        try require(corpus == ContinuationCorpus(scores),"Native corpus disagrees with per-token outputs")
        if let modelLoadSeconds { try require(modelLoadSeconds.isFinite && modelLoadSeconds >= 0,"Invalid model loading time") }
        if let caseTimings { try require(caseTimings.map(\.id) == configuration.cases.map(\.id) && caseTimings.allSatisfy { $0.inputTokens > 0 && $0.scoredTokens > 0 && [$0.tokenizationSeconds,$0.completedForwardSeconds,$0.probabilityScoringSeconds].allSatisfy { $0.isFinite && $0 >= 0 } },"Invalid per-case benchmark timing") }
    }
    public func writeNew(to url: URL) throws {
        try validate()
        try require(JSONArtifact.encode(self).count <= 80*1024*1024,"Native suite report exceeds 80 MiB")
        try JSONArtifact.writeNew(self,to:url)
    }
    public static func load(_ data: Data) throws -> Self {
        try require(data.count <= 80*1024*1024,"Native suite report exceeds 80 MiB")
        let report = try JSONDecoder().decode(Self.self,from:data); try report.validate(); return report
    }
}
extension NativeExperiment {
    /// Independent suite scoring, using one exclusive model container and no search.
    public static func evaluate(directory: URL, suite: ContinuationSuite, metrics: [Evaluator<EvaluationCase,ConditionalLikelihood>] = ContinuationMetrics.standard(), backend: NativeLikelihoodBackend = .mlxBatchedFloat32) async throws -> NativeSuiteEvaluation {
        let directory = try localModelDirectory(directory)
        try suite.validate()
        try require((1...32).contains(metrics.count) && Set(metrics.map { $0.definition.id }).count == metrics.count,"Native evaluation requires 1...32 unique metrics")
        for metric in metrics { try metric.definition.validate() }
        let started = Date(), hashes = try localArtifactHashes(directory)
        let loading = ProcessInfo.processInfo.systemUptime
        let container = try await LLMModelFactory.shared.loadContainer(from:directory,using:LocalTokenizerLoader())
        let loadTime = ProcessInfo.processInfo.systemUptime-loading
        let outputs = try await container.perform { context in
            let vocabulary = try activationVocabulary(context)
            let cases = try suite.cases.map { try streamingLikelihood(context:context,sample:$0,settings:suite.scoring,vocabulary:vocabulary,backend:backend) }
            return (cases.map(\.0),Set(context.model.parameters().flattened().map { String(describing:$0.1.dtype) }).sorted(),cases.map(\.1))
        }
        let stored = Dictionary(uniqueKeysWithValues:zip(suite.cases.map(\.id),outputs.0))
        let identity = SubjectIdentity(id:"koda-native-conditional-likelihood",revision:sha256(try JSONArtifact.encode(hashes)),metadata:["adapter":backend.adapter,"backend":activationProducer,"parameterDTypes":outputs.1.joined(separator:","),"numericPolicy":backend.policy])
        let subject = EvaluationSubject<EvaluationCase,ConditionalLikelihood>(identity:identity) { input in
            guard let output = stored[input.id] else { throw KodaError.invalid("Missing native subject output") }
            return output
        }
        let evaluation = try await EvaluationRunner.run(suite:suite.evaluationSuite,subject:subject,evaluators:metrics)
        try evaluation.validate()
        try require(localArtifactHashes(directory) == hashes,"Model artifacts changed during suite evaluation")
        var usage = rusage(); getrusage(RUSAGE_SELF,&usage)
        return NativeSuiteEvaluation(schemaVersion:1,configuration:suite,artifactSHA256:hashes,scoringSemantics:"\(suite.scoring.mode.rawValue); raw text with addSpecialTokens=true; prefix boundary preserved; no truncation; gold-prefix teacher forcing; no shared cache. Every scored target and prefix token ID is retained. Baseline/candidate fields of each read-only output are identical. Corpus perplexity weights tokens; case mean NLL weights cases. Metric definitions record direction, version, parameters and aggregation. Supplied custom Swift metrics are not serialized code. Probability rows are reduced with the declared bounded policy; \(backend.policy).",evaluation:evaluation,corpus:try ContinuationCorpus(outputs.0.map(\.scores)),parameterDTypes:outputs.1,elapsedSeconds:Date().timeIntervalSince(started),peakMLXBytes:Memory.peakMemory,peakProcessResidentBytes:UInt64(max(0,usage.ru_maxrss)),caseTimings:outputs.2,modelLoadSeconds:loadTime)
    }
}
