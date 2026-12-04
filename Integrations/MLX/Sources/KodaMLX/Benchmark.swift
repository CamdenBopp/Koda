import Foundation
import Koda

public struct NativeBenchmarkMeasurement: Codable, Sendable {
    public let reportFile: String
    public let reportSHA256: String
    public let elapsedSeconds: Double
    public let modelLoadSeconds: Double
    public let tokenizationSeconds: Double
    public let completedForwardSeconds: Double
    public let probabilityScoringSeconds: Double
    public let inputTokens: Int
    public let scoredTokens: Int
    public let peakMLXBytes: Int
    public let peakProcessResidentBytes: UInt64
}
public struct NativeBenchmark: Codable, Sendable {
    public let schemaVersion: Int
    public let suiteSHA256: String
    public let specificationSHA256: String
    public let artifactSHA256: [String:String]
    public let environment: String
    public let warmupRuns: Int
    public let measurements: [NativeBenchmarkMeasurement]
    public let maximumRepeatedNLLDifference: Double
    public let identicalPredictionsAndTokenIDs: Bool
    public let semantics: String
}
extension NativeExperiment {
    /// Sequential, fresh-container runs. The untimed warmup warms process/backend caches.
    public static func benchmark(directory: URL, suite: ContinuationSuite, output: URL, repetitions: Int = 3, backend: NativeLikelihoodBackend = .mlxBatchedFloat32) async throws -> NativeBenchmark {
        try require((2...10).contains(repetitions),"Benchmark needs 2...10 repetitions")
        let stage = try StagingDirectory(destination:output,kind:"native-benchmark")
        defer { stage.cleanup() }
        _ = try await evaluate(directory:directory,suite:suite,backend:backend)
        var measurements = [NativeBenchmarkMeasurement](), reference: NativeSuiteEvaluation?
        var maximum = 0.0, identical = true
        for index in 0..<repetitions {
            try Task.checkCancellation()
            let run = try await evaluate(directory:directory,suite:suite,backend:backend)
            try run.validate()
            guard let timings = run.caseTimings, let loading = run.modelLoadSeconds else { throw KodaError.invalid("Benchmark timing unavailable") }
            if let reference {
                try require(reference.artifactSHA256 == run.artifactSHA256 && reference.evaluation.specificationSHA256 == run.evaluation.specificationSHA256,"Benchmark identity changed")
                for (a,b) in zip(reference.evaluation.results,run.evaluation.results) {
                    guard let left = a.output, let right = b.output else { throw KodaError.invalid("Missing benchmark output") }
                    identical = identical && left.prefixTokenIDs == right.prefixTokenIDs && left.scores.tokens.count == right.scores.tokens.count
                    for (x,y) in zip(left.scores.tokens,right.scores.tokens) {
                        identical = identical && x.targetID == y.targetID && x.candidateTopToken == y.candidateTopToken
                        maximum = max(maximum,abs(x.candidateNLL-y.candidateNLL))
                    }
                }
            } else { reference = run }
            let name = "run-\(index+1).json", file = stage.url.appendingPathComponent(name)
            try run.writeNew(to:file)
            measurements.append(NativeBenchmarkMeasurement(reportFile:name,reportSHA256:sha256(try Data(contentsOf:file)),elapsedSeconds:run.elapsedSeconds,modelLoadSeconds:loading,tokenizationSeconds:timings.reduce(0) { $0+$1.tokenizationSeconds },completedForwardSeconds:timings.reduce(0) { $0+$1.completedForwardSeconds },probabilityScoringSeconds:timings.reduce(0) { $0+$1.probabilityScoringSeconds },inputTokens:timings.reduce(0) { $0+$1.inputTokens },scoredTokens:timings.reduce(0) { $0+$1.scoredTokens },peakMLXBytes:run.peakMLXBytes,peakProcessResidentBytes:run.peakProcessResidentBytes))
        }
        guard let reference else { throw KodaError.invalid("Empty benchmark") }
        try require(identical && maximum <= 1e-8,"Benchmark numerical reproducibility failed")
        let result = NativeBenchmark(schemaVersion:1,suiteSHA256:sha256(try JSONArtifact.encode(suite)),specificationSHA256:reference.evaluation.specificationSHA256,artifactSHA256:reference.artifactSHA256,environment:ProcessInfo.processInfo.operatingSystemVersionString + "; " + activationProducer,warmupRuns:1,measurements:measurements,maximumRepeatedNLLDifference:maximum,identicalPredictionsAndTokenIDs:identical,semantics:"One excluded warmup, then sequential fresh-container teacher-forced evaluation. Completed forward includes backend synchronization. Probability scoring and tokenization are separate. Wall time includes hashing/loading/metric aggregation. Memory peaks are cumulative process high-water marks including warmup. This is not autoregressive generation throughput or an Apple inference comparison.")
        try JSONArtifact.writeNew(result,to:stage.url.appendingPathComponent("benchmark.json"))
        try stage.publish(); return result
    }
}
