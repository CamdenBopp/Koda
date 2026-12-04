import Foundation
import Darwin
import Koda
import MLX
import MLXLLM
import MLXLMCommon

private func validateBenchmarkTokens(context: ModelContext, configuration: JSpaceBenchmarkConfiguration, sources: [JSpaceConfiguration]) throws {
    let excluded = Set(sources.flatMap { ($0.calibration+$0.inspection).map { context.tokenizer.encode(text:$0.text,addSpecialTokens:true) } })
    var seen = Set<[Int]>()
    for prompt in configuration.prompts {
        let ids = context.tokenizer.encode(text:prompt.text,addSpecialTokens:true)
        _ = try configuration.positions(for:prompt,tokenCount:ids.count)
        try require(!excluded.contains(ids) && seen.insert(ids).inserted,"Benchmark token-identical to a source prompt or another benchmark prompt")
    }
}

public struct JSpaceBenchmarkSource: Codable, Sendable {
    public let runID: String
    public let sourceReportSHA256: String
    public let sourceFitSHA256: String
    public let originalLensFingerprint: String
    public let configuration: JSpaceConfiguration
}
public struct JSpaceBenchmarkCapture: Codable, Sendable {
    public let source: Int
    public let prompt: Int
    public let repetition: Int
    public let readoutSeconds: Double
    public let measurements: [JSpaceAgreement]
    public var filename: String { "readout-\(source)-\(prompt)-\(repetition).json" }
}
public struct JSpaceBenchmarkSummary: Codable, Equatable, Sendable {
    public let source: Int
    public let layers: [JSpaceLayerAgreement]
    public let repetitionReadoutSeconds: [Double]
    public var medianReadoutSeconds: Double {
        let sorted = repetitionReadoutSeconds.sorted(), middle = sorted.count/2
        return sorted.count%2 == 0 ? (sorted[middle-1]+sorted[middle])/2:sorted[middle]
    }
}
public struct NativeJSpaceBenchmark: Codable, Sendable {
    public let schemaVersion: Int
    public let producer: String
    public let configuration: JSpaceBenchmarkConfiguration
    public let configurationSHA256: String
    public let sources: [JSpaceBenchmarkSource]
    public let captures: [JSpaceBenchmarkCapture]
    public let summaries: [JSpaceBenchmarkSummary]
    public let files: [String:String]
    public let modelLoadSeconds: Double
    public let elapsedSeconds: Double
    public let peakMLXBytes: Int
    public let peakProcessResidentBytes: UInt64
    public let semantics: String

    public static func load(from directory: URL) throws -> Self {
        let value = try JSONDecoder().decode(Self.self,from:JSONArtifact.readData(from:directory.appendingPathComponent("report.json"),maximumBytes:8*1024*1024))
        let c = value.configuration
        try c.validate()
        try require(value.schemaVersion == 1 && value.producer == "koda-jspace-agreement-1;\(jspaceProducer)" && value.configurationSHA256 == c.fingerprint && (1...4).contains(value.sources.count) && value.sources.count*c.prompts.count*c.repetitions <= 256,"Invalid J-space benchmark identity/budget")
        try require(value.elapsedSeconds.isFinite && value.elapsedSeconds >= 0 && value.modelLoadSeconds.isFinite && value.modelLoadSeconds >= 0 && value.peakMLXBytes >= 0,"Invalid benchmark timing/memory")
        let expected = Set(["configuration.json"]+value.sources.indices.map { "lens-\($0).json" }+value.sources.indices.flatMap { s in c.prompts.indices.flatMap { p in (0..<c.repetitions).map { "readout-\(s)-\(p)-\($0).json" } } })
        try require(Set(value.files.keys) == expected && value.captures.count == value.sources.count*c.prompts.count*c.repetitions,"Missing/extra J-space benchmark files/captures")
        for (name,hash) in value.files { try require(ArtifactHash.file(directory.appendingPathComponent(name)) == hash,"Changed J-space benchmark file: \(name)") }
        try require(JSpaceBenchmarkConfiguration.load(from:directory.appendingPathComponent("configuration.json")) == c,"Changed frozen benchmark configuration")
        let originals = try value.sources.indices.map { try JSpaceLens.load(from:directory.appendingPathComponent("lens-\($0).json")) }
        try require(Set(value.sources.map(\.runID)).count == value.sources.count,"Duplicate benchmark source runs")
        for (source,lens) in zip(value.sources,originals) {
            try source.configuration.validate()
            try require(source.runID == lens.runID && source.originalLensFingerprint == lens.fingerprint && source.configuration.calibration.count == lens.promptCount && source.configuration.sourceLayers == lens.operators.map(\.layer) && source.configuration.skipFirst == lens.skipFirst && source.configuration.maximumTokens == lens.maximumTokens && lens.binding == originals[0].binding,"Benchmark source/lens provenance mismatch")
            for hash in [source.sourceReportSHA256,source.sourceFitSHA256] { try require(hash.count == 64 && hash.allSatisfy { $0.isHexDigit && !$0.isUppercase },"Invalid benchmark source digest") }
        }
        try c.validateExclusions(value.sources.flatMap { ($0.configuration.calibration+$0.configuration.inspection).map(\.text) })
        let selected = try originals.map { try selectedJSpaceLens($0,configuration:c) }
        let selectedFingerprints = try selected.map { try $0.fingerprint }
        var first = [String:JSpaceReadout](), seen = Set<String>()
        var order = [String]()
        for r in 0..<c.repetitions { for p in c.prompts.indices { for offset in value.sources.indices { let s = (offset+r+p)%value.sources.count; order.append("readout-\(s)-\(p)-\(r).json") } } }
        try require(value.captures.map(\.filename) == order,"Benchmark capture order changed")
        for capture in value.captures {
            try require(value.sources.indices.contains(capture.source) && c.prompts.indices.contains(capture.prompt) && (0..<c.repetitions).contains(capture.repetition) && capture.readoutSeconds.isFinite && capture.readoutSeconds >= 0 && seen.insert(capture.filename).inserted,"Invalid/duplicate benchmark capture")
            let readout = try JSpaceReadout.load(from:directory.appendingPathComponent(capture.filename)), lens = selected[capture.source], prompt = c.prompts[capture.prompt]
            try require(readout.runID == lens.runID && readout.lensSHA256 == selectedFingerprints[capture.source] && readout.binding == lens.binding && readout.prompt == prompt.text && readout.positions == c.positions(for:prompt,tokenCount:readout.inputTokenIDs.count) && capture.measurements == JSpaceAgreement.measure(readout,layers:c.sourceLayers),"Benchmark readout/measurement provenance mismatch")
            let key = "\(capture.source):\(capture.prompt)"
            if let previous = first[key] { try require(readout == previous,"Benchmark repeated capture differs") } else { first[key] = readout }
        }
        try require(Set(c.prompts.indices.map { first["0:\($0)"]!.inputTokenIDs }).count == c.prompts.count,"Token-identical benchmark prompts")
        for p in c.prompts.indices {
            let control = first["0:\(p)"]!
            for s in value.sources.indices.dropFirst() {
                let other = first["\(s):\(p)"]!
                try require(control.inputTokenIDs == other.inputTokenIDs && control.cells.filter { $0.kind == "modelOutput" }.map(\.top) == other.cells.filter { $0.kind == "modelOutput" }.map(\.top),"Benchmark sources disagree on final-model predictions")
                for layer in c.sourceLayers { for position in control.positions {
                    let a = control.cells.first { $0.kind == "ordinaryLogitLens" && $0.layer == layer && $0.position == position }!, b = other.cells.first { $0.kind == "ordinaryLogitLens" && $0.layer == layer && $0.position == position }!
                    try require(a.top == b.top,"Ordinary control differs between fitted sources")
                    let target = control.cells.first { $0.kind == "modelOutput" && $0.position == position }!.top[0].tokenID
                    let ar = a.tracked.first { $0.tokenID == target }!, br = b.tracked.first { $0.tokenID == target }!
                    try require(ar.rank == br.rank && ar.score == br.score,"Ordinary target rank/score differs between fitted sources")
                } }
            }
        }
        try require(value.summaries == benchmarkSummaries(configuration:c,sourceCount:value.sources.count,captures:value.captures),"Benchmark aggregates disagree with paired evidence")
        return value
    }
}

func selectedJSpaceLens(_ lens: JSpaceLens, configuration: JSpaceBenchmarkConfiguration) throws -> JSpaceLens {
    try lens.validate(); try configuration.validate()
    try require(configuration.minimumPosition >= lens.skipFirst,"Benchmark leading exclusion precedes source fit exclusion")
    let operators = lens.operators.filter { configuration.sourceLayers.contains($0.layer) }
    try require(operators.map(\.layer) == configuration.sourceLayers,"Benchmark layer missing from source fit")
    return try JSpaceLens(runID:lens.runID,binding:lens.binding,skipFirst:lens.skipFirst,maximumTokens:lens.maximumTokens,promptCount:lens.promptCount,operators:operators)
}
func benchmarkSummaries(configuration: JSpaceBenchmarkConfiguration, sourceCount: Int, captures: [JSpaceBenchmarkCapture]) throws -> [JSpaceBenchmarkSummary] {
    try (0..<sourceCount).map { source in
        let first = captures.filter { $0.source == source && $0.repetition == 0 }.sorted { $0.prompt < $1.prompt }
        try require(first.map(\.prompt) == Array(configuration.prompts.indices),"Incomplete first-repetition benchmark prompts")
        let layers = try configuration.sourceLayers.map { layer in try JSpaceLayerAgreement.summarize(first.map { $0.measurements.filter { $0.layer == layer } },layer:layer) }
        let times = (0..<configuration.repetitions).map { repetition in captures.filter { $0.source == source && $0.repetition == repetition }.reduce(0.0) { $0+$1.readoutSeconds } }
        return JSpaceBenchmarkSummary(source:source,layers:layers,repetitionReadoutSeconds:times)
    }
}

extension NativeExperiment {
    public static func benchmarkJSpace(directory: URL, runs: [URL], configuration: JSpaceBenchmarkConfiguration, output: URL) async throws -> NativeJSpaceBenchmark {
        try configuration.validate()
        try require((1...4).contains(runs.count) && runs.count*configuration.prompts.count*configuration.repetitions <= 256,"J-space benchmark capture budget exceeded")
        let started = ProcessInfo.processInfo.systemUptime
        let sourceReportHashes = try runs.map { try ArtifactHash.file($0.appendingPathComponent("report.json")) }
        let sourceReports = try runs.map { try NativeJSpaceRun.load(from:$0) }
        let originals = try runs.map { try JSpaceLens.load(from:$0.appendingPathComponent("lens.json")) }
        try require(Set(originals.map(\.runID)).count == runs.count,"Duplicate benchmark source runs")
        let lenses = try originals.map { try selectedJSpaceLens($0,configuration:configuration) }
        let admission = try JSpaceAdmission(directory:directory)
        try require(lenses.allSatisfy { $0.binding == admission.binding(modelID:lenses[0].binding.modelID) },"Benchmark lenses belong to a different model/tokenizer/precision")
        try configuration.validateExclusions(sourceReports.flatMap { ($0.configuration.calibration+$0.configuration.inspection).map(\.text) })
        let stage = try StagingDirectory(destination:output,kind:"jspace-benchmark"); defer { stage.cleanup() }; let staging = stage.url
        try JSONArtifact.writeNew(configuration,to:staging.appendingPathComponent("configuration.json"))
        for s in originals.indices { try originals[s].writeNew(to:staging.appendingPathComponent("lens-\(s).json")) }
        let loading = ProcessInfo.processInfo.systemUptime
        let container = try await LLMModelFactory.shared.loadContainer(from:admission.directory,using:LocalTokenizerLoader())
        let loadSeconds = ProcessInfo.processInfo.systemUptime-loading
        let captures = try await container.perform { context in
            try admission.admit(context); _ = try promoteJacobianParameters(context.model)
            try validateBenchmarkTokens(context:context,configuration:configuration,sources:sourceReports.map(\.configuration))
            // One warm-up per selected lens, discarded from both metrics and timing samples.
            for lens in lenses { _ = try nativeJSpaceReadout(context:context,lens:lens,prompt:configuration.prompts[0],topK:10,tracked:[]) }
            var captures = [JSpaceBenchmarkCapture]()
            for r in 0..<configuration.repetitions { for p in configuration.prompts.indices { for offset in lenses.indices {
                try Task.checkCancellation()
                let s = (offset+r+p)%lenses.count, start = ProcessInfo.processInfo.systemUptime
                let readout = try autoreleasepool { try nativeJSpaceReadout(context:context,lens:lenses[s],prompt:configuration.prompts[p],topK:10,tracked:[]) }
                let elapsed = ProcessInfo.processInfo.systemUptime-start
                let capture = JSpaceBenchmarkCapture(source:s,prompt:p,repetition:r,readoutSeconds:elapsed,measurements:try JSpaceAgreement.measure(readout,layers:configuration.sourceLayers))
                try readout.writeNew(to:staging.appendingPathComponent(capture.filename)); captures.append(capture)
                print("J-space benchmark repetition \(r+1)/\(configuration.repetitions), prompt \(p+1)/\(configuration.prompts.count), source \(s+1)/\(lenses.count)")
            } } }
            return captures
        }
        try require(localArtifactHashes(admission.directory) == admission.artifacts,"Benchmark source model files changed")
        let sources = try runs.indices.map { s in
            try require(ArtifactHash.file(runs[s].appendingPathComponent("report.json")) == sourceReportHashes[s],"Source fit report changed during benchmark")
            for name in ["fit.json","lens.json","configuration.json"] { try require(ArtifactHash.file(runs[s].appendingPathComponent(name)) == sourceReports[s].files[name],"Source fit artifact changed during benchmark") }
            return JSpaceBenchmarkSource(runID:originals[s].runID,sourceReportSHA256:sourceReportHashes[s],sourceFitSHA256:sourceReports[s].files["fit.json"]!,originalLensFingerprint:try originals[s].fingerprint,configuration:sourceReports[s].configuration)
        }
        var files = [String:String]()
        for name in ["configuration.json"]+runs.indices.map({ "lens-\($0).json" })+captures.map(\.filename) { files[name] = try ArtifactHash.file(staging.appendingPathComponent(name)) }
        var usage = rusage(); getrusage(RUSAGE_SELF,&usage)
        let report = try NativeJSpaceBenchmark(schemaVersion:1,producer:"koda-jspace-agreement-1;\(jspaceProducer)",configuration:configuration,configurationSHA256:configuration.fingerprint,sources:sources,captures:captures,summaries:benchmarkSummaries(configuration:configuration,sourceCount:runs.count,captures:captures),files:files,modelLoadSeconds:loadSeconds,elapsedSeconds:ProcessInfo.processInfo.systemUptime-started,peakMLXBytes:Memory.peakMemory,peakProcessResidentBytes:UInt64(max(0,usage.ru_maxrss)),semantics:"Frozen descriptive held-out fixture, disjoint from supplied fit calibration and prior inspection texts/token IDs; not proof of absence from pretraining or unrecorded prior use. Fixed fitted operators; no selection, refit, thresholds or early stopping. Raw-text Float32-promoted teacher-forced prefix, nil cache. Target is final-model greedy prediction at the SAME position, lowest-ID ties; not the actual corpus next token, truth, generation accuracy or cognitive evidence. Primary equal-prompt means and separate token-weighted means, full-vocabulary one-based ranks. Repetitions check exact readout equality and measure timing; only repetition zero contributes to agreement. One warm-up per selected lens; rotated lens order per prompt/repetition. Readout timing includes three parity/restoration forwards, decoder matmuls, host transfer, full vocabulary sorting and labels; excludes file writes, model loading and parameter promotion. It is not generation decode throughput, a bare-lens microbenchmark or incremental instrumentation overhead. Process-lifetime MLX/RSS watermarks include loading and host work, not isolated per-lens allocation. No fitted-source winner selected; no confidence intervals based on correlated tokens.")
        try JSONArtifact.writeNew(report,to:staging.appendingPathComponent("report.json")); _ = try NativeJSpaceBenchmark.load(from:staging)
        try Task.checkCancellation(); try stage.publish(); return report
    }
    public static func verifyJSpaceBenchmark(directory: URL, run: URL) async throws -> Int {
        let report = try NativeJSpaceBenchmark.load(from:run), c = report.configuration
        let lenses = try report.sources.indices.map { try selectedJSpaceLens(JSpaceLens.load(from:run.appendingPathComponent("lens-\($0).json")),configuration:c) }
        let admission = try JSpaceAdmission(directory:directory)
        try require(lenses.allSatisfy { $0.binding == admission.binding(modelID:lenses[0].binding.modelID) },"Benchmark belongs to a different source model")
        let container = try await LLMModelFactory.shared.loadContainer(from:admission.directory,using:LocalTokenizerLoader())
        let count = try await container.perform { context in
            try admission.admit(context); _ = try promoteJacobianParameters(context.model)
            try validateBenchmarkTokens(context:context,configuration:c,sources:report.sources.map(\.configuration))
            var count = 0
            for s in lenses.indices { for p in c.prompts.indices {
                try Task.checkCancellation()
                let fresh = try nativeJSpaceReadout(context:context,lens:lenses[s],prompt:c.prompts[p],topK:10,tracked:[])
                let saved = try JSpaceReadout.load(from:run.appendingPathComponent("readout-\(s)-\(p)-0.json"))
                try require(fresh == saved,"Fresh benchmark residuals, predictions or ranks differ")
                count += 1
            } }
            return count
        }
        try require(localArtifactHashes(admission.directory) == admission.artifacts,"Source model changed during fresh benchmark verification")
        return count
    }
}
