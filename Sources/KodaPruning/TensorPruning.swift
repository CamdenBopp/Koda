import Foundation
import CryptoKit
import KodaCore
import KodaSerialization

public struct ExpertTensorAxis: Codable, Equatable, Sendable {
    public let name: String
    public let axis: Int
    public init(name: String, axis: Int = 0) { self.name = name; self.axis = axis }
}
public struct ExpertPruningConfiguration: Codable, Equatable, Sendable {
    public let schemaVersion: Int
    public let expertCount: Int
    public let topK: Int
    public let keepCount: Int
    public let method: ExpertImportanceMethod
    public let tensors: [ExpertTensorAxis]
    public init(expertCount: Int, topK: Int, keepCount: Int, method: ExpertImportanceMethod = .reap, tensors: [ExpertTensorAxis]) throws {
        schemaVersion = 1; self.expertCount = expertCount; self.topK = topK; self.keepCount = keepCount; self.method = method; self.tensors = tensors; try validate()
    }
    public func validate() throws {
        try require(schemaVersion == 1 && (1...4096).contains(expertCount) && (1...min(64,expertCount)).contains(topK) && (1...expertCount).contains(keepCount) && (1...256).contains(tensors.count) && Set(tensors.map(\.name)).count == tensors.count && tensors.allSatisfy { !$0.name.isEmpty && $0.name.utf8.count <= 1024 && (0..<64).contains($0.axis) },"Invalid expert-pruning configuration")
    }
    public static func load(from url: URL) throws -> Self {
        let data = try JSONArtifact.readData(from:url,maximumBytes:1024*1024)
        let raw = try SafetensorsFile.checkpointJSONObject(data)
        try require(Set(raw.keys) == Set(["schemaVersion","expertCount","topK","keepCount","method","tensors"]),"Unknown/missing expert-pruning configuration field")
        for tensor in raw["tensors"] as? [[String:Any]] ?? [] { try require(Set(tensor.keys) == Set(["name","axis"]),"Unknown/missing tensor-axis field") }
        let value = try JSONDecoder().decode(Self.self,from:data); try value.validate(); return value
    }
}
public struct ExpertPruningReport: Codable, Sendable {
    public let schemaVersion: Int
    public let producer: String
    public let credit: String
    public let sourceSHA256: String
    public let configuration: ExpertPruningConfiguration
    public let selection: ExpertSelection
    public let tensorCount: Int
    public let sourceWeightBytes: Int
    public let outputWeightBytes: Int
    public let files: [String:String]
    public let semantics: String
}

/// Byte-preserving tensor surgery. Explicit axes are caller assertions, not architecture inference.
public enum ExpertTensorPruner {
    private static func transfer(_ tensor: TensorDescriptor, source: SafetensorsFile, axis: Int?, selection: ExpertSelection, writer: FileHandle?) throws -> String {
        let input = try FileHandle(forReadingFrom:source.url); defer { try? input.close() }
        var hash = SHA256()
        func span(_ relative: Int, _ count: Int) throws {
            try input.seek(toOffset:UInt64(source.payloadOffset+tensor.dataStart+relative))
            var remaining = count
            while remaining > 0 {
                try Task.checkCancellation()
                let consumed = try autoreleasepool { () throws -> Int in
                    let n = min(remaining,4*1024*1024)
                    guard let data = try input.read(upToCount:n), !data.isEmpty else { throw KodaError.invalid("Truncated source tensor during expert pruning") }
                    hash.update(data:data); try writer?.write(contentsOf:data); return data.count
                }
                remaining -= consumed
            }
        }
        if let axis, tensor.byteCount > 0 {
            // Validated file shape arithmetic plus nonzero payload makes all factors positive and bounded.
            let outer = tensor.shape.prefix(axis).reduce(1,*)
            let block = tensor.byteCount/outer/selection.originalExpertCount
            for o in 0..<outer { for id in selection.retainedIDs { try span((o*selection.originalExpertCount+id)*block,block) } }
        } else if axis == nil { try span(0,tensor.byteCount) }
        return hash.finalize().map { String(format:"%02x",$0) }.joined()
    }
    private static func axes(_ configuration: ExpertPruningConfiguration, source: SafetensorsFile) throws -> [String:Int] {
        try configuration.validate()
        for binding in configuration.tensors {
            guard let tensor = source.tensors[binding.name] else { throw KodaError.invalid("Unknown expert tensor: \(binding.name)") }
            try require(tensor.shape.indices.contains(binding.axis) && tensor.shape[binding.axis] == configuration.expertCount,"Expert tensor-axis/count mismatch: \(binding.name)")
        }
        return Dictionary(uniqueKeysWithValues:configuration.tensors.map { ($0.name,$0.axis) })
    }
    public static func run(weights: URL, configuration: ExpertPruningConfiguration, observations: [ExpertObservation], output: URL) throws -> ExpertPruningReport {
        try require(JSONArtifact.encode(observations).count <= 16*1024*1024,"Pruning observations exceed 16 MiB")
        let selection = try ExpertSelection(expertCount:configuration.expertCount,topK:configuration.topK,keepCount:configuration.keepCount,method:configuration.method,observations:observations)
        let sourceHash = try ArtifactHash.file(weights), source = try SafetensorsFile(url:weights), axes = try axes(configuration,source:source)
        try require(source.tensors.count <= 16384,"Expert pruning tensor census exceeds 16,384")
        let stage = try StagingDirectory(destination:output,kind:"expert-pruning"); defer { stage.cleanup() }
        try JSONArtifact.writeNew(configuration,to:stage.url.appendingPathComponent("configuration.json"))
        try JSONArtifact.writeNew(observations,to:stage.url.appendingPathComponent("observations.json"))
        try JSONArtifact.writeNew(selection,to:stage.url.appendingPathComponent("selection.json"))
        var metadata = source.metadata
        try require(metadata["koda_expert_pruning"] == nil,"Source already declares Koda expert pruning; resolve lineage explicitly")
        metadata["koda_expert_pruning"] = "experimental-weights-only; see report.json; " + shearsCredit
        var header: [String:Any] = ["__metadata__":metadata], offset = 0
        for name in source.tensors.keys.sorted() {
            let t = source.tensors[name]!, count = axes[name] == nil ? t.byteCount:t.byteCount/configuration.expertCount*configuration.keepCount
            var shape = t.shape; if let axis = axes[name] { shape[axis] = configuration.keepCount }
            header[name] = ["dtype":t.dtype,"shape":shape,"data_offsets":[offset,offset+count]]; offset += count
        }
        var bytes = try JSONSerialization.data(withJSONObject:header,options:[.sortedKeys,.withoutEscapingSlashes])
        while bytes.count%8 != 0 { bytes.append(0x20) }
        try require(bytes.count <= SafetensorsFile.maximumHeaderBytes,"Pruned tensor header exceeds bound")
        let target = stage.url.appendingPathComponent("experimental-weights.safetensors")
        try Data().write(to:target,options:.withoutOverwriting)
        let writer = try FileHandle(forWritingTo:target)
        do {
            var size = UInt64(bytes.count).littleEndian
            try withUnsafeBytes(of:&size) { try writer.write(contentsOf:Data($0)) }; try writer.write(contentsOf:bytes)
            for name in source.tensors.keys.sorted() { _ = try transfer(source.tensors[name]!,source:source,axis:axes[name],selection:selection,writer:writer) }
            try writer.synchronize(); try writer.close()
        } catch { try? writer.close(); throw error }
        let reopened = try SafetensorsFile(url:target)
        var files = [String:String]()
        for name in ["configuration.json","observations.json","selection.json","experimental-weights.safetensors"] { files[name] = try ArtifactHash.file(stage.url.appendingPathComponent(name)) }
        let report = ExpertPruningReport(schemaVersion:1,producer:"koda-expert-pruning-1;float64-reap-per-pick;explicit-byte-axes",credit:shearsCredit,sourceSHA256:sourceHash,configuration:configuration,selection:selection,tensorCount:source.tensors.count,sourceWeightBytes:source.fileByteCount-source.payloadOffset,outputWeightBytes:reopened.fileByteCount-reopened.payloadOffset,files:files,semantics:"Experimental weights-only bundle, not an accepted or runnable model checkpoint. Caller declares every expert-dependent tensor/axis including router, scales, bias and quantization state; the tool cannot prove architecture completeness or edit model configuration. IDs renumbered ascending, effective top-k clamped in the plan. Unlisted tensor payloads/dtypes/shapes unchanged. No precision conversion, inference, quality acceptance or healing of this checkpoint. Original model/data licensing remains separate. No automatic resume.")
        try JSONArtifact.writeNew(report,to:stage.url.appendingPathComponent("report.json"))
        _ = try verify(weights:weights,run:stage.url)
        try require(ArtifactHash.file(weights) == sourceHash,"Source weights changed during expert pruning")
        try stage.publish(); return report
    }
    @discardableResult public static func verify(weights: URL, run: URL) throws -> ExpertPruningReport {
        let report = try pruningLoad(ExpertPruningReport.self,from:run.appendingPathComponent("report.json"))
        try report.configuration.validate(); try report.selection.validate()
        try require(report.schemaVersion == 1 && report.producer == "koda-expert-pruning-1;float64-reap-per-pick;explicit-byte-axes" && report.credit == shearsCredit && pruningDigest(report.sourceSHA256) && ArtifactHash.file(weights) == report.sourceSHA256,"Invalid pruning report/source identity")
        let expected = Set(["configuration.json","observations.json","selection.json","experimental-weights.safetensors"])
        try require(Set(report.files.keys) == expected,"Invalid pruning file census")
        for (name,hash) in report.files { try require(ArtifactHash.file(run.appendingPathComponent(name)) == hash,"Changed pruning artifact: \(name)") }
        let config = try ExpertPruningConfiguration.load(from:run.appendingPathComponent("configuration.json")), observations = try pruningLoad([ExpertObservation].self,from:run.appendingPathComponent("observations.json"))
        let selection = try ExpertSelection(expertCount:config.expertCount,topK:config.topK,keepCount:config.keepCount,method:config.method,observations:observations)
        try require(config == report.configuration && selection == report.selection && selection == pruningLoad(ExpertSelection.self,from:run.appendingPathComponent("selection.json")),"Pruning statistics/keep-set replay differs")
        let source = try SafetensorsFile(url:weights), output = try SafetensorsFile(url:run.appendingPathComponent("experimental-weights.safetensors")), axes = try axes(config,source:source)
        var expectedMetadata = source.metadata
        try require(expectedMetadata["koda_expert_pruning"] == nil,"Source has unresolved pruning lineage")
        expectedMetadata["koda_expert_pruning"] = "experimental-weights-only; see report.json; " + shearsCredit
        try require(output.metadata == expectedMetadata,"Pruned metadata/attribution differs")
        try require(Set(source.tensors.keys) == Set(output.tensors.keys) && report.tensorCount == source.tensors.count && report.sourceWeightBytes == source.fileByteCount-source.payloadOffset && report.outputWeightBytes == output.fileByteCount-output.payloadOffset,"Pruned tensor census/size mismatch")
        for (name,tensor) in source.tensors {
            var shape = tensor.shape; if let axis = axes[name] { shape[axis] = config.keepCount }
            try require(output.tensors[name]!.shape == shape && output.tensors[name]!.dtype == tensor.dtype && output.payloadSHA256(of:name) == transfer(tensor,source:source,axis:axes[name],selection:selection,writer:nil),"Pruned tensor replay differs: \(name)")
        }
        try require(ArtifactHash.file(weights) == report.sourceSHA256,"Source weights changed during pruning replay")
        return report
    }
}
