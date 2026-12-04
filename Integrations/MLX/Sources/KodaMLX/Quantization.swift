import Foundation
import Koda
import MLX
import MLXNN
import MLXLLM
import MLXLMCommon

public struct QuantizedCheckpoint: Codable, Sendable {
    public let schemaVersion: Int
    public let sourceArtifactSHA256: [String:String]
    public let outputArtifactSHA256: [String:String]
    public let bits: Int
    public let groupSize: Int
    public let mode: String
    public let quantizedModulePaths: [String]
    public let tensorCount: Int
    public let sourceWeightBytes: UInt64
    public let outputWeightBytes: UInt64
    public let reloadMaximumLogitError: Double
    public let probeTokenIDs: [Int]
    public let producer: String
}
extension NativeExperiment {
    /// A complete MLX-layout checkpoint conversion, not a behavioral acceptance claim.
    public static func quantizeCheckpoint(directory: URL, output: URL, bits: Int = 4, groupSize: Int = 64, licenseFile: URL? = nil) async throws -> QuantizedCheckpoint {
        let directory = try localModelDirectory(directory), manager = FileManager.default
        try require([4,8].contains(bits) && [32,64,128].contains(groupSize),"Unsupported quantization settings")
        let hashes = try localArtifactHashes(directory)
        let weights = try manager.contentsOfDirectory(at:directory,includingPropertiesForKeys:nil).filter { $0.pathExtension == "safetensors" }
        try require(weights.count == 1 && !manager.fileExists(atPath:directory.appendingPathComponent("model.safetensors.index.json").path),"Initial quantization converter requires a single-file complete dense checkpoint")
        let configURL = directory.appendingPathComponent("config.json")
        guard var config = try JSONSerialization.jsonObject(with:JSONArtifact.readData(from:configURL,maximumBytes:1024*1024)) as? [String:Any], let family = config["model_type"] as? String, ["llama","qwen2"].contains(family), config["quantization"] == nil else { throw KodaError.invalid("Conversion requires dense Llama/Qwen2 config") }
        let stage = try StagingDirectory(destination:output,kind:"checkpoint-quantization"); defer { stage.cleanup() }; let staging = stage.url
        let container = try await LLMModelFactory.shared.loadContainer(from:directory,using:LocalTokenizerLoader())
        let probeText = "The capital of France is"
        let converted = try await container.perform { context in
            let registry = try traceRegistry(context.model)
            let selected = registry.compactMap { path,module -> String? in
                guard Swift.type(of:module) == Linear.self, let linear = module as? Linear, !path.contains("lm_head"), linear.weight.ndim == 2, linear.weight.shape[1]%groupSize == 0 else { return nil }
                return path
            }.sorted()
            try require(!selected.isEmpty,"No compatible dense Linear matrices to quantize")
            let wanted = Set(selected)
            quantize(model:context.model,groupSize:groupSize,bits:bits,mode:.affine,filter: { path,_ in wanted.contains(path) })
            try context.model.prepare()
            let actual = try traceRegistry(context.model).compactMap { path,module in module is QuantizedLinear ? path : nil }.sorted()
            try require(actual == selected,"Quantization module subset mismatch")
            let arrays = Dictionary(uniqueKeysWithValues:context.model.parameters().flattened())
            try save(arrays:arrays,metadata:["koda.transformation":"affine-linear-quantization","koda.bits":String(bits),"koda.groupSize":String(groupSize)],url:staging.appendingPathComponent("model.safetensors"))
            let ids = context.tokenizer.encode(text:probeText,addSpecialTokens:true)
            try validateActivationTokens(ids,vocabulary:activationVocabulary(context))
            let logits = context.model(LMInput.Text(tokens:MLXArray(ids).expandedDimensions(axis:0)),cache:nil,state:nil).logits
            try require(logits.size <= 32*1024*1024/4,"Quantization reload probe exceeds 32 MiB")
            let values = logits.asArray(Float.self)
            try require(values.allSatisfy(\.isFinite),"Nonfinite quantized probe")
            return (selected,arrays.count,ids,logits.shape,values)
        }
        let sourceAssets = try manager.contentsOfDirectory(at:directory,includingPropertiesForKeys:[.isRegularFileKey,.isSymbolicLinkKey])
        for asset in sourceAssets where asset.pathExtension != "safetensors" && asset.lastPathComponent != "config.json" && asset.lastPathComponent != "pinned-tree.json" && asset.lastPathComponent != "koda-manifest.json" {
            let kind = try asset.resourceValues(forKeys:[.isRegularFileKey,.isSymbolicLinkKey])
            try require(kind.isRegularFile == true && kind.isSymbolicLink != true,"Unsafe model asset during quantization")
            try require(["json","txt","md","model"].contains(asset.pathExtension) || ["LICENSE","NOTICE"].contains(asset.lastPathComponent),"Unexpected non-data model asset")
            try manager.copyItem(at:asset,to:staging.appendingPathComponent(asset.lastPathComponent))
        }
        if !manager.fileExists(atPath:staging.appendingPathComponent("LICENSE").path) {
            guard let licenseFile else { throw KodaError.invalid("Complete conversion requires the original license or explicit --license file") }
            try manager.copyItem(at:licenseFile,to:staging.appendingPathComponent("LICENSE"))
        }
        config["quantization"] = ["group_size":groupSize,"bits":bits,"mode":"affine"]
        try JSONSerialization.data(withJSONObject:config,options:[.sortedKeys,.prettyPrinted,.withoutEscapingSlashes]).write(to:staging.appendingPathComponent("config.json"),options:.atomic)
        let modifications = "Derived from local \(family) checkpoint. Koda locally quantized the listed Linear matrices to affine \(bits)-bit groups of \(groupSize); embeddings/output heads remain dense. Original model attribution and license are retained. See koda-quantization.json for exact source hashes and converted module paths. This is not a behavioral acceptance decision.\n"
        try Data(modifications.utf8).write(to:staging.appendingPathComponent("KODA-MODIFICATIONS.md"),options:.atomic)
        let reloaded = try await LLMModelFactory.shared.loadContainer(from:staging,using:LocalTokenizerLoader())
        let reloadError = try await reloaded.perform { context in
            try require(context.tokenizer.encode(text:probeText,addSpecialTokens:true) == converted.2,"Quantization tokenizer changed")
            let logits = context.model(LMInput.Text(tokens:MLXArray(converted.2).expandedDimensions(axis:0)),cache:nil,state:nil).logits
            let reference = MLXArray(converted.4,converted.3).asType(logits.dtype)
            return try allPositionTraceParity(logits,reference).maximumError
        }
        try require(reloadError <= 1e-4 && localArtifactHashes(directory) == hashes,"Quantized checkpoint reload/source integrity failed")
        let sourceBytes = try weights[0].resourceValues(forKeys:[.fileSizeKey]).fileSize!, resultBytes = try staging.appendingPathComponent("model.safetensors").resourceValues(forKeys:[.fileSizeKey]).fileSize!
        let result = QuantizedCheckpoint(schemaVersion:1,sourceArtifactSHA256:hashes,outputArtifactSHA256:try localArtifactHashes(staging),bits:bits,groupSize:groupSize,mode:"affine",quantizedModulePaths:converted.0,tensorCount:converted.1,sourceWeightBytes:UInt64(sourceBytes),outputWeightBytes:UInt64(resultBytes),reloadMaximumLogitError:reloadError,probeTokenIDs:converted.2,producer:"koda-complete-quantization-1;\(activationProducer)")
        try JSONArtifact.write(result,to:staging.appendingPathComponent("koda-quantization.json"))
        try stage.publish(); return result
    }
}
