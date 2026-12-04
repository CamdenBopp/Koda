import Foundation
import Koda
import MLX
import MLXNN
import MLXLLM
import MLXLMCommon

struct JSpaceAdmission {
    let directory: URL, artifacts: [String:String], family: String, width: Int, vocabulary: Int, layers: Int, tied: Bool
    init(directory: URL) throws {
        self.directory = try localModelDirectory(directory); artifacts = try localArtifactHashes(self.directory)
        guard let raw = try JSONSerialization.jsonObject(with:JSONArtifact.readData(from:self.directory.appendingPathComponent("config.json"),maximumBytes:1024*1024)) as? [String:Any], let family = raw["model_type"] as? String, ["llama","qwen2"].contains(family), let width = raw["hidden_size"] as? Int, let vocabulary = raw["vocab_size"] as? Int, let layers = raw["num_hidden_layers"] as? Int, let heads = raw["num_attention_heads"] as? Int, let kv = raw["num_key_value_heads"] as? Int, let intermediate = raw["intermediate_size"] as? Int else { throw KodaError.invalid("J-space requires reviewed dense Llama/Qwen2 configuration") }
        try require((1...1024).contains(width) && (2...262144).contains(vocabulary) && (2...128).contains(layers) && heads > 0 && kv > 0 && heads%kv == 0 && width%heads == 0,"Invalid bounded J-space architecture dimensions")
        try require((1...8192).contains(intermediate),"J-space intermediate width exceeds admission budget")
        let tied = raw["tie_word_embeddings"] as? Bool ?? false
        let perLayer = 2*width*width+2*width*(width/heads)*kv+3*width*intermediate+16*width
        try require(vocabulary*width*(tied ? 1:2)+layers*perLayer <= 600_000_000,"J-space Float32 parameter estimate exceeds 2.4 GB admission budget")
        for key in ["rope_scaling","quantization","quantization_config","final_logit_softcapping"] { try require(raw[key] == nil || raw[key] is NSNull,"Unsupported J-space architecture modifier: \(key)") }
        if let head = raw["head_dim"] as? Int { try require(head == width/heads,"J-space explicit head dimension differs") }
        self.family = family; self.width = width; self.vocabulary = vocabulary; self.layers = layers; self.tied = tied
    }
    func binding(modelID: String) -> JSpaceBinding { JSpaceBinding(modelID:modelID,artifacts:artifacts,architecture:family,width:width,vocabulary:vocabulary,layerCount:layers,compute:"all-real-parameters-float32;raw-text-special-tokens;nil-cache",decoder:tied ? "rmsnorm+tied-embedding":"rmsnorm+dense-head",producer:jspaceProducer) }
    func admit(_ context: ModelContext) throws {
        try require((family == "llama" && context.model is LlamaModel) || (family == "qwen2" && context.model is Qwen2Model),"J-space configuration/runtime mismatch")
        try require(activationVocabulary(context) == vocabulary,"J-space vocabulary mismatch")
        let registry = Dictionary(uniqueKeysWithValues:try traceRegistry(context.model))
        for layer in 0..<layers { try require(registry["model.layers.\(layer).mlp.down_proj"] is Linear && registry["model.layers.\(layer).post_attention_layernorm"] is RMSNorm,"Missing contiguous J-space residual blocks") }
    }
}
public struct JSpaceDerivativeEvidence: Codable, Sendable {
    public let layer: Int
    public let seed: UInt64
    public let analytic: Double
    public let steps: [Double]
    public let finiteDifferences: [Double]
    public let absoluteTolerance: Double
    public let relativeTolerance: Double
    public var passed: Bool { analytic.isFinite && steps == [0.02,0.01] && finiteDifferences.count == 2 && absoluteTolerance == 0.005 && relativeTolerance == 0.03 && finiteDifferences.allSatisfy { $0.isFinite && abs($0-analytic) <= absoluteTolerance+relativeTolerance*abs(analytic) } }
}
public struct NativeJSpaceProbe: Codable, Sendable {
    public let binding: JSpaceBinding
    public let inputTokenIDs: [Int]
    public let skipFirst: Int
    public let sourceLayers: [Int]
    public let wrapperParity: TraceParityEvidence
    public let decoderParity: TraceParityEvidence
    public let restorationParity: TraceParityEvidence
    public let derivativeChecks: [JSpaceDerivativeEvidence]
    public let maximumCausalityError: Double
    public let elapsedSeconds: Double
    public var passed: Bool {
        do {
            try binding.validate()
            try require((1...4).contains(sourceLayers.count) && sourceLayers == sourceLayers.sorted() && Set(sourceLayers).count == sourceLayers.count && sourceLayers.allSatisfy { $0 >= 0 && $0 < binding.layerCount-1 } && (1...64).contains(inputTokenIDs.count) && inputTokenIDs.allSatisfy { (0..<binding.vocabulary).contains($0) } && skipFirst >= 0 && inputTokenIDs.count > skipFirst+2 && elapsedSeconds.isFinite && elapsedSeconds >= 0,"Invalid J-space probe identity")
            for parity in [wrapperParity,decoderParity,restorationParity] { try parity.validate(); try require(parity.positions == inputTokenIDs.count && parity.vocabulary == binding.vocabulary,"J-space probe layout mismatch") }
            return derivativeChecks.map(\.layer) == sourceLayers && derivativeChecks.allSatisfy(\.passed) && maximumCausalityError.isFinite && (0...1e-7).contains(maximumCausalityError) && [wrapperParity,decoderParity,restorationParity].allSatisfy { $0.maximumError <= 1e-5 }
        } catch { return false }
    }
}
func jspaceDirectionalChecks(_ bridge: NativeJacobianBridge, skipFirst: Int, seed: UInt64) throws -> ([JSpaceDerivativeEvidence],Double) {
    defer { bridge.release() }
    let width = bridge.width, count = bridge.tokenIDs.count, valid = skipFirst..<(count-1), m = Float(valid.count)
    try require(valid.count >= 2,"J-space derivative probes need two valid positions")
    var rng = SeededRandom(seed:seed)
    let u = try Numerics.unit((0..<width).map { _ in rng.normal() }), v = try Numerics.unit((0..<width).map { _ in rng.normal() })
    var seedValues = [Float](repeating:0,count:count*width), delta = seedValues
    for p in valid { for j in 0..<width { seedValues[p*width+j] = Float(u[j])/m; delta[p*width+j] = Float(v[j]) } }
    let (_,gradients) = try withError { vjp({ bridge.forward($0) },primals:bridge.zeros(),cotangents:[MLXArray(seedValues,[1,count,width])]) }
    try bridge.capture.check(); try checkedEval(gradients)
    let derivatives = gradients.map { g in let values = g.asArray(Float.self); return valid.reduce(0.0) { sum,p in sum+(0..<width).reduce(0.0) { $0+Double(values[p*width+$1])*Double(Float(v[$1])) } } }
    var evidence = [JSpaceDerivativeEvidence]()
    let direction = MLXArray(delta,[1,count,width]), steps: [Double] = [0.02,0.01]
    func objective(_ arrays: [MLXArray]) throws -> Double {
        let residual = try withError { bridge.forward(arrays)[0] }; try bridge.capture.check(); try checkedEval(residual)
        let values = residual.asArray(Float.self)
        return valid.reduce(0.0) { sum,p in sum+(0..<width).reduce(0.0) { $0+Double(values[p*width+$1])*Double(Float(u[$1]))/Double(m) } }
    }
    for (index,layer) in bridge.sources.enumerated() {
        var differences = [Double]()
        for step in steps {
            try Task.checkCancellation(); var plus = bridge.zeros(), minus = bridge.zeros()
            plus[index] = direction*Float(step); minus[index] = direction*Float(-step)
            differences.append(try (objective(plus)-objective(minus))/(2*step))
        }
        evidence.append(JSpaceDerivativeEvidence(layer:layer,seed:seed,analytic:derivatives[index],steps:steps,finiteDifferences:differences,absoluteTolerance:0.005,relativeTolerance:0.03))
    }
    var causalSeed = [Float](repeating:0,count:count*width); causalSeed[skipFirst*width] = 1
    let (_,causal) = try withError { vjp({ bridge.forward($0) },primals:bridge.zeros(),cotangents:[MLXArray(causalSeed,[1,count,width])]) }
    try bridge.capture.check(); try checkedEval(causal)
    let causalityError = causal.map { gradient in gradient[0,(skipFirst+1)..<count].asArray(Float.self).map { abs(Double($0)) }.max() ?? 0 }.max() ?? 0
    return (evidence,causalityError)
}
extension NativeExperiment {
    public static func probeJSpace(directory: URL, modelID: String, prompt: String, sources: [Int], skipFirst: Int) async throws -> NativeJSpaceProbe {
        let admission = try JSpaceAdmission(directory:directory), start = Date()
        try require((1...4).contains(sources.count) && sources == sources.sorted() && Set(sources).count == sources.count && sources.allSatisfy { $0 >= 0 && $0 < admission.layers-1 } && skipFirst >= 0 && skipFirst < 62 && prompt.utf8.count <= 16384,"Invalid J-space probe settings")
        let binding = admission.binding(modelID:modelID); try binding.validate()
        let container = try await LLMModelFactory.shared.loadContainer(from:admission.directory,using:LocalTokenizerLoader())
        let result = try await container.perform { context in
            try admission.admit(context); _ = try promoteJacobianParameters(context.model)
            let ids = context.tokenizer.encode(text:prompt,addSpecialTokens:true)
            try require(ids.count <= 64 && ids.count > skipFirst+2,"J-space probe prefix outside bounds"); try validateActivationTokens(ids,vocabulary:admission.vocabulary)
            let baseline = context.model(LMInput.Text(tokens:MLXArray(ids).expandedDimensions(axis:0)),cache:nil,state:nil).logits; try checkedEval(baseline)
            let bridge = try NativeJacobianBridge(model:context.model,sources:sources,target:admission.layers-1,width:admission.width,tokenIDs:ids,tied:admission.tied)
            let evidence = try withRegisteredReplacements(context.model,requested:bridge.replacements) {
                let residual = bridge.forward(bridge.zeros())[0]; try bridge.capture.check()
                let actual = bridge.logits!, decoded = bridge.decode(residual); try checkedEval(actual,decoded)
                let parity = try allPositionTraceParity(actual,baseline), decoder = try allPositionTraceParity(decoded,actual)
                let (derivatives,causality) = try jspaceDirectionalChecks(bridge,skipFirst:skipFirst,seed:907)
                return (parity,decoder,derivatives,causality)
            }
            let restored = context.model(LMInput.Text(tokens:MLXArray(ids).expandedDimensions(axis:0)),cache:nil,state:nil).logits
            return NativeJSpaceProbe(binding:binding,inputTokenIDs:ids,skipFirst:skipFirst,sourceLayers:sources,wrapperParity:evidence.0,decoderParity:evidence.1,restorationParity:try allPositionTraceParity(restored,baseline),derivativeChecks:evidence.2,maximumCausalityError:evidence.3,elapsedSeconds:Date().timeIntervalSince(start))
        }
        try require(localArtifactHashes(admission.directory) == admission.artifacts,"J-space source files changed during probe")
        return result
    }
}
