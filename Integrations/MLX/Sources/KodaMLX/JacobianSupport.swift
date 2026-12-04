import Foundation
import Darwin
import Koda
import MLX
import MLXNN
import MLXLMCommon

let jspaceProducer = "koda-jspace-vjp-1;float32-parameters;nil-cache;post-block;\(activationProducer)"

/// Connected arrays only. Host conversion is forbidden until differentiation ends.
final class ConnectedResidualCapture {
    let layers: [Int], shape: [Int]
    private let owner = pthread_self()
    var perturbations = [Int:MLXArray]()
    private(set) var normInputs = [Int:MLXArray](), branchOutputs = [Int:MLXArray]()
    private var counts = [String:Int](), failure: String?
    init(layers: [Int], shape: [Int]) { self.layers = layers; self.shape = shape }
    func begin(_ perturbations: [Int:MLXArray]) {
        self.perturbations = perturbations; normInputs = [:]; branchOutputs = [:]; counts = [:]; failure = nil
    }
    func observe(_ value: MLXArray, layer: Int, normInput: Bool) {
        let key = "\(layer):\(normInput)"; counts[key,default:0] += 1
        if pthread_equal(owner,pthread_self()) == 0 || value.shape != shape || value.dtype != .float32 || counts[key] != 1 { failure = "Connected residual capture thread/shape/dtype/call mismatch"; return }
        if normInput { normInputs[layer] = value } else { branchOutputs[layer] = value }
    }
    func residual(_ layer: Int) -> MLXArray {
        guard let mid = normInputs[layer], let branch = branchOutputs[layer] else { failure = "Missing connected post-block residual"; return MLXArray.zeros(shape,dtype:.float32) }
        return mid+branch
    }
    func check() throws {
        if let failure { throw KodaError.invalid(failure) }
        try require(layers.allSatisfy { normInputs[$0] != nil && branchOutputs[$0] != nil },"Incomplete connected residual capture")
        try Task.checkCancellation()
    }
}
final class JacobianObservedNorm: RMSNorm {
    let capture: ConnectedResidualCapture, layer: Int
    init(_ original: RMSNorm, capture: ConnectedResidualCapture, layer: Int) {
        self.capture = capture; self.layer = layer; super.init(dimensions:original.weight.shape[0],eps:original.eps)
        update(parameters:original.parameters()); train(original.training)
        if !original.noGrad().isEmpty { freeze(keys:Array(original.noGrad())) }
    }
    override func callAsFunction(_ x: MLXArray) -> MLXArray { capture.observe(x,layer:layer,normInput:true); return super.callAsFunction(x) }
}
final class JacobianPerturbedWriter: Linear {
    let capture: ConnectedResidualCapture, layer: Int
    init(_ original: Linear, capture: ConnectedResidualCapture, layer: Int) {
        self.capture = capture; self.layer = layer; super.init(weight:original.weight,bias:original.bias); train(original.training)
        if !original.noGrad().isEmpty { freeze(keys:Array(original.noGrad())) }
    }
    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let base = super.callAsFunction(x), value = capture.perturbations[layer].map { base+$0 } ?? base
        capture.observe(value,layer:layer,normInput:false); return value
    }
}
final class NativeJacobianBridge {
    let model: any LanguageModel
    let sources: [Int], target: Int, width: Int, tokenIDs: [Int]
    let capture: ConnectedResidualCapture
    let norm: RMSNorm, embedding: Embedding, head: Linear?
    let replacements: [String:Module]
    private(set) var logits: MLXArray?
    init(model: any LanguageModel, sources: [Int], target: Int, width: Int, tokenIDs: [Int], tied: Bool) throws {
        self.model = model; self.sources = sources; self.target = target; self.width = width; self.tokenIDs = tokenIDs
        let layers = Array(Set(sources+[target])).sorted(), registry = Dictionary(uniqueKeysWithValues:try traceRegistry(model))
        capture = ConnectedResidualCapture(layers:layers,shape:[1,tokenIDs.count,width])
        guard let norm = registry["model.norm"] as? RMSNorm, type(of:norm) == RMSNorm.self, let embedding = registry["model.embed_tokens"] as? Embedding, type(of:embedding) == Embedding.self else { throw KodaError.invalid("J-space requires registered ordinary final RMSNorm and embedding") }
        self.norm = norm; self.embedding = embedding
        if tied { head = nil } else {
            guard let linear = registry["lm_head"] as? Linear, type(of:linear) == Linear.self else { throw KodaError.invalid("J-space requires ordinary dense output head") }; head = linear
        }
        try require(norm.weight.shape == [width] && embedding.weight.ndim == 2 && embedding.weight.shape[1] == width && (head == nil || head!.weight.shape == embedding.weight.shape),"J-space decoder dimensions differ from residual/vocabulary")
        var changes = [String:Module]()
        for layer in layers {
            let prefix = "model.layers.\(layer)"
            guard let middle = registry[prefix+".post_attention_layernorm"] as? RMSNorm, type(of:middle) == RMSNorm.self, let writer = registry[prefix+".mlp.down_proj"] as? Linear, type(of:writer) == Linear.self else { throw KodaError.invalid("J-space post-block bridge requires reviewed dense norm/MLP sites") }
            changes[prefix+".post_attention_layernorm"] = JacobianObservedNorm(middle,capture:capture,layer:layer)
            changes[prefix+".mlp.down_proj"] = JacobianPerturbedWriter(writer,capture:capture,layer:layer)
        }
        replacements = changes
    }
    func forward(_ deltas: [MLXArray]) -> [MLXArray] {
        capture.begin(Dictionary(uniqueKeysWithValues:zip(sources,deltas)))
        let output = model(LMInput.Text(tokens:MLXArray(tokenIDs).expandedDimensions(axis:0)),cache:nil,state:nil)
        logits = output.logits
        return [capture.residual(target)]
    }
    func decode(_ residual: MLXArray) -> MLXArray {
        let normalized = norm(residual)
        return head.map { $0(normalized) } ?? embedding.asLinear(normalized)
    }
    func zeros() -> [MLXArray] { sources.map { _ in MLXArray.zeros([1,tokenIDs.count,width],dtype:.float32) } }
    func release() { logits = nil; capture.begin([:]) }
}

func promoteJacobianParameters(_ model: Module) throws -> [String:String] {
    let original = model.parameters().flattened()
    try require(!original.isEmpty && original.count <= 16384 && original.allSatisfy { [.float16,.bfloat16,.float32].contains($0.1.dtype) },"J-space fitting requires unquantized real floating parameters")
    let count = original.reduce(Int64(0)) { $0+Int64($1.1.size) }
    try require(count <= 600_000_000,"Float32 J-space model exceeds 2.4 GB parameter admission budget")
    let types = Dictionary(uniqueKeysWithValues:original.map { ($0.0,String(describing:$0.1.dtype)) })
    let promoted = model.parameters().mapValues { $0.asType(.float32) }
    try checkedEval(promoted); try model.update(parameters:promoted,verify:.all); try checkedEval(model)
    try require(model.parameters().flattened().allSatisfy { $0.1.dtype == .float32 },"J-space parameter promotion incomplete")
    return types
}

/// Output-coordinate row, with valid target cotangents summed and valid sources averaged.
func jacobianRows(bridge: NativeJacobianBridge, outputCoordinate: Int, skipFirst: Int) throws -> [[Float]] {
    defer { bridge.release() }
    let count = bridge.tokenIDs.count, width = bridge.width
    try require((0..<width).contains(outputCoordinate) && skipFirst >= 0 && count > skipFirst+1,"Invalid Jacobian estimator coordinate/mask")
    try Task.checkCancellation()
    var values = [Float](repeating:0,count:count*width)
    for position in skipFirst..<(count-1) { values[position*width+outputCoordinate] = 1 }
    let cotangent = MLXArray(values,[1,count,width])
    let (_,gradients) = try withError { vjp({ bridge.forward($0) },primals:bridge.zeros(),cotangents:[cotangent]) }
    try bridge.capture.check()
    let rows = gradients.map { MLX.mean($0[0,skipFirst..<(count-1)],axis:0) }
    try checkedEval(rows); try Task.checkCancellation()
    return try rows.map { row in let data = row.asArray(Float.self); try require(data.count == width && data.allSatisfy(\.isFinite),"Invalid Jacobian VJP row"); return data }
}
