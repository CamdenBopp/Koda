import Foundation
import Darwin
import Koda
import MLX
import MLXNN
import MLXLLM
import MLXLMCommon

final class SemanticCaptureControl: @unchecked Sendable {
    let quantity: SemanticQuantity
    let positions: [Int]
    let tokens: Int
    private let owner = pthread_self(), lock = NSLock()
    private var count = 0
    private var failure: (any Error)?
    private(set) var shape = [Int](), dtype = "", values = [Float]()
    init(quantity: SemanticQuantity, positions: [Int], tokens: Int) { self.quantity = quantity; self.positions = positions; self.tokens = tokens }
    func observe(_ array: MLXArray) {
        lock.lock(); defer { lock.unlock() }
        guard failure == nil else { return }
        do {
            try require(pthread_equal(owner,pthread_self()) != 0,"Cross-thread semantic observation unsupported")
            try Task.checkCancellation(); count += 1; try require(count == 1,"Semantic site invoked more than once in prefill")
            let rank = quantity.isResidual ? 3:4
            try require(!positions.isEmpty && positions == positions.sorted() && Set(positions).count == positions.count && positions.allSatisfy { $0 >= 0 && $0 < tokens },"Invalid semantic observer positions")
            try require(array.ndim == rank && array.shape[0] == 1 && array.shape[rank-2] == tokens && array.shape.allSatisfy { $0 > 0 },"Unexpected semantic tensor axes")
            let heads = quantity.isResidual ? 1:array.shape[1]
            let (rows,o1) = heads.multipliedReportingOverflow(by:positions.count)
            let (elements,o2) = rows.multipliedReportingOverflow(by:array.shape[rank-1])
            try require(!o1 && !o2 && elements <= 8*1024*1024/4,"Semantic capture exceeds 8 MiB")
            shape = array.shape; dtype = String(describing:array.dtype)
            if positions == Array(0..<tokens) { values = array.asArray(Float.self) }
            else if quantity.isResidual { values = positions.flatMap { array[0,$0].asArray(Float.self) } }
            else { values = (0..<heads).flatMap { h in positions.flatMap { array[0,h,$0].asArray(Float.self) } } }
            try require(values.allSatisfy(\.isFinite),"Nonfinite semantic values")
        } catch { failure = error }
    }
    func check() throws { if let failure { throw failure }; try Task.checkCancellation(); try require(count == 1,"Semantic observation site was not executed") }
}
private final class ObservedResidualNorm: RMSNorm {
    let control: SemanticCaptureControl
    init(_ original: RMSNorm, _ control: SemanticCaptureControl) {
        self.control = control
        super.init(dimensions:original.weight.shape[0],eps:original.eps)
        update(parameters:original.parameters()); train(original.training)
        if !original.noGrad().isEmpty { freeze(keys:Array(original.noGrad())) }
    }
    override func callAsFunction(_ x: MLXArray) -> MLXArray { control.observe(x); return super.callAsFunction(x) }
}
func withObservedResidualNorm<T>(_ model: Module, path: String, control: SemanticCaptureControl, body: () throws -> T) throws -> T {
    guard let original = try traceRegistry(model).first(where: { $0.0 == path })?.1 as? RMSNorm, Swift.type(of:original) == RMSNorm.self else { throw KodaError.invalid("Semantic norm site unavailable/unsupported") }
    return try withReplacement(model,path:path,replacement:ObservedResidualNorm(original,control),body:body)
}

final class ObservedAttentionCache: KVCacheAttentionProtocol {
    var base: any KVCache
    let quantity: SemanticQuantity
    let control: SemanticCaptureControl?
    let patch: AttentionContextPatchControl?
    init(base: any KVCache, quantity: SemanticQuantity, control: SemanticCaptureControl?, patch: AttentionContextPatchControl? = nil) { self.base = base; self.quantity = quantity; self.control = control; self.patch = patch }
    var offset: Int { base.offset }
    var ropeOffset: RoPEOffset { base.ropeOffset }
    var maxSize: Int? { base.maxSize }
    var evictedTokenCount: Int { base.evictedTokenCount }
    var state: [MLXArray] { get { base.state } set { base.state = newValue } }
    var metaState: [String] { get { base.metaState } set { base.metaState = newValue } }
    static var serializedClassName: String? { nil }
    static func restore(state: [MLXArray], metaState: [String]) throws -> any KVCache { throw KodaError.invalid("Semantic instrumentation caches are not persistent") }
    var isTrimmable: Bool { base.isTrimmable }
    var maxTrimCount: Int { base.maxTrimCount }
    func isTrimmable(after positions: Int) -> Bool { base.isTrimmable(after:positions) }
    func trim(_ n: Int) -> Int { base.trim(n) }
    func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode { base.makeMask(n:n,windowSize:windowSize,returnArray:returnArray) }
    func copy() -> any KVCache { ObservedAttentionCache(base:base.copy(),quantity:quantity,control:control,patch:patch) }
    func prepare(lengths: [Int]?) { base.prepare(lengths:lengths) }
    func prepare(lengths: MLXArray?) { base.prepare(lengths:lengths) }
    func finalize() { base.finalize() }
    func innerState() -> [MLXArray] { base.innerState() }
    func update(keys: MLXArray, values: MLXArray) -> (MLXArray,MLXArray) { base.update(keys:keys,values:values) }
    func updateAndAttend(queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float, mask: MLXFast.ScaledDotProductAttentionMaskMode) -> MLXArray {
        switch quantity {
        case .rotatedQueries: control?.observe(queries)
        case .rotatedKeys: control?.observe(keys)
        case .attentionValues: control?.observe(values)
        default: break
        }
        let output = attentionWithCacheUpdate(queries:queries,keys:keys,values:values,cache:base,scale:scale,mask:mask)
        if quantity == .attentionContext { control?.observe(output); return patch?.apply(output) ?? output }
        return output
    }
}
public struct NativeSemanticCapture: Codable, Sendable {
    public let snapshot: SemanticSnapshot
    public let wrapperParity: TraceParityEvidence
    public let restorationParity: TraceParityEvidence
    public let elapsedSeconds: Double
    public var tokenDisplays: [String]? = nil
    public func validate() throws {
        try snapshot.validate(); try wrapperParity.validate(); try restorationParity.validate()
        try require(wrapperParity.positions == snapshot.inputTokenIDs.count && restorationParity.positions == snapshot.inputTokenIDs.count && wrapperParity.maximumError <= 1e-4 && restorationParity.maximumError <= 1e-4,"Semantic observer changed model logits")
        if let tokenDisplays { try require(tokenDisplays.count == snapshot.inputTokenIDs.count && tokenDisplays.allSatisfy { $0.utf8.count <= 4096 },"Semantic display token census/budget mismatch") }
    }
    public func writeNew(to url: URL) throws {
        try validate(); try require(JSONArtifact.encode(self).count <= 64*1024*1024,"Semantic JSON exceeds 64 MiB")
        try JSONArtifact.writeNew(self,to:url)
    }
}
extension NativeExperiment {
    public static func captureSemantic(directory: URL, quantity: SemanticQuantity, layer: Int, prompt: String, positions: [Int]? = nil, includeTokenDisplays: Bool = false) async throws -> NativeSemanticCapture {
        let directory = try localModelDirectory(directory), started = Date(), hashes = try localArtifactHashes(directory)
        try require(!prompt.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty && prompt.utf8.count <= 16384,"Invalid semantic prompt")
        let raw = try JSONSerialization.jsonObject(with:JSONArtifact.readData(from:directory.appendingPathComponent("config.json"),maximumBytes:1024*1024)) as? [String:Any]
        guard let type = raw?["model_type"] as? String, ["llama","qwen2"].contains(type), let layers = raw?["num_hidden_layers"] as? Int, let hidden = raw?["hidden_size"] as? Int, let heads = raw?["num_attention_heads"] as? Int, let kvHeads = raw?["num_key_value_heads"] as? Int else { throw KodaError.invalid("Semantic adapter requires a scoped dense Llama/Qwen2 configuration") }
        try require((1...1024).contains(layers) && layer >= 0 && layer < layers && hidden > 0 && heads > 0 && kvHeads > 0 && heads%kvHeads == 0,"Invalid semantic layer/head configuration")
        if quantity == .residualPostMLP { try require(layer+1 < layers,"Last post-MLP residual requires an unsupported final-norm hook") }
        let container = try await LLMModelFactory.shared.loadContainer(from:directory,using:LocalTokenizerLoader())
        let result = try await container.perform { context in
            try require((type == "llama" && context.model is LlamaModel) || (type == "qwen2" && context.model is Qwen2Model),"Semantic runtime/configuration family mismatch")
            let ids = context.tokenizer.encode(text:prompt,addSpecialTokens:true)
            try require(ids.count <= 256,"Semantic prompt exceeds 256 tokens"); try validateActivationTokens(ids,vocabulary:activationVocabulary(context))
            let selected = positions?.sorted() ?? Array(ids.indices)
            try require(!selected.isEmpty && Set(selected).count == selected.count && selected.allSatisfy { ids.indices.contains($0) },"Invalid semantic token positions")
            let control = SemanticCaptureControl(quantity:quantity,positions:selected,tokens:ids.count)
            func forward(cache: [any KVCache]? = nil) throws -> MLXArray {
                try Task.checkCancellation()
                let output = context.model(LMInput.Text(tokens:MLXArray(ids).expandedDimensions(axis:0)),cache:cache,state:nil).logits
                try require(output.nbytes <= 256*1024*1024,"Semantic logits exceed budget"); eval(output); return output
            }
            let baseline = try forward(), observed: MLXArray
            if quantity.isResidual {
                let path: String
                switch quantity {
                case .residualPreAttention: path = "model.layers.\(layer).input_layernorm"
                case .residualPostAttention: path = "model.layers.\(layer).post_attention_layernorm"
                default: path = "model.layers.\(layer+1).input_layernorm"
                }
                observed = try withObservedResidualNorm(context.model,path:path,control:control) { try forward() }
            } else {
                var caches = try context.model.newCache(parameters:nil)
                try require(caches.count == layers && caches.allSatisfy { $0.offset == 0 && $0.maxSize == nil },"Semantic attention requires fresh append-only layer caches")
                caches[layer] = ObservedAttentionCache(base:caches[layer],quantity:quantity,control:control)
                observed = try forward(cache:caches)
                try require(caches.allSatisfy { $0.offset == ids.count },"Semantic attention cache timeline mismatch")
            }
            try control.check()
            let expectedHeads = [.rotatedQueries,.attentionContext].contains(quantity) ? heads : kvHeads
            try require(quantity.isResidual ? control.shape[2] == hidden : control.shape[1] == expectedHeads,"Semantic feature/head count mismatch")
            let wrapper = try allPositionTraceParity(observed,baseline), restored = try allPositionTraceParity(forward(),baseline)
            let snapshot = try SemanticSnapshot(modelArtifacts:hashes,producer:"koda-semantic-observation-1;\(activationProducer)",modelType:type,layer:layer,quantity:quantity,source:quantity.isResidual ? "runtime-norm-input":"runtime-cache-attention",prompt:prompt,inputTokenIDs:ids,originalShape:control.shape,dtype:control.dtype,positions:selected,values:control.values)
            var capture = NativeSemanticCapture(snapshot:snapshot,wrapperParity:wrapper,restorationParity:restored,elapsedSeconds:Date().timeIntervalSince(started))
            if includeTokenDisplays { capture.tokenDisplays = ids.map { context.tokenizer.decode(tokenIds:[$0],skipSpecialTokens:false) } }
            try capture.validate(); return capture
        }
        try require(localArtifactHashes(directory) == hashes,"Model changed during semantic observation"); return result
    }
}
