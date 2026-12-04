import Foundation
import Darwin
import Koda
import MLX
import MLXLMCommon
import MLXLLM

let attentionContextProducer = "koda-attention-context-intervention-1;\(activationProducer)"
final class AttentionContextPatchControl: @unchecked Sendable {
    let plan: AttentionContextPatchPlan
    private let owner = pthread_self(), lock = NSLock()
    private var count = 0
    private var failure: (any Error)?
    init(_ plan: AttentionContextPatchPlan) { self.plan = plan }
    func apply(_ output: MLXArray) -> MLXArray {
        lock.lock(); defer { lock.unlock() }
        guard failure == nil else { return output }
        do {
            try require(pthread_equal(owner,pthread_self()) != 0,"Cross-thread attention patch unsupported")
            try Task.checkCancellation(); count += 1; try require(count == 1,"Attention context patch executed more than once")
            let replacement = try plan.replacement(shape:output.shape,dtype:String(describing:output.dtype))
            return which(MLXArray(replacement.mask,[1,output.shape[1],output.shape[2],1]),MLXArray(replacement.values,output.shape).asType(output.dtype),output)
        } catch { failure = error; return output }
    }
    func check() throws {
        lock.lock(); defer { lock.unlock() }
        if let failure { throw failure }; try Task.checkCancellation(); try require(count == 1,"Attention context patch not observed")
    }
}
/// The supported adapter is deliberately limited to the two reviewed dense families.
func attentionContextForward(context: ModelContext, ids: [Int], layer: Int, observer: SemanticCaptureControl? = nil, patch: AttentionContextPatchControl? = nil) throws -> MLXArray {
    try require(context.model is LlamaModel || context.model is Qwen2Model,"Attention-context intervention requires reviewed Llama/Qwen2 runtime")
    try require(observer == nil || patch == nil,"Observe and patch attention in separate forwards")
    try validateActivationTokens(ids,vocabulary:activationVocabulary(context))
    var caches = try context.model.newCache(parameters:nil)
    try require(caches.indices.contains(layer) && caches.allSatisfy { $0.offset == 0 && $0.maxSize == nil },"Attention-context intervention needs a valid layer and fresh append-only caches")
    caches[layer] = ObservedAttentionCache(base:caches[layer],quantity:.attentionContext,control:observer,patch:patch)
    try Task.checkCancellation()
    let logits = context.model(LMInput.Text(tokens:MLXArray(ids).expandedDimensions(axis:0)),cache:caches,state:nil).logits
    try require(logits.nbytes <= 256*1024*1024,"Attention intervention logits exceed budget")
    eval(logits); try observer?.check(); try patch?.check()
    try require(caches.allSatisfy { $0.offset == ids.count },"Attention intervention cache did not append exactly once")
    return logits
}
