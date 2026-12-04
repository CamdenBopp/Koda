import Foundation
import Koda
import MLX
import MLXLMCommon

public struct NativeCaseTiming: Codable, Sendable {
    public let id: String
    public let inputTokens: Int
    public let scoredTokens: Int
    public let tokenizationSeconds: Double
    public let completedForwardSeconds: Double
    public let probabilityScoringSeconds: Double
}
/// Read-only evaluation needs no corpus-sized baseline cache. One probability row
/// is reduced to scalar evidence, then released before the next target position.
func streamingLikelihood(context: ModelContext, sample: EvaluationCase, settings: ScoringSettings, vocabulary: Int, backend: NativeLikelihoodBackend = .mlxBatchedFloat32) throws -> (ConditionalLikelihood,NativeCaseTiming) {
    try sample.validate(); try settings.validate(); try Task.checkCancellation()
    let start = ProcessInfo.processInfo.systemUptime
    let prefix = context.tokenizer.encode(text:sample.prefix,addSpecialTokens:true)
    let full = context.tokenizer.encode(text:sample.prefix+sample.continuation,addSpecialTokens:true)
    let plan: TeacherForcingPlan
    do { plan = try TeacherForcingPlan(prefix:prefix,full:full,mode:settings.mode,maximumPrefix:settings.maximumPrefixTokens,maximumContinuation:settings.maximumContinuationTokens) }
    catch { throw KodaError.invalid("Case \(sample.id): \(error)") }
    try validateActivationTokens(full,vocabulary:vocabulary)
    let tokenized = ProcessInfo.processInfo.systemUptime
    let logits = context.model(LMInput.Text(tokens:MLXArray(plan.inputIDs).expandedDimensions(axis:0)),cache:nil,state:nil).logits
    try require(logits.shape == [1,plan.inputIDs.count,vocabulary] && logits.nbytes <= 256*1024*1024,"Read-only forward shape/byte budget exceeded")
    eval(logits)
    let completed = ProcessInfo.processInfo.systemUptime
    let scores = try scoreLikelihoodRows(logits,plan:plan,backend:backend)
    let result = try ConditionalLikelihood(prefixTokenIDs:prefix,scores:scores)
    return (result,NativeCaseTiming(id:sample.id,inputTokens:plan.inputIDs.count,scoredTokens:plan.targetIDs.count,tokenizationSeconds:tokenized-start,completedForwardSeconds:completed-tokenized,probabilityScoringSeconds:ProcessInfo.processInfo.systemUptime-completed))
}
