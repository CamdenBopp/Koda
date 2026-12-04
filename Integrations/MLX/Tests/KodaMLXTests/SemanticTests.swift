import Foundation
import Testing
import Koda
import MLX
import MLXNN
import MLXLMCommon
@testable import KodaMLX

private final class ResidualNormToy: Module {
    @ModuleInfo var norm: RMSNorm
    override init() {
        let layer = RMSNorm(dimensions:64,eps:1e-5)
        layer.update(parameters:.unflattened(["weight":MLXArray([Float](repeating:3,count:64))]))
        layer.train(false); layer.freeze(keys:["weight"])
        _norm = ModuleInfo(wrappedValue:layer)
    }
}
@Test func residualObservationCopiesTheActualNormInputAndPreservesGainModeAndFreeze() throws {
    let toy = ResidualNormToy(), original = toy.norm
    let input = [Float](repeating:2,count:64)+[Float](repeating:4,count:64), x = MLXArray(input,[1,2,64])
    let baseline = toy.norm(x).asArray(Float.self)
    #expect(baseline.allSatisfy { abs($0-3)<1e-4 })
    let control = SemanticCaptureControl(quantity:.residualPostAttention,positions:[0,1],tokens:2)
    let observed = try withObservedResidualNorm(toy,path:"norm",control:control) {
        #expect(!toy.norm.training && toy.norm.noGrad() == original.noGrad())
        return toy.norm(x).asArray(Float.self)
    }
    try control.check()
    #expect(control.values == input && observed == baseline)
    #expect(toy.norm === original && !original.training && original.noGrad().contains("weight"))
    #expect(throws: CancellationError.self) { try withObservedResidualNorm(toy,path:"norm",control:control) { throw CancellationError() } }
    #expect(toy.norm === original)
}
private final class ToyAppendCache: BaseKVCache {
    override func update(keys: MLXArray, values: MLXArray) -> (MLXArray,MLXArray) {
        offset += keys.shape[2]; return (keys,values)
    }
}
@Test func attentionObserverPreservesCausalGQAAndAppendsExactlyOnce() throws {
    let q = MLXArray([Float](repeating:0,count:2*2*64),[1,2,2,64])
    let k = MLXArray([Float](repeating:0,count:2*64),[1,1,2,64])
    let v = MLXArray([Float](repeating:2,count:64)+[Float](repeating:6,count:64),[1,1,2,64])
    let delegate = ToyAppendCache(), control = SemanticCaptureControl(quantity:.attentionContext,positions:[0,1],tokens:2)
    let wrapper = ObservedAttentionCache(base:delegate,quantity:.attentionContext,control:control)
    let output = attentionWithCacheUpdate(queries:q,keys:k,values:v,cache:wrapper,scale:0.125,mask:.causal)
    let values = output.asArray(Float.self)
    try control.check()
    #expect(output.shape == [1,2,2,64] && wrapper.offset == 2 && delegate.offset == 2)
    let expected = [Float](repeating:2,count:64)+[Float](repeating:4,count:64)+[Float](repeating:2,count:64)+[Float](repeating:4,count:64)
    #expect(zip(values,expected).allSatisfy { abs($0-$1)<1e-5 })
    #expect(control.values == values)
}
@Test func attentionContextPatchChangesOnlyMappedPrefixRowsAndDelegatesOnce() throws {
    let hashes = ["model":String(repeating:"a",count:64)]
    let snapshot = try AttentionContextSnapshot(observation:SemanticSnapshot(modelArtifacts:hashes,producer:"fixture",modelType:"qwen2",layer:0,quantity:.attentionContext,source:"runtime-cache-attention",prompt:"A",inputTokenIDs:[1],originalShape:[1,2,1,64],dtype:"float32",positions:[0],values:[Float](repeating:9,count:64)+[Float](repeating:11,count:64)))
    let plan = try AttentionContextPatchPlan(snapshot:snapshot,targetTokenIDs:[1],alignment:[InvocationTokenAlignment(sourcePosition:0,targetPosition:0)],modelArtifacts:hashes,producer:"fixture",layer:0)
    let patch = AttentionContextPatchControl(plan), delegate = ToyAppendCache()
    let cache = ObservedAttentionCache(base:delegate,quantity:.attentionContext,control:nil,patch:patch)
    let q = MLXArray([Float](repeating:0,count:256),[1,2,2,64]), k = MLXArray([Float](repeating:0,count:128),[1,1,2,64])
    let v = MLXArray([Float](repeating:2,count:64)+[Float](repeating:6,count:64),[1,1,2,64])
    let values = attentionWithCacheUpdate(queries:q,keys:k,values:v,cache:cache,scale:0.125,mask:.causal).asArray(Float.self)
    try patch.check()
    let expected = [Float](repeating:9,count:64)+[Float](repeating:4,count:64)+[Float](repeating:11,count:64)+[Float](repeating:4,count:64)
    #expect(zip(values,expected).allSatisfy { abs($0-$1)<1e-5 } && delegate.offset == 2)
    let bitControl = AttentionContextPatchControl(plan)
    var original = [Float](repeating:.nan,count:256); original[64] = -0.0
    let patched = bitControl.apply(MLXArray(original,[1,2,2,64])).asArray(Float.self); try bitControl.check()
    #expect(patched[64].bitPattern == original[64].bitPattern && patched[65].bitPattern == original[65].bitPattern && patched[192].bitPattern == original[192].bitPattern)
}

@Test func semanticDisplayLabelsAreOptionalBoundedAnnotationsAndKeepLegacyDecoding() throws {
    let snapshot = try SemanticSnapshot(modelArtifacts:["model":String(repeating:"a",count:64)],producer:"independent-fixture",modelType:"llama",layer:0,quantity:.residualPreAttention,source:"runtime-norm-input",prompt:"x",inputTokenIDs:[1],originalShape:[1,1,2],dtype:"float32",positions:[0],values:[1,-1])
    let parity = TraceParityEvidence(positions:1,vocabulary:2,comparedValues:2,perPositionMaximumError:[0])
    var capture = NativeSemanticCapture(snapshot:snapshot,wrapperParity:parity,restorationParity:parity,elapsedSeconds:0)
    let legacy = try JSONArtifact.encode(capture)
    #expect(try JSONDecoder().decode(NativeSemanticCapture.self,from:legacy).tokenDisplays == nil)
    capture.tokenDisplays = [" x"]; try capture.validate()
    #expect(try JSONDecoder().decode(NativeSemanticCapture.self,from:JSONArtifact.encode(capture)).tokenDisplays == [" x"])
    capture.tokenDisplays = []; #expect(throws: KodaError.self) { try capture.validate() }
}
