import Foundation
import Testing
import Koda
import MLX
import MLXNN
@testable import KodaMLX

private final class InvocationToy: Module {
    @ModuleInfo var a: Linear
    @ModuleInfo var b: Linear
    init(quantized: Bool) {
        let w = MLXArray((0..<4096).map { Float($0/64 == $0%64 ? 2:0) },[64,64]), bias = MLXArray([Float](repeating:1,count:64))
        let layer: Linear = quantized ? QuantizedLinear(weight:w,bias:bias,groupSize:32,bits:4) : Linear(weight:w,bias:bias)
        _a = ModuleInfo(wrappedValue:layer); _b = ModuleInfo(wrappedValue:layer)
    }
    func run(_ x: MLXArray) -> MLXArray { b(x+3)-a(x) }
}
@Test func perInvocationCaptureAndReplacementSelectExactlyOneSharedCall() throws {
    for quantized in [false,true] {
        let toy = InvocationToy(quantized:quantized), original = toy.a
        let x = MLXArray([Float](repeating:4,count:64),[1,1,64])
        let request = InvocationCaptureRequest(selection:InvocationSelection(path:"a",invocation:1),positions:[0])
        let (payload,trace) = try withTracedProjections(toy,paths:["a"],limits:TraceLimits(),capture:request) { control in
            #expect(toy.run(x).asArray(Float.self).allSatisfy { abs($0-6)<1e-4 }); try control.check(); return control.captured!
        }
        #expect(payload.values.allSatisfy { abs($0-15)<1e-4 })
        let hashes = ["model":String(repeating:"a",count:64)]
        let snapshot = try InvocationSnapshot(modelArtifacts:hashes,producer:"fixture",sourcePrompt:"fixture",inputTokenIDs:[1],traceRunID:trace.runID,module:payload.module,event:payload.event,sourceInvocationCount:2,positions:[0],values:payload.values)
        for (invocation,expected) in [(1,Float(6)),(2,Float(0))] {
            let plan = try InvocationPatchPlan(snapshot:snapshot,target:InvocationSelection(path:"a",invocation:invocation),targetTokenIDs:[1],alignment:[InvocationTokenAlignment(sourcePosition:0,targetPosition:0)],modelArtifacts:hashes,producer:"fixture")
            let (values,_) = try withTracedProjections(toy,paths:["a"],limits:TraceLimits(),patch:plan) { _ in toy.run(x).asArray(Float.self) }
            #expect(values.allSatisfy { abs($0-expected)<1e-4 })
            #expect(toy.a === original && toy.b === original)
        }
        do {
            _ = try withTracedProjections(toy,paths:["a"],limits:TraceLimits(),capture:InvocationCaptureRequest(selection:InvocationSelection(path:"a",invocation:3),positions:[0])) { _ in toy.run(x).asArray(Float.self) }
            Issue.record("Unreached invocation accepted")
        } catch let failure as LinearTraceFailure { #expect(failure.moduleIdentitiesRestored && failure.trace.outcome == .failed) }
        #expect(toy.a === original && toy.b === original)
    }
}
