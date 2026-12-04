import Foundation
import Testing
import Koda
import MLX
import MLXNN
@testable import KodaMLX

@Test func additiveRuntimeAndBakedAgreeWithIndependentRectangularOracle() throws {
    let edit = try AdditiveRankOne(meanInput:[3,4,0],meanOutputNorm:10,direction:[2,0],strength:0.5)
    for dtype: DType in [.float32,.float16,.bfloat16] {
        let layer = Linear(weight:MLXArray([Float(1),2,3,4,5,6],[2,3]).asType(dtype),bias:MLXArray([Float(7),-3]).asType(dtype))
        layer.train(false); layer.freeze(keys:["weight"])
        let editor = try AdditiveDenseEditor(layer), (baked,norm) = try editor.candidate(edit), runtime = try RuntimeAdditiveWriter(layer,edit:edit)
        let x = MLXArray([Float(3),4,0,1,-2,3],[1,2,3]).asType(dtype)
        let values = runtime(x).asArray(Float.self), stored = baked(x).asArray(Float.self)
        // Independently: deltaW = [[.6,.8,0],[0,0,0]], bias unchanged.
        let oracle: [Float] = [23,29,12,9]
        let tolerance: Float = dtype == .float32 ? 0.00001:0.125
        #expect(zip(values,oracle).allSatisfy { abs($0-$1) <= tolerance })
        #expect(zip(stored,oracle).allSatisfy { abs($0-$1) <= tolerance })
        #expect(abs(norm-1) < 0.01 && baked.weight.dtype == dtype)
        #expect(baked.bias!.asArray(Float.self) == [7,-3] && runtime.bias!.asArray(Float.self) == [7,-3])
        #expect(!baked.training && !runtime.training && baked.noGrad() == layer.noGrad() && runtime.noGrad() == layer.noGrad())
        #expect(layer.weight.asArray(Float.self) == [1,2,3,4,5,6])
    }
}

@Test func additiveZeroIdentityAndMeasuredBF16ControlNorm() throws {
    let identity = Linear(weight:MLXArray([Float(-0.0),1,2,3],[2,2]).asType(.bfloat16))
    let zero = try AdditiveRankOne(meanInput:[1,0],meanOutputNorm:1,direction:[0,1],strength:0)
    let candidate = try AdditiveDenseEditor(identity).candidate(zero)
    #expect(candidate.1 == 0 && candidate.0.weight.asArray(Float.self).map(\.bitPattern) == identity.weight.asArray(Float.self).map(\.bitPattern))
    let values = (0..<2048).map { Float(($0%29)-14)/32 }
    let layer = Linear(weight:MLXArray(values,[64,32]).asType(.bfloat16)), editor = try AdditiveDenseEditor(layer)
    let edit = try AdditiveRankOne(meanInput:(0..<32).map { Double($0%7)-3 },meanOutputNorm:2,direction:(0..<64).map { Double($0%11)-5 },strength:0.2)
    let target = try editor.candidate(edit).1
    for seed: UInt64 in [11,22,33] {
        let (parameters,control,norm) = try editor.matchedControl(edit.orthogonalControl(seed:seed),target:target,tolerance:0.02)
        let dot = try Numerics.dot(parameters.outputDirection,edit.outputDirection)
        #expect(abs(norm-target)/target <= 0.02 && abs(dot) < 1e-10)
        let independentlyMeasured = try VectorNorm.l2(zip(control.weight.asArray(Float.self),layer.weight.asArray(Float.self)).map { Double($0)-Double($1) })
        #expect(abs(independentlyMeasured-norm) < 1e-12)
    }
}

private final class AdditiveAliasToy: Module {
    @ModuleInfo var a: Linear
    @ModuleInfo var b: Linear
    init(_ layer: Linear) { _a = ModuleInfo(wrappedValue:layer); _b = ModuleInfo(wrappedValue:layer) }
}
@Test func additiveCaptureAndAliasRestorationSurviveThrownAndCancelledScopes() async throws {
    let layer = Linear(weight:MLXArray([Float(1),0,0,1],[2,2]),bias:MLXArray([Float(1),2])); layer.train(false)
    let toy = AdditiveAliasToy(layer), x = MLXArray([Float(3),4],[1,1,2])
    let control = WriterCaptureControl(positions:[0],tokens:1), wrapper = CalibratedWriter(layer,control:control)
    try withRegisteredReplacements(toy,requested:["a":wrapper]) {
        #expect(toy.a === wrapper && toy.b === wrapper)
        #expect(toy.a(x).asArray(Float.self) == [4,6])
        try control.check(); #expect(control.inputs == [[3,4]] && abs(control.outputNorms[0]-sqrt(52)) < 1e-12)
    }
    #expect(toy.a === layer && toy.b === layer && !layer.training)
    #expect(throws: CancellationError.self) { try withRegisteredReplacements(toy,requested:["a":wrapper]) { throw CancellationError() } }
    let task = Task {
        let original = Linear(weight:MLXArray([Float(1),0,0,1],[2,2])); original.train(false)
        let local = AdditiveAliasToy(original), capture = WriterCaptureControl(positions:[0],tokens:1)
        do {
            try withRegisteredReplacements(local,requested:["a":CalibratedWriter(original,control:capture)]) {
                withUnsafeCurrentTask { $0?.cancel() }; try Task.checkCancellation()
            }
            return false
        } catch is CancellationError {
            return local.a === original && local.b === original && !original.training
        }
    }
    #expect(try await task.value)
    #expect(toy.a === layer && toy.b === layer && !layer.training)
    _ = wrapper(x); #expect(throws: KodaError.self) { try control.check() }
}
