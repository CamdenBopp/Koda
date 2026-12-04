import Foundation
import Testing
import Koda
import MLX
import MLXNN
@testable import KodaMLX

@Test func connectedObserverVJPMatchesNonsymmetricOracleAndPreservesWeights() throws {
    let capture = ConnectedResidualCapture(layers:[0],shape:[1,2,2])
    let layer = Linear(weight:MLXArray([Float(1),2,3,4],[2,2])), writer = JacobianPerturbedWriter(layer,capture:capture,layer:0)
    let x = MLXArray([Float(2),-1,1,3],[1,2,2]), mid = MLXArray([Float](repeating:1,count:4),[1,2,2])
    let (output,gradient) = try withError {
        vjp({ args in
            capture.begin([:]); capture.observe(mid,layer:0,normInput:true)
            _ = writer(args[0]); return [capture.residual(0)]
        },primals:[x],cotangents:[MLXArray([Float(1),0,0,1],[1,2,2])])
    }
    try capture.check(); try checkedEval(output,gradient)
    #expect(gradient[0].asArray(Float.self) == [1,2,3,4])
    #expect(output[0].asArray(Float.self) == [1,3,8,16])
    #expect(layer.weight.asArray(Float.self) == [1,2,3,4])
}

@Test func causalTemporalVJPUsesFutureSumAndSourceMeanWithoutPairNormalization() throws {
    // y0=A*x0; y1=A*x1+B*x0; y2=A*x2+B*x1, last token excluded.
    let a = MLXArray([Float(1),2,3,4],[2,2]), b = MLXArray([Float(2),0,-1,1],[2,2])
    let x = MLXArray([Float](repeating:0,count:6),[3,2])
    for row in 0..<2 {
        var seed = [Float](repeating:0,count:6); seed[row] = 1; seed[2+row] = 1
        let (_,gradient) = vjp({ input in
            let current = matmul(input[0],a.T)
            let previous = concatenated([MLXArray.zeros([1,2],dtype:.float32),matmul(input[0][0..<2],b.T)],axis:0)
            return [current+previous]
        },primals:[x],cotangents:[MLXArray(seed,[3,2])])
        let result = MLX.mean(gradient[0][0..<2],axis:0).asArray(Float.self)
        let expected: [[Float]] = [[2,2],[2.5,4.5]] // A + B/2, not (2A+B)/3.
        #expect(result == expected[row])
    }
}

private final class JacobianAliasToy: Module {
    @ModuleInfo var norm: RMSNorm
    @ModuleInfo var a: Linear
    @ModuleInfo var b: Linear
    override init() {
        let layer = Linear(weight:MLXArray([Float(1),2,3,4],[2,2])); layer.train(false); layer.freeze(keys:["weight"])
        _a = ModuleInfo(wrappedValue:layer); _b = ModuleInfo(wrappedValue:layer); _norm = ModuleInfo(wrappedValue:RMSNorm(dimensions:2)); super.init(); norm.train(false)
    }
    func run(_ x: MLXArray) -> MLXArray { x+a(norm(x)) }
}
@Test func postBlockPerturbationHasIdentityDerivativeAndRestoresSharedModules() throws {
    let toy = JacobianAliasToy(), original = toy.a, norm = toy.norm, capture = ConnectedResidualCapture(layers:[0],shape:[1,1,2])
    let x = MLXArray([Float(3),4],[1,1,2]), baseline = toy.run(x).asArray(Float.self)
    let replacement = JacobianPerturbedWriter(original,capture:capture,layer:0), observer = JacobianObservedNorm(norm,capture:capture,layer:0)
    try withRegisteredReplacements(toy,requested:["a":replacement,"norm":observer]) {
        #expect(toy.a === toy.b && toy.a === replacement && !toy.a.training && toy.a.noGrad() == original.noGrad())
        let (_,gradient) = vjp({ input in capture.begin([0:input[0]]); _ = toy.run(x); return [capture.residual(0)] },primals:[MLXArray.zeros([1,1,2],dtype:.float32)],cotangents:[MLXArray([Float(2),-3],[1,1,2])])
        try capture.check(); #expect(gradient[0].asArray(Float.self) == [2,-3])
    }
    #expect(toy.a === original && toy.b === original && toy.norm === norm && toy.run(x).asArray(Float.self) == baseline)
    #expect(throws: CancellationError.self) { try withRegisteredReplacements(toy,requested:["a":replacement,"norm":observer]) { throw CancellationError() } }
    #expect(toy.a === original && toy.norm === norm)
}
