import Testing
import Koda
import MLX
import MLXNN
@testable import KodaMLX

private final class Toy: Module {
    @ModuleInfo var projection: Linear
    init(layer: Linear) { _projection = ModuleInfo(wrappedValue:layer) }
    func callAsFunction(_ x: MLXArray) -> MLXArray { projection(x) }
}
@Test func denseAndQuantizedInterposition() throws {
    for quantized in [false,true] {
        let values: [Float] = (0..<64*64).map { $0/64 == $0%64 ? 1:0 }
        let weight=MLXArray(values,[64,64])
        let layer: Linear = quantized ? QuantizedLinear(weight:weight,bias:nil,groupSize:32,bits:4) : Linear(weight:weight)
        let toy=Toy(layer:layer)
        let x=MLXArray((0..<128).map { Float($0+1)/64 },[1,2,64])
        let baseline=toy(x).asArray(Float.self)
        let control=Intervention()
        try withProjection(toy,path:"projection",intervention:control) {
            #expect(toy(x).asArray(Float.self)==baseline)
            #expect(control.capture == Array(baseline.suffix(64)))
            control.direction=MLXArray([Float(1)]+[Float](repeating:0,count:63))
            control.strength=0.75
            let actual=toy(x).asArray(Float.self)
            for i in actual.indices {
                let expected=i%64 == 0 ? baseline[i]*0.25 : baseline[i]
                #expect(abs(actual[i]-expected)<1e-5)
            }
        }
        #expect(toy.projection === layer)
        #expect(toy(x).asArray(Float.self)==baseline)
        #expect(throws: CancellationError.self) {
            try withProjection(toy,path:"projection",intervention:control) { throw CancellationError() }
        }
        #expect(toy.projection === layer)
        #expect(toy(x).asArray(Float.self)==baseline)
        #expect(throws: KodaError.self) {
            try withProjection(toy,path:"missing",intervention:control) { }
        }
    }
}
