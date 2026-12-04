import Foundation
import Testing
import Koda
import MLX
import MLXNN
@testable import KodaMLX

@Test func denseCandidateStartsFromOriginalAndProjectsBias() throws {
    let values: [Float] = [1,2,3,4,5,6]
    let layer = Linear(weight:MLXArray(values,[2,3]),bias:MLXArray([Float(2),3]))
    let before = layer.weight.asArray(Float.self)
    let editor = try DenseEditor(layer:layer,direction:[3,4])
    let first = try editor.candidate(strength:0.25)
    _ = try editor.candidate(strength:1)
    let repeated = try editor.candidate(strength:0.25)
    #expect(first.weight.asArray(Float.self) == repeated.weight.asArray(Float.self))
    let oracle = try Numerics.editOutput(Matrix(rows:2,columns:3,values:values.map(Double.init)),bias:[2,3],direction:[3,4],strength:0.25)
    #expect(zip(first.weight.asArray(Float.self),oracle.0.values).allSatisfy { abs(Double($0)-$1) < 1e-6 })
    #expect(zip(first.bias!.asArray(Float.self),oracle.1).allSatisfy { abs(Double($0)-$1) < 1e-6 })
    #expect(layer.weight.asArray(Float.self) == before)
    #expect(throws: KodaError.self) { try editor.candidate(strength:.nan) }
}
@Test func denseCandidatePreservesStorageDTypeAndZeroIdentity() throws {
    let layer = Linear(weight:MLXArray([Float(-0.0),1.2345,2,3],[2,2]).asType(.bfloat16))
    let editor = try DenseEditor(layer:layer,direction:[1,1])
    let unchanged = try editor.candidate(strength:0)
    #expect(unchanged.weight.asArray(Float.self).map(\.bitPattern) == layer.weight.asArray(Float.self).map(\.bitPattern))
    let changed = try editor.candidate(strength:0.5)
    #expect(changed.weight.dtype == layer.weight.dtype)
    #expect(changed.weight.shape == layer.weight.shape)
    #expect(changed.weight.asArray(Float.self).allSatisfy { $0.isFinite })
}
private final class SpecializedLinear: Linear {}
@Test func specializedLayersCannotSilentlyLoseTheirBehavior() throws {
    let layer = SpecializedLinear(weight:MLXArray([Float(1),0,0,1],[2,2]))
    #expect(throws: KodaError.self) { try DenseEditor(layer:layer,direction:[1,0]) }
}

@Test func denseCandidateRejectsStorageOverflow() throws {
    let layer = Linear(weight:MLXArray([Float.greatestFiniteMagnitude,Float.greatestFiniteMagnitude],[2,1]))
    let editor = try DenseEditor(layer:layer,direction:[1,2])
    #expect(throws: KodaError.self) { try editor.candidate(strength:2) }
    let integer = Linear(weight:MLXArray([Int32(1),2],[2,1]))
    #expect(throws: KodaError.self) { try DenseEditor(layer:integer,direction:[1,0]) }
}
