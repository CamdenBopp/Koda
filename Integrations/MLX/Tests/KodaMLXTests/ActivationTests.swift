import Foundation
import Testing
import Koda
import MLX
import MLXNN
@testable import KodaMLX

private let activationHashes = ["weights":String(repeating:"a",count:64)]
private final class ActivationToy: Module {
    @ModuleInfo var projection: Linear
    init(_ layer: Linear) { _projection = ModuleInfo(wrappedValue:layer) }
    func callAsFunction(_ x: MLXArray) -> MLXArray { projection(x) }
}
private func saved(_ values: [Float], width: Int, dtype: ActivationDType = .float32, positions: [Int] = [0,2]) throws -> ActivationSnapshot {
    try ActivationSnapshot(modelArtifacts:activationHashes,producer:"test",site:ActivationSite(path:"projection",featureWidth:width,outputDType:dtype),inputTokenIDs:[1,2,3],positions:positions,values:values)
}
private func aligned(_ snapshot: ActivationSnapshot, _ positions: [TokenAlignment]) throws -> ActivationPatchPlan {
    try ActivationPatchPlan(snapshot:snapshot,targetTokenIDs:[4,5,6],alignment:positions,modelArtifacts:activationHashes,producer:"test",sitePath:"projection")
}

@Test func denseAndQuantizedActivationPatchingAndRestoration() throws {
    for quantized in [false,true] {
        let weights = MLXArray((0..<64*64).map { Float($0/64 == $0%64 ? 1:0) },[64,64])
        let layer: Linear = quantized ? QuantizedLinear(weight:weights,bias:nil,groupSize:32,bits:4) : Linear(weight:weights)
        let toy = ActivationToy(layer)
        let x = MLXArray((0..<192).map { Float($0+1)/64 },[1,3,64])
        let baseline = toy(x).asArray(Float.self), control = Intervention()
        control.capturePositions = [0,2]
        try withProjection(toy,path:"projection",intervention:control) {
            control.resetObservation()
            #expect(toy(x).asArray(Float.self) == baseline)
            try control.checkObservation()
            #expect(control.capturedRows == Array(baseline.prefix(64))+Array(baseline.suffix(64)))
        }
        let snapshot = try saved(control.capturedRows!,width:64)
        control.capturePositions = nil
        control.patchPlan = try aligned(snapshot,[TokenAlignment(sourcePosition:2,targetPosition:0)])
        try withProjection(toy,path:"projection",intervention:control) {
            control.resetObservation()
            let patched = toy(x).asArray(Float.self)
            try control.checkObservation()
            #expect(Array(patched.prefix(64)) == Array(baseline.suffix(64)))
            #expect(Array(patched.dropFirst(64)) == Array(baseline.dropFirst(64)))
            control.patchPlan = try aligned(snapshot,[TokenAlignment(sourcePosition:0,targetPosition:0),TokenAlignment(sourcePosition:2,targetPosition:2)])
            control.resetObservation()
            #expect(toy(x).asArray(Float.self) == baseline)
            try control.checkObservation()
        }
        #expect(toy.projection === layer)
        #expect(toy(x).asArray(Float.self) == baseline)
        #expect(throws: CancellationError.self) {
            try withProjection(toy,path:"projection",intervention:control) { throw CancellationError() }
        }
        #expect(toy.projection === layer)
        let bad = try saved([1,2],width:1)
        control.patchPlan = try aligned(bad,[TokenAlignment(sourcePosition:0,targetPosition:0)])
        #expect(throws: KodaError.self) {
            try withProjection(toy,path:"projection",intervention:control) {
                control.resetObservation(); _ = toy(x)
                try control.checkObservation()
            }
        }
        #expect(toy.projection === layer)
        #expect(toy(x).asArray(Float.self) == baseline)
    }
}
@Test func activationSelectionPreservesDTypeAndUnselectedBits() throws {
    let input: [Float] = [Float(bitPattern:0x80000000),Float(bitPattern:0x7fc00042),1,2,3,4]
    let control = Intervention()
    let snapshot = try saved([9,10],width:2,positions:[0])
    control.patchPlan = try aligned(snapshot,[TokenAlignment(sourcePosition:0,targetPosition:1)])
    let result = control.apply(MLXArray(input,[1,3,2])).asArray(Float.self)
    try control.checkObservation()
    #expect(result[0].bitPattern == input[0].bitPattern)
    #expect(result[1].bitPattern == input[1].bitPattern)
    #expect(Array(result.dropFirst(2)) == [9,10,3,4])
    for (dtype,contract) in [(DType.float32,ActivationDType.float32),(.float16,.float16),(.bfloat16,.bfloat16)] {
        let control = Intervention()
        let y = MLXArray([Float(1),2,3,4,5,6],[1,3,2]).asType(dtype)
        let snapshot = try saved([7,8],width:2,dtype:contract,positions:[0])
        control.patchPlan = try aligned(snapshot,[TokenAlignment(sourcePosition:0,targetPosition:1)])
        let result = control.apply(y)
        #expect(result.dtype == dtype)
        #expect(result.asArray(Float.self) == [1,2,7,8,5,6])
        try control.checkObservation()
    }
}
@Test func activationRejectsRepeatedSitesInvalidPositionsAndMixedEdits() throws {
    let y = MLXArray([Float(1),2,3,4,5,6],[1,3,2])
    let control = Intervention(); control.capturePositions = [0]
    _ = control.apply(y); try control.checkObservation()
    _ = control.apply(y)
    #expect(throws: KodaError.self) { try control.checkObservation() }
    control.resetObservation(); control.capturePositions = [3]
    _ = control.apply(y)
    #expect(throws: KodaError.self) { try control.checkObservation() }
    control.resetObservation(); control.capturePositions = nil
    control.patchPlan = try aligned(saved([1,2],width:2,positions:[0]),[TokenAlignment(sourcePosition:0,targetPosition:0)])
    control.direction = MLXArray([Float(1),0]); control.strength = 1
    _ = control.apply(y)
    #expect(throws: KodaError.self) { try control.checkObservation() }
    control.resetObservation(); control.direction = nil
    _ = control.apply(MLXArray([Float(1),2],[1,2]))
    #expect(throws: KodaError.self) { try control.checkObservation() }
    #expect(throws: KodaError.self) { try validateActivationTokens([0,3],vocabulary:3) }
    #expect(throws: KodaError.self) { try validateActivationTokens([-1],vocabulary:3) }
    try validateActivationTokens([0,2],vocabulary:3)
}
