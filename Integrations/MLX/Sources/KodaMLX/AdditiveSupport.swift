import Foundation
import Darwin
import Koda
import MLX
import MLXNN
import MLXLLM
import MLXLMCommon

let additiveProducer = "koda-calibrated-additive-1;\(activationProducer)"
func withRegisteredReplacements<T>(_ model: Module, requested: [String:Module], body: () throws -> T) throws -> T {
    let registry = try traceRegistry(model)
    var originals = [String:Module](), replacements = [String:Module](), modes = [String:Bool]()
    for (path,replacement) in requested {
        guard let original = registry.first(where: { $0.0 == path })?.1 else { throw KodaError.invalid("Unknown additive site: \(path)") }
        for (alias,module) in registry where module === original {
            try require(replacements[alias] == nil,"Duplicate physical additive replacement")
            originals[alias] = original; modes[alias] = original.training; replacements[alias] = replacement
        }
    }
    func verify(_ expected: [String:Module], cancellation: Bool) throws {
        let actual = Dictionary(uniqueKeysWithValues:try traceRegistry(model,checkCancellation:cancellation))
        for (path,module) in expected { try require(actual[path] === module && module.training == modes[path],"Additive scope identity/mode mismatch") }
    }
    func restore() throws {
        try replaceRegisteredModules(model,replacements:originals,checkCancellation:false)
        try (model as? any LanguageModel)?.prepare(); try verify(originals,cancellation:false)
    }
    do {
        try replaceRegisteredModules(model,replacements:replacements); try (model as? any LanguageModel)?.prepare(); try verify(replacements,cancellation:true)
        let result = try body(); try restore(); return result
    } catch {
        let original = error
        do { try restore() } catch { throw KodaError.invalid("Additive restoration failed: \(error)") }
        throw original
    }
}
final class WriterCaptureControl {
    let positions: [Int], tokens: Int
    private let owner = pthread_self()
    private(set) var inputs = [[Double]](), outputNorms = [Double](), calls = 0
    private var failure: (any Error)?
    init(positions: [Int], tokens: Int) { self.positions = positions; self.tokens = tokens }
    func observe(_ x: MLXArray, _ y: MLXArray) {
        guard failure == nil else { return }
        do {
            try require(pthread_equal(owner,pthread_self()) != 0,"Foreign-thread writer capture unsupported")
            try Task.checkCancellation(); calls += 1
            try require(calls == 1 && x.ndim == 3 && y.ndim == 3 && x.shape[0] == 1 && y.shape[0] == 1 && x.shape[1] == tokens && y.shape[1] == tokens,"Writer capture requires one unpadded prefill call")
            try require(!positions.isEmpty && positions.allSatisfy { $0 >= 0 && $0 < tokens } && x.shape[2] <= 131072 && y.shape[2] <= 131072 && positions.count*(x.shape[2]+y.shape[2]) <= 2_097_152,"Writer capture exceeds 8 MiB value budget")
            for position in positions {
                let input = x[0,position].asArray(Float.self).map(Double.init), output = y[0,position].asArray(Float.self).map(Double.init)
                try require(input.allSatisfy(\.isFinite),"Nonfinite writer input")
                inputs.append(input); outputNorms.append(try VectorNorm.l2(output))
            }
        } catch { failure = error }
    }
    func check() throws { if let failure { throw failure }; try Task.checkCancellation(); try require(calls == 1 && inputs.count == positions.count,"Missing writer capture") }
}
final class CalibratedWriter: Linear {
    let control: WriterCaptureControl
    init(_ original: Linear, control: WriterCaptureControl) {
        self.control = control; super.init(weight:original.weight,bias:original.bias); train(original.training)
        if !original.noGrad().isEmpty { freeze(keys:Array(original.noGrad())) }
    }
    override func callAsFunction(_ x: MLXArray) -> MLXArray { let y = super.callAsFunction(x); control.observe(x,y); return y }
}
final class RuntimeAdditiveWriter: Linear {
    let inputVector: MLXArray, outputVector: MLXArray
    let scale: Float
    init(_ original: Linear, edit: AdditiveRankOne) throws {
        try edit.validate(); try require(original.weight.shape == [edit.outputDirection.count,edit.inputUnit.count] && Float(edit.coefficient).isFinite,"Runtime additive axes/coefficient mismatch")
        inputVector = MLXArray(edit.inputUnit.map(Float.init)).reshaped([edit.inputUnit.count,1]); outputVector = MLXArray(edit.outputDirection.map(Float.init)); scale = Float(edit.coefficient)
        super.init(weight:original.weight,bias:original.bias); train(original.training)
        if !original.noGrad().isEmpty { freeze(keys:Array(original.noGrad())) }
    }
    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let base = super.callAsFunction(x)
        if scale == 0 { return base }
        return (base.asType(.float32)+scale*matmul(x.asType(.float32),inputVector)*outputVector).asType(base.dtype)
    }
}
struct AdditiveDenseEditor {
    let original: Linear
    let matrix: Matrix
    let originalNorm: Double
    init(_ original: Linear) throws {
        try require(type(of:original) == Linear.self && [.float32,.float16,.bfloat16].contains(original.weight.dtype) && original.weight.ndim == 2 && original.weight.size <= 16_777_216,"Initial additive bake requires a bounded ordinary dense Linear")
        self.original = original; matrix = try Matrix(rows:original.weight.shape[0],columns:original.weight.shape[1],values:original.weight.asArray(Float.self).map(Double.init)); originalNorm = try VectorNorm.l2(matrix.values)
    }
    func candidate(_ edit: AdditiveRankOne) throws -> (Linear,Double) {
        let changed = try edit.applying(to:matrix)
        let float = changed.values.map(Float.init); try require(float.allSatisfy(\.isFinite),"Additive candidate overflows Float32")
        let weight = edit.strength == 0 ? original.weight:MLXArray(float,original.weight.shape).asType(original.weight.dtype)
        let values = weight.asArray(Float.self); try require(values.allSatisfy(\.isFinite),"Additive candidate overflows storage dtype")
        var scale = 0.0, squared = 1.0
        for index in values.indices {
            let value = abs(Double(values[index])-matrix.values[index])
            if value > 0 {
                if scale < value { squared = 1+squared*(scale/value)*(scale/value); scale = value }
                else { squared += (value/scale)*(value/scale) }
            }
        }
        let deltaNorm = scale*sqrt(squared); try require(deltaNorm.isFinite,"Additive delta norm overflow")
        let layer = Linear(weight:weight,bias:original.bias); layer.train(original.training)
        if !original.noGrad().isEmpty { layer.freeze(keys:Array(original.noGrad())) }
        return (layer,deltaNorm)
    }
    /// Match only storage-rounded matrix norm, never any behavioral score. A
    /// bounded monotone scale search may change the control's effective strength.
    func matchedControl(_ proposed: AdditiveRankOne, target: Double, tolerance: Double) throws -> (AdditiveRankOne,Linear,Double) {
        try require(target > 0 && target.isFinite,"Fitted storage-rounded edit is zero/invalid")
        var low = 0.0, high: Double?, factor = 1.0
        for _ in 0..<24 {
            try Task.checkCancellation()
            let edit = try proposed.replacingStrength(proposed.strength*factor)
            let value = try candidate(edit), relative = abs(value.1-target)/target
            if relative <= tolerance { return (edit,value.0,value.1) }
            if value.1 < target { low = factor } else { high = factor }
            let next = high.map { (low+$0)/2 } ?? min(8,factor*2)
            if next == factor { break }; factor = next
        }
        throw KodaError.invalid("Cannot match realized control norm within declared tolerance")
    }
}

struct OnlineVectorMean {
    private(set) var count = 0
    private(set) var values = [Double]()
    mutating func add(_ row: [Double]) throws {
        try require(!row.isEmpty && row.allSatisfy(\.isFinite),"Invalid online calibration row")
        if count == 0 { values = [Double](repeating:0,count:row.count) }
        try require(values.count == row.count,"Online calibration width changed"); count += 1
        for index in row.indices { values[index] += (row[index]-values[index])/Double(count) }
        try require(values.allSatisfy(\.isFinite),"Calibration mean overflow")
    }
}
