import Koda
import MLX
import MLXNN

/// Prepared once per edit. Every candidate starts from the immutable original values,
/// never from the previous trial. The output-space bias receives the same projection.
struct DenseEditor {
    let original: Linear
    let unit: [Double]
    let weight: Matrix
    let bias: [Double]?
    let weightComponent: [Double]
    let biasComponent: [Double]?

    init(layer: Linear, direction: [Double]) throws {
        try require(type(of:layer) == Linear.self, "Baked candidates require an ordinary dense Linear")
        let allowed: [DType] = [.float32,.float16,.bfloat16]
        try require(allowed.contains(layer.weight.dtype) && (layer.bias == nil || allowed.contains(layer.bias!.dtype)),"Dense edits require floating-point storage")
        let shape = layer.weight.shape
        try require(shape.count == 2 && direction.count == shape[0], "Output projection axis mismatch")
        original = layer
        unit = try Numerics.unit(direction)
        let matrix = try Matrix(rows:shape[0],columns:shape[1],values:layer.weight.asArray(Float.self).map(Double.init))
        weight = matrix
        bias = layer.bias?.asArray(Float.self).map(Double.init)
        if let bias { try require(bias.count == shape[0] && bias.allSatisfy(\.isFinite), "Invalid projection bias") }
        var component = [Double](repeating:0,count:weight.values.count)
        for column in 0..<weight.columns {
            let dot = try Numerics.dot((0..<matrix.rows).map { matrix[$0,column] },unit)
            for row in 0..<weight.rows { component[row*weight.columns+column] = dot*unit[row] }
        }
        weightComponent = component
        if let bias { let dot = try Numerics.dot(bias,unit); biasComponent = unit.map { dot*$0 } }
        else { biasComponent = nil }
    }

    func candidate(strength: Double) throws -> Linear {
        try require(strength.isFinite, "Invalid candidate strength")
        if strength == 0 { return Linear(weight:original.weight,bias:original.bias) }
        let values = zip(weight.values,weightComponent).map { $0-strength*$1 }
        try require(values.allSatisfy(\.isFinite), "Candidate weight overflow")
        let floatValues = values.map(Float.init)
        try require(floatValues.allSatisfy(\.isFinite),"Candidate overflows Float32 working storage")
        let candidateWeight = MLXArray(floatValues,[weight.rows,weight.columns]).asType(original.weight.dtype)
        try require(candidateWeight.asArray(Float.self).allSatisfy(\.isFinite),"Candidate overflows weight storage dtype")
        var candidateBias: MLXArray?
        if let bias, let biasComponent, let dtype = original.bias?.dtype {
            let values = zip(bias,biasComponent).map { $0-strength*$1 }
            try require(values.allSatisfy(\.isFinite), "Candidate bias overflow")
            let floatValues = values.map(Float.init)
            try require(floatValues.allSatisfy(\.isFinite),"Candidate bias overflows Float32")
            let converted = MLXArray(floatValues).asType(dtype)
            try require(converted.asArray(Float.self).allSatisfy(\.isFinite),"Candidate bias overflows storage dtype")
            candidateBias = converted
        }
        return Linear(weight:candidateWeight,bias:candidateBias)
    }
}
