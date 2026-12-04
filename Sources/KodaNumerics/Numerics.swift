import Foundation
import KodaCore

public enum Numerics {
    public static func dot(_ a: [Double], _ b: [Double]) throws -> Double {
        try require(!a.isEmpty && a.count == b.count && a.allSatisfy(\.isFinite) && b.allSatisfy(\.isFinite), "Invalid vectors")
        let value = zip(a,b).reduce(0) { $0 + $1.0 * $1.1 }
        try require(value.isFinite, "Dot product overflow")
        return value
    }
    public static func unit(_ vector: [Double]) throws -> [Double] {
        try require(!vector.isEmpty && vector.allSatisfy(\.isFinite), "Invalid direction")
        let scale = vector.map(abs).max()!
        try require(scale > 0, "Zero direction")
        let scaled = vector.map { $0 / scale }
        let norm = sqrt(try dot(scaled, scaled))
        return scaled.map { $0 / norm }
    }
    public static func mean(_ vectors: [[Double]]) throws -> [Double] {
        try require(!vectors.isEmpty && !(vectors.first?.isEmpty ?? true), "Empty population")
        var result = [Double](repeating: 0, count: vectors[0].count)
        for (index, vector) in vectors.enumerated() {
            try require(vector.count == result.count && vector.allSatisfy(\.isFinite), "Population shape/value mismatch")
            for j in result.indices { result[j] += (vector[j] - result[j]) / Double(index + 1) }
        }
        try require(result.allSatisfy(\.isFinite), "Population mean overflow")
        return result
    }
    public static func direction(positive: [[Double]], negative: [[Double]]) throws -> [Double] {
        let a = try mean(positive), b = try mean(negative)
        try require(a.count == b.count, "Population width mismatch")
        return try unit(zip(a,b).map(-))
    }
    public static func project(_ input: [Double], direction: [Double], strength: Double = 1) throws -> [Double] {
        try require(strength.isFinite, "Nonfinite strength")
        let u = try unit(direction)
        let coefficient = try dot(input, u) * strength
        let output = zip(input, u).map { $0 - coefficient * $1 }
        try require(output.allSatisfy(\.isFinite), "Projection overflow")
        return output
    }
    /// W[output,input], removing the selected input-space component.
    public static func editInput(_ weight: Matrix, direction: [Double], strength: Double) throws -> Matrix {
        _ = try weight.validated()
        try require(direction.count == weight.columns, "Input axis mismatch")
        var values = [Double]()
        for row in 0..<weight.rows {
            values += try project((0..<weight.columns).map { weight[row,$0] }, direction: direction, strength: strength)
        }
        return try Matrix(rows: weight.rows, columns: weight.columns, values: values)
    }
    /// W[output,input] and b[output], including bias in an output-space edit.
    public static func editOutput(_ weight: Matrix, bias: [Double], direction: [Double], strength: Double) throws -> (Matrix, [Double]) {
        _ = try weight.validated()
        try require(direction.count == weight.rows && bias.count == weight.rows, "Output axis mismatch")
        var values = weight.values
        for column in 0..<weight.columns {
            let edited = try project((0..<weight.rows).map { weight[$0,column] }, direction: direction, strength: strength)
            for row in 0..<weight.rows { values[row * weight.columns + column] = edited[row] }
        }
        return (try Matrix(rows: weight.rows, columns: weight.columns, values: values), try project(bias, direction: direction, strength: strength))
    }
    public static func logSoftmax(_ logits: [Double]) throws -> [Double] {
        try require(!logits.isEmpty && logits.allSatisfy(\.isFinite), "Invalid logits")
        let maximum = logits.max()!
        let shifted = logits.map { $0 - maximum }
        try require(shifted.allSatisfy(\.isFinite), "Logit range overflow")
        let normalizer = log(shifted.reduce(0) { $0 + exp($1) })
        return shifted.map { $0 - normalizer }
    }
    public static func forwardKL(baseline: [Double], candidate: [Double]) throws -> Double {
        try require(baseline.count == candidate.count, "Vocabulary mismatch")
        let p = try logSoftmax(baseline), q = try logSoftmax(candidate)
        let value = zip(p,q).reduce(0) { $0 + exp($1.0) * ($1.0 - $1.1) }
        try require(value.isFinite, "KL overflow")
        return max(0, value)
    }
}
