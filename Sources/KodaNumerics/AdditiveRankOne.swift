import Foundation
import KodaCore

public enum VectorNorm {
    public static func l2(_ values: [Double]) throws -> Double {
        try require(!values.isEmpty && values.allSatisfy(\.isFinite),"Invalid norm vector")
        let scale = values.map(abs).max()!
        if scale == 0 { return 0 }
        let result = scale*sqrt(values.reduce(0) { $0+($1/scale)*($1/scale) })
        try require(result.isFinite,"Vector norm overflow"); return result
    }
}
/// W[output,input] += alpha*n*outer(d,u)/dot(u,u). Bias is deliberately unchanged.
/// Unit input coordinates avoid squaring a potentially extreme input norm.
public struct AdditiveRankOne: Codable, Equatable, Sendable {
    public static let maximumWidth = 131072
    public let schemaVersion: Int
    public let inputUnit: [Double]
    public let outputDirection: [Double]
    public let inputNorm: Double
    public let meanOutputNorm: Double
    public let strength: Double
    public let coefficient: Double
    public var expectedFrobeniusNorm: Double { abs(coefficient) }
    public init(meanInput: [Double], meanOutputNorm: Double, direction: [Double], strength: Double) throws {
        try require(!meanInput.isEmpty && meanInput.count <= Self.maximumWidth && !direction.isEmpty && direction.count <= Self.maximumWidth,"Invalid rank-one dimensions")
        let norm = try VectorNorm.l2(meanInput)
        try require(norm > 1e-12,"Writer mean input is degenerate")
        try self.init(inputUnit:Numerics.unit(meanInput),outputDirection:Numerics.unit(direction),inputNorm:norm,meanOutputNorm:meanOutputNorm,strength:strength)
    }
    private init(inputUnit: [Double], outputDirection: [Double], inputNorm: Double, meanOutputNorm: Double, strength: Double) throws {
        schemaVersion = 1; self.inputUnit = inputUnit; self.outputDirection = outputDirection; self.inputNorm = inputNorm; self.meanOutputNorm = meanOutputNorm; self.strength = strength
        coefficient = strength == 0 ? 0:strength*(meanOutputNorm/inputNorm)
        try validate()
    }
    public func validate() throws {
        try require(schemaVersion == 1 && (1...Self.maximumWidth).contains(inputUnit.count) && (1...Self.maximumWidth).contains(outputDirection.count),"Invalid rank-one schema/dimensions")
        try require(inputNorm.isFinite && inputNorm > 1e-12 && meanOutputNorm.isFinite && meanOutputNorm > 0 && strength.isFinite && coefficient.isFinite,"Invalid rank-one calibration/scalar")
        let expected = strength == 0 ? 0:strength*(meanOutputNorm/inputNorm)
        try require(coefficient == expected && abs(VectorNorm.l2(inputUnit)-1)<1e-10 && abs(VectorNorm.l2(outputDirection)-1)<1e-10,"Invalid rank-one normalization/coefficient")
    }
    public func deltaOutput(for input: [Double]) throws -> [Double] {
        try validate(); try require(input.count == inputUnit.count,"Rank-one input axis mismatch")
        let scale = try Numerics.dot(inputUnit,input)*coefficient
        let output = outputDirection.map { $0*scale }; try require(output.allSatisfy(\.isFinite),"Rank-one output overflow"); return output
    }
    public func applying(to weight: Matrix) throws -> Matrix {
        try validate(); _ = try weight.validated()
        try require(weight.rows == outputDirection.count && weight.columns == inputUnit.count,"Rank-one matrix axes mismatch")
        if strength == 0 { return weight }
        var values = weight.values
        for row in 0..<weight.rows {
            try Task.checkCancellation()
            let scale = coefficient*outputDirection[row]
            for column in 0..<weight.columns { values[row*weight.columns+column] += scale*inputUnit[column] }
        }
        return try Matrix(rows:weight.rows,columns:weight.columns,values:values)
    }
    public func replacingStrength(_ strength: Double) throws -> Self {
        try Self(inputUnit:inputUnit,outputDirection:outputDirection,inputNorm:inputNorm,meanOutputNorm:meanOutputNorm,strength:strength)
    }
    /// Independent Gaussian control, projected twice onto the complement of d.
    /// Store the actual vector: seed replay across math-library versions is not promised.
    public func orthogonalControl(seed: UInt64) throws -> Self {
        try validate(); try require(outputDirection.count > 1,"No orthogonal control in one output dimension")
        var rng = SeededRandom(seed:seed)
        for _ in 0..<32 {
            try Task.checkCancellation()
            var vector = outputDirection.map { _ in rng.normal() }
            for _ in 0..<2 {
                let dot = try Numerics.dot(vector,outputDirection)
                vector = zip(vector,outputDirection).map { $0-dot*$1 }
            }
            guard try VectorNorm.l2(vector) > 1e-10 else { continue }
            let unit = try Numerics.unit(vector)
            if abs(try Numerics.dot(unit,outputDirection)) < 1e-10 {
                return try Self(inputUnit:inputUnit,outputDirection:unit,inputNorm:inputNorm,meanOutputNorm:meanOutputNorm,strength:strength)
            }
        }
        throw KodaError.invalid("Could not construct an independent orthogonal control")
    }
    private enum CodingKeys: String, CodingKey { case schemaVersion,inputUnit,outputDirection,inputNorm,meanOutputNorm,strength,coefficient }
    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy:CodingKeys.self)
        func vector(_ key: CodingKeys) throws -> [Double] {
            var a = try c.nestedUnkeyedContainer(forKey:key); var values = [Double]()
            if let count = a.count { try require(count <= Self.maximumWidth,"Rank-one vector exceeds budget") }
            while !a.isAtEnd { try Task.checkCancellation(); try require(values.count < Self.maximumWidth,"Rank-one vector exceeds budget"); values.append(try a.decode(Double.self)) }; return values
        }
        schemaVersion = try c.decode(Int.self,forKey:.schemaVersion); inputUnit = try vector(.inputUnit); outputDirection = try vector(.outputDirection)
        inputNorm = try c.decode(Double.self,forKey:.inputNorm); meanOutputNorm = try c.decode(Double.self,forKey:.meanOutputNorm); strength = try c.decode(Double.self,forKey:.strength); coefficient = try c.decode(Double.self,forKey:.coefficient); try validate()
    }
}
