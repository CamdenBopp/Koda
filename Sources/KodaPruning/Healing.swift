// Shears-inspired mathematics; original project by Everett Wilber (a1cd), MIT.
// Independent Swift implementation. See Research/Specs/shears.md for review scope.
import Foundation
import KodaCore
import KodaNumerics

public enum HealingObjective: String, Codable, Sendable { case normalizedHiddenMSE, vocabularyKL }
public struct TeacherPinResult: Sendable {
    public let loss: Double
    public let outputGradients: [[Double]]
    public let rmsScales: [Double]?
}
public enum TeacherPin {
    public static func evaluate(teacher: [[Double]], student: [[Double]], weights: [Double], objective: HealingObjective = .normalizedHiddenMSE) throws -> TeacherPinResult {
        try require((1...256).contains(teacher.count) && teacher.count == student.count && weights.count == teacher.count && weights.allSatisfy { $0.isFinite && $0 >= 0 },"Invalid teacher-pin rows/weights")
        let width = teacher[0].count
        try require((1...4096).contains(width) && teacher.count*width <= 1_048_576 && (teacher+student).allSatisfy { $0.count == width && $0.allSatisfy(\.isFinite) },"Invalid teacher-pin dimensions/values")
        let total = weights.reduce(0,+); try require(total.isFinite && total > 0,"Teacher pin needs positive finite weight")
        let denominator = objective == .normalizedHiddenMSE ? max(total,1):total
        // RMS is unweighted across teacher rows; token weights affect the pin loss only.
        let rms: [Double]? = objective == .normalizedHiddenMSE ? try (0..<width).map { column in max(try VectorNorm.l2(teacher.map { $0[column] })/sqrt(Double(teacher.count)),0.001) }:nil
        var loss = 0.0, gradients = [[Double]]()
        for row in teacher.indices {
            try Task.checkCancellation()
            let factor = weights[row]/denominator
            if let rms {
                var gradient = [Double](repeating:0,count:width)
                for column in 0..<width {
                    let delta = (student[row][column]-teacher[row][column])/rms[column]
                    loss += factor*delta*delta/Double(width)
                    gradient[column] = factor*2*delta/(Double(width)*rms[column])
                }
                gradients.append(gradient)
            } else {
                let p = try Numerics.logSoftmax(teacher[row]), q = try Numerics.logSoftmax(student[row])
                loss += factor*max(0,zip(p,q).reduce(0) { $0+exp($1.0)*($1.0-$1.1) })
                gradients.append(zip(p,q).map { factor*(exp($0.1)-exp($0.0)) })
            }
        }
        try require(loss.isFinite && loss >= 0 && gradients.allSatisfy { $0.allSatisfy(\.isFinite) },"Teacher-pin loss/gradient overflow")
        return TeacherPinResult(loss:loss,outputGradients:gradients,rmsScales:rms)
    }
    public static func ramp(count: Int, answerStart: Int? = nil, floor: Double = 0.15, length: Int = 64) throws -> [Double] {
        let boundary = answerStart ?? count
        try require((1...256).contains(count) && (0...count).contains(boundary) && floor.isFinite && (0...1).contains(floor) && (0...256).contains(length),"Invalid pin-weight ramp")
        return (0..<count).map { floor+(1-floor)*min(1,max(0,Double($0-(boundary-length))/Double(max(1,length)))) }
    }
}
public struct LowRankAdapter: Codable, Equatable, Sendable {
    public let inputWidth: Int
    public let outputWidth: Int
    public let rank: Int
    public let scale: Double
    public var a: [Double] // [input,rank]
    public var b: [Double] // [rank,output]
    public init(inputWidth: Int, outputWidth: Int, rank: Int, scale: Double = 2, seed: UInt64 = 42) throws {
        try require((1...1024).contains(inputWidth) && (1...4096).contains(outputWidth) && (1...min(128,inputWidth,outputWidth)).contains(rank),"Invalid bounded adapter dimensions")
        self.inputWidth = inputWidth; self.outputWidth = outputWidth; self.rank = rank; self.scale = scale
        var rng = SeededRandom(seed:seed)
        a = (0..<inputWidth*rank).map { _ in rng.normal()/sqrt(Double(inputWidth)) }; b = [Double](repeating:0,count:rank*outputWidth)
        try validate()
    }
    public func validate() throws {
        try require((1...1024).contains(inputWidth) && (1...4096).contains(outputWidth) && (1...min(128,inputWidth,outputWidth)).contains(rank) && scale.isFinite && scale > 0 && a.count == inputWidth*rank && b.count == rank*outputWidth && (a+b).allSatisfy(\.isFinite),"Invalid low-rank adapter")
    }
    public func output(_ input: [Double]) throws -> [Double] {
        try validate(); try require(input.count == inputWidth && input.allSatisfy(\.isFinite),"Adapter input mismatch")
        let z = (0..<rank).map { r in (0..<inputWidth).reduce(0.0) { $0+input[$1]*a[$1*rank+r] } }
        let result = (0..<outputWidth).map { o in scale*(0..<rank).reduce(0.0) { $0+z[$1]*b[$1*outputWidth+o] } }
        try require(result.allSatisfy(\.isFinite),"Adapter output overflow"); return result
    }
    public func gradients(input: [Double], outputGradient: [Double]) throws -> (a: [Double],b: [Double]) {
        _ = try output(input); try require(outputGradient.count == outputWidth && outputGradient.allSatisfy(\.isFinite),"Adapter gradient mismatch")
        let z = (0..<rank).map { r in (0..<inputWidth).reduce(0.0) { $0+input[$1]*a[$1*rank+r] } }
        var da = [Double](repeating:0,count:a.count), db = [Double](repeating:0,count:b.count)
        for r in 0..<rank {
            let dz = scale*(0..<outputWidth).reduce(0.0) { $0+b[r*outputWidth+$1]*outputGradient[$1] }
            for i in 0..<inputWidth { da[i*rank+r] = input[i]*dz }
            for o in 0..<outputWidth { db[r*outputWidth+o] = scale*z[r]*outputGradient[o] }
        }
        try require((da+db).allSatisfy(\.isFinite),"Adapter gradient overflow"); return (da,db)
    }
    public func merged(into weight: Matrix) throws -> Matrix {
        try validate(); _ = try weight.validated()
        try require(weight.rows == outputWidth && weight.columns == inputWidth,"Adapter merge axes mismatch")
        var values = weight.values
        for o in 0..<outputWidth { for i in 0..<inputWidth { values[o*inputWidth+i] += scale*(0..<rank).reduce(0.0) { $0+a[i*rank+$1]*b[$1*outputWidth+o] } } }
        return try Matrix(rows:outputWidth,columns:inputWidth,values:values)
    }
}
/// Deliberately matches the reviewed uncorrected-moment rule, not standard bias-corrected AdamW.
public struct HealingAdamW: Sendable {
    public private(set) var firstMoment: [Double]
    public private(set) var secondMoment: [Double]
    public init(count: Int) throws { try require((1...1_048_576).contains(count),"Invalid optimizer size"); firstMoment = [Double](repeating:0,count:count); secondMoment = firstMoment }
    public mutating func step(parameters: [Double], gradients: [Double], learningRate: Double, weightDecay: Double) throws -> [Double] {
        try require(parameters.count == firstMoment.count && gradients.count == parameters.count && (parameters+gradients).allSatisfy(\.isFinite) && learningRate.isFinite && learningRate > 0 && learningRate <= 1 && weightDecay.isFinite && (0...1).contains(weightDecay),"Invalid healing optimizer step")
        var m = firstMoment, v = secondMoment, result = parameters
        for i in parameters.indices {
            m[i] = 0.9*m[i]+0.1*gradients[i]; v[i] = 0.999*v[i]+0.001*gradients[i]*gradients[i]
            result[i] = parameters[i]*(1-learningRate*weightDecay)-learningRate*m[i]/(sqrt(v[i])+1e-8)
        }
        try require((m+v+result).allSatisfy(\.isFinite),"Healing optimizer overflow")
        firstMoment = m; secondMoment = v; return result
    }
}
public struct HealingSample: Codable, Equatable, Sendable {
    public let input: [Double]
    public let baseOutput: [Double]
    public let teacherOutput: [Double]
    public let weight: Double
    public init(input: [Double], baseOutput: [Double], teacherOutput: [Double], weight: Double = 1) { self.input = input; self.baseOutput = baseOutput; self.teacherOutput = teacherOutput; self.weight = weight }
}
public struct HealingSettings: Codable, Equatable, Sendable {
    public let steps: Int
    public let learningRate: Double
    public let weightDecay: Double
    public let objective: HealingObjective
    public init(steps: Int = 80, learningRate: Double = 0.001, weightDecay: Double = 0, objective: HealingObjective = .normalizedHiddenMSE) { self.steps = steps; self.learningRate = learningRate; self.weightDecay = weightDecay; self.objective = objective }
    public func validate() throws { try require((1...2048).contains(steps) && learningRate.isFinite && (Double.leastNormalMagnitude...1).contains(learningRate) && weightDecay.isFinite && (0...1).contains(weightDecay),"Invalid healing settings") }
}
public struct HealingFit: Codable, Equatable, Sendable {
    public let initialAdapter: LowRankAdapter
    public let adapter: LowRankAdapter
    public let settings: HealingSettings
    public let losses: [Double] // initial, then after each fixed update; never an early-stop selector
}
public enum LowRankHealer {
    public static func fit(adapter initial: LowRankAdapter, samples: [HealingSample], settings: HealingSettings) throws -> HealingFit {
        try initial.validate(); try settings.validate()
        try require((1...256).contains(samples.count) && samples.allSatisfy { $0.input.count == initial.inputWidth && $0.baseOutput.count == initial.outputWidth && $0.teacherOutput.count == initial.outputWidth && ($0.input+$0.baseOutput+$0.teacherOutput).allSatisfy(\.isFinite) },"Invalid block-local healing samples")
        try require(settings.steps*samples.count*(initial.inputWidth+initial.outputWidth)*initial.rank <= 250_000_000,"Healing reference work budget exceeds 250M factor-coordinate visits")
        var adapter = initial, optimizer = try HealingAdamW(count:initial.a.count+initial.b.count)
        func pin(_ value: LowRankAdapter) throws -> TeacherPinResult {
            let student = try samples.map { sample in zip(sample.baseOutput,try value.output(sample.input)).map(+) }
            return try TeacherPin.evaluate(teacher:samples.map(\.teacherOutput),student:student,weights:samples.map(\.weight),objective:settings.objective)
        }
        var current = try pin(adapter), losses = [current.loss]
        for _ in 0..<settings.steps {
            try Task.checkCancellation()
            var da = [Double](repeating:0,count:adapter.a.count), db = [Double](repeating:0,count:adapter.b.count)
            for i in samples.indices {
                let gradient = try adapter.gradients(input:samples[i].input,outputGradient:current.outputGradients[i])
                for j in da.indices { da[j] += gradient.a[j] }; for j in db.indices { db[j] += gradient.b[j] }
            }
            let next = try optimizer.step(parameters:adapter.a+adapter.b,gradients:da+db,learningRate:settings.learningRate,weightDecay:settings.weightDecay)
            adapter.a = Array(next.prefix(da.count)); adapter.b = Array(next.dropFirst(da.count))
            current = try pin(adapter); losses.append(current.loss)
        }
        return HealingFit(initialAdapter:initial,adapter:adapter,settings:settings,losses:losses)
    }
}
