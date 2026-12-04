// Independently authored from the isolated Shears behavioral review.
// Original project: Everett Wilber (a1cd), MIT, revision 2938a6903df24ed6f9550df221192408d659d03d.
import Foundation
import KodaCore
import KodaNumerics

public let shearsCredit = "Inspired by Shears by Everett Wilber (a1cd), https://github.com/a1cd/Shears, MIT; reviewed revision 2938a6903df24ed6f9550df221192408d659d03d. Independent Koda Swift implementation."
public enum ExpertRoutingPolicy: String, Codable, Sendable { case allSoftmax, allSoftmaxRenormalized, selectedSoftmax }
public struct ExpertRoute: Codable, Equatable, Sendable {
    public let expertIDs: [Int]
    public let weights: [Double]
}
public enum ExpertRouter {
    /// Highest logit first; lowest original ID breaks ties, a deliberate Koda contract.
    public static func route(logits: [Double], topK: Int, policy: ExpertRoutingPolicy, scales: [Double]? = nil) throws -> ExpertRoute {
        try require((1...4096).contains(logits.count) && (1...logits.count).contains(topK) && logits.allSatisfy(\.isFinite),"Invalid expert logits/top-k")
        let scales = scales ?? [Double](repeating:1,count:logits.count)
        try require(scales.count == logits.count && scales.allSatisfy { $0.isFinite && $0 >= 0 },"Invalid per-expert scales")
        let selected = Array(logits.indices.sorted { logits[$0] == logits[$1] ? $0 < $1:logits[$0] > logits[$1] }.prefix(topK))
        var weights: [Double]
        if policy == .selectedSoftmax { weights = try Numerics.logSoftmax(selected.map { logits[$0] }).map(exp) }
        else {
            let all = try Numerics.logSoftmax(logits).map(exp); weights = selected.map { all[$0] }
            if policy == .allSoftmaxRenormalized { let sum = weights.reduce(0,+); try require(sum > 0 && sum.isFinite,"Degenerate expert normalization"); weights = weights.map { $0/sum } }
        }
        weights = zip(selected,weights).map { scales[$0.0]*$0.1 }
        try require(weights.allSatisfy(\.isFinite),"Expert routing overflow")
        return ExpertRoute(expertIDs:selected,weights:weights)
    }
}
public struct ExpertObservation: Codable, Equatable, Sendable {
    public let id: String
    public let expertIDs: [Int]
    public let routingWeights: [Double]
    public let outputNorms: [Double]
    public init(id: String, expertIDs: [Int], routingWeights: [Double], outputNorms: [Double]) { self.id = id; self.expertIDs = expertIDs; self.routingWeights = routingWeights; self.outputNorms = outputNorms }
    public func validate(expertCount: Int) throws {
        try require(!id.isEmpty && id.utf8.count <= 256 && (1...min(64,expertCount)).contains(expertIDs.count) && Set(expertIDs).count == expertIDs.count && expertIDs.allSatisfy { (0..<expertCount).contains($0) } && routingWeights.count == expertIDs.count && outputNorms.count == expertIDs.count && (routingWeights+outputNorms).allSatisfy { $0.isFinite && $0 >= 0 },"Invalid expert calibration observation")
    }
}
public enum ExpertImportanceMethod: String, Codable, Sendable { case pickCount, routingMass, reap }
public struct ExpertStatistic: Codable, Equatable, Sendable {
    public let expertID: Int
    public var pickCount: Int
    public var routingMass: Double
    public var weightedOutputNorm: Double
    public var reap: Double { weightedOutputNorm/Double(max(pickCount,1)) }
    public func score(_ method: ExpertImportanceMethod) -> Double {
        switch method { case .pickCount:Double(pickCount); case .routingMass:routingMass; case .reap:reap }
    }
}
public struct ExpertSelection: Codable, Equatable, Sendable {
    public let schemaVersion: Int
    public let originalExpertCount: Int
    public let originalTopK: Int
    public let method: ExpertImportanceMethod
    public let statistics: [ExpertStatistic]
    public let retainedIDs: [Int]
    public let oldToNew: [Int?]
    public var prunedTopK: Int { min(originalTopK,retainedIDs.count) }
    public init(expertCount: Int, topK: Int, keepCount: Int, method: ExpertImportanceMethod, observations: [ExpertObservation]) throws {
        try require((1...4096).contains(expertCount) && (1...min(64,expertCount)).contains(topK) && (1...expertCount).contains(keepCount) && (1...65536).contains(observations.count) && Set(observations.map(\.id)).count == observations.count,"Invalid expert calibration census")
        schemaVersion = 1; originalExpertCount = expertCount; originalTopK = topK; self.method = method
        var statistics = (0..<expertCount).map { ExpertStatistic(expertID:$0,pickCount:0,routingMass:0,weightedOutputNorm:0) }
        for observation in observations {
            try Task.checkCancellation(); try observation.validate(expertCount:expertCount)
            try require(observation.expertIDs.count == topK,"Calibration pick count differs from declared top-k")
            for index in observation.expertIDs.indices {
                let id = observation.expertIDs[index], weight = observation.routingWeights[index]
                statistics[id].pickCount += 1; statistics[id].routingMass += weight; statistics[id].weightedOutputNorm += weight*observation.outputNorms[index]
            }
        }
        self.statistics = statistics
        let kept = Array(statistics.sorted { $0.score(method) == $1.score(method) ? $0.expertID < $1.expertID:$0.score(method) > $1.score(method) }.prefix(keepCount).map(\.expertID)).sorted()
        retainedIDs = kept; oldToNew = (0..<expertCount).map { kept.firstIndex(of:$0) }
        try validate()
    }
    public func validate() throws {
        try require(schemaVersion == 1 && (1...4096).contains(originalExpertCount) && (1...min(64,originalExpertCount)).contains(originalTopK) && statistics.count == originalExpertCount && statistics.map(\.expertID) == Array(0..<originalExpertCount) && !retainedIDs.isEmpty && retainedIDs.count <= originalExpertCount && retainedIDs == retainedIDs.sorted() && Set(retainedIDs).count == retainedIDs.count && retainedIDs.allSatisfy { (0..<originalExpertCount).contains($0) },"Invalid expert selection dimensions/IDs")
        try require(statistics.allSatisfy { (0...65536).contains($0.pickCount) && $0.routingMass.isFinite && $0.routingMass >= 0 && $0.weightedOutputNorm.isFinite && $0.weightedOutputNorm >= 0 && ($0.pickCount > 0 || ($0.routingMass == 0 && $0.weightedOutputNorm == 0)) },"Nonfinite/inconsistent expert statistics")
        let expected = Array(statistics.sorted { $0.score(method) == $1.score(method) ? $0.expertID < $1.expertID:$0.score(method) > $1.score(method) }.prefix(retainedIDs.count).map(\.expertID)).sorted()
        try require(expected == retainedIDs && oldToNew == (0..<originalExpertCount).map { retainedIDs.firstIndex(of:$0) },"Expert IDs disagree with stable selection/renumbering")
    }
}

func pruningDigest(_ value: String) -> Bool { value.utf8.count == 64 && value.utf8.allSatisfy { (48...57).contains($0) || (97...102).contains($0) } }
func pruningLoad<T: Decodable>(_ type: T.Type, from url: URL, maximumBytes: Int = 16*1024*1024) throws -> T { try JSONDecoder().decode(type,from:JSONArtifact.readData(from:url,maximumBytes:maximumBytes)) }
