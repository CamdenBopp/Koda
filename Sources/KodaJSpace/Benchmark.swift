import Foundation
import KodaCore

/// Frozen, descriptive agreement study. It never selects or updates a fitted lens.
public struct JSpaceBenchmarkConfiguration: Codable, Equatable, Sendable {
    public let schemaVersion: Int
    public let id: String
    public let sourceLayers: [Int]
    public let minimumPosition: Int
    public let maximumTokens: Int
    public let repetitions: Int
    public let prompts: [JSpacePrompt]
    public init(id: String, sourceLayers: [Int], minimumPosition: Int = 16, maximumTokens: Int = 64, repetitions: Int = 3, prompts: [JSpacePrompt]) throws {
        schemaVersion = 1; self.id = id; self.sourceLayers = sourceLayers; self.minimumPosition = minimumPosition; self.maximumTokens = maximumTokens; self.repetitions = repetitions; self.prompts = prompts; try validate()
    }
    public func validate() throws {
        try jrequireText(id,max:128)
        try require(schemaVersion == 1 && (1...4).contains(sourceLayers.count) && sourceLayers == sourceLayers.sorted() && Set(sourceLayers).count == sourceLayers.count && sourceLayers.allSatisfy { (0..<127).contains($0) },"Invalid J-space benchmark schema/layers")
        try require((0...62).contains(minimumPosition) && (3...64).contains(maximumTokens) && maximumTokens > minimumPosition+1 && (1...5).contains(repetitions) && (1...64).contains(prompts.count),"Invalid bounded J-space benchmark settings")
        for prompt in prompts { try prompt.validate(); try require(prompt.positions != nil,"Benchmark positions must be frozen explicitly") }
        try require(Set(prompts.map(\.id)).count == prompts.count && Set(prompts.map { Self.normalized($0.text) }).count == prompts.count,"Duplicate J-space benchmark prompts")
    }
    public var fingerprint: String { get throws { sha256(try JSONArtifact.encode(self)) } }
    public static func normalized(_ text: String) -> String { text.split(whereSeparator: { $0.isWhitespace }).joined(separator:" ").lowercased() }
    public func validateExclusions(_ texts: [String]) throws {
        try validate()
        let excluded = texts.map(Self.normalized)
        for prompt in prompts {
            let value = Self.normalized(prompt.text)
            try require(!excluded.contains { $0.contains(value) || value.contains($0) },"Benchmark overlaps a source calibration/inspection prompt")
        }
    }
    public func positions(for prompt: JSpacePrompt, tokenCount: Int) throws -> [Int] {
        try validate(); try prompt.validate()
        try require((1...maximumTokens).contains(tokenCount),"Benchmark prompt exceeds maximumTokens; no truncation")
        guard let requested = prompt.positions else { throw KodaError.invalid("Missing benchmark positions") }
        let positions = requested.map { $0 < 0 ? tokenCount+$0:$0 }
        try require(Set(positions).count == positions.count && positions.allSatisfy { $0 >= minimumPosition && $0 < tokenCount-1 },"Benchmark positions must follow the leading exclusion and precede the last token")
        return positions
    }
    public static func load(from url: URL) throws -> Self {
        let data = try JSONArtifact.readData(from:url,maximumBytes:1024*1024)
        guard let raw = try JSONSerialization.jsonObject(with:data) as? [String:Any] else { throw KodaError.invalid("Expected benchmark configuration") }
        try require(Set(raw.keys) == Set(["schemaVersion","id","sourceLayers","minimumPosition","maximumTokens","repetitions","prompts"]),"Unknown/missing benchmark configuration fields")
        for row in raw["prompts"] as? [[String:Any]] ?? [] { try require(Set(row.keys) == Set(["id","text","positions"]),"Unknown/missing benchmark prompt fields") }
        let result = try JSONDecoder().decode(Self.self,from:data); try result.validate(); return result
    }
    private enum CodingKeys: String, CodingKey { case schemaVersion,id,sourceLayers,minimumPosition,maximumTokens,repetitions,prompts }
    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy:CodingKeys.self)
        schemaVersion = try c.decode(Int.self,forKey:.schemaVersion); id = try c.decode(String.self,forKey:.id); minimumPosition = try c.decode(Int.self,forKey:.minimumPosition); maximumTokens = try c.decode(Int.self,forKey:.maximumTokens); repetitions = try c.decode(Int.self,forKey:.repetitions)
        sourceLayers = try jarray(Int.self,c,.sourceLayers,maximum:4); prompts = try jarray(JSpacePrompt.self,c,.prompts,maximum:64)
    }
}

/// Target = final model's greedy prediction at this context position, not the corpus next token.
public struct JSpaceAgreement: Codable, Equatable, Sendable {
    public let layer: Int
    public let position: Int
    public let modelTokenID: Int
    public let jacobianTopTokenID: Int
    public let ordinaryTopTokenID: Int
    public let jacobianRank: Int
    public let ordinaryRank: Int
    public init(layer: Int, position: Int, modelTokenID: Int, jacobianTopTokenID: Int, ordinaryTopTokenID: Int, jacobianRank: Int, ordinaryRank: Int) {
        self.layer = layer; self.position = position; self.modelTokenID = modelTokenID; self.jacobianTopTokenID = jacobianTopTokenID; self.ordinaryTopTokenID = ordinaryTopTokenID; self.jacobianRank = jacobianRank; self.ordinaryRank = ordinaryRank
    }
    public static func measure(_ readout: JSpaceReadout, layers: [Int]) throws -> [Self] {
        try readout.validate()
        try require(layers == readout.sourceLayers && readout.topK >= 10,"Benchmark requires exact layer census and top 10")
        return try layers.flatMap { layer in try readout.positions.map { position in
            guard let actual = readout.cells.first(where: { $0.position == position && $0.kind == "modelOutput" }),
                  let jacobian = readout.cells.first(where: { $0.position == position && $0.layer == layer && $0.kind == "jacobian" }),
                  let ordinary = readout.cells.first(where: { $0.position == position && $0.layer == layer && $0.kind == "ordinaryLogitLens" }),
                  let jrank = jacobian.tracked.first(where: { $0.tokenID == actual.top[0].tokenID })?.rank,
                  let orank = ordinary.tracked.first(where: { $0.tokenID == actual.top[0].tokenID })?.rank else { throw KodaError.invalid("Missing full-vocabulary model-prediction rank") }
            return Self(layer:layer,position:position,modelTokenID:actual.top[0].tokenID,jacobianTopTokenID:jacobian.top[0].tokenID,ordinaryTopTokenID:ordinary.top[0].tokenID,jacobianRank:jrank,ordinaryRank:orank)
        } }
    }
}
public struct JSpaceAgreementMetrics: Codable, Equatable, Sendable {
    public let top1Agreement: Double
    public let hitAt10: Double
    public let meanRank: Double
    public let meanReciprocalRank: Double
    public init(ranks: [Int]) throws {
        try require(!ranks.isEmpty && ranks.allSatisfy { (1...262144).contains($0) },"Invalid agreement rank sample")
        let n = Double(ranks.count)
        top1Agreement = Double(ranks.filter { $0 == 1 }.count)/n; hitAt10 = Double(ranks.filter { $0 <= 10 }.count)/n
        meanRank = ranks.reduce(0.0) { $0+Double($1) }/n; meanReciprocalRank = ranks.reduce(0.0) { $0+1/Double($1) }/n
    }
    fileprivate static func mean(_ metrics: [Self]) -> Self {
        func mean(_ key: KeyPath<Self,Double>) -> Double { metrics.reduce(0) { $0+$1[keyPath:key] }/Double(metrics.count) }
        return Self(top1Agreement:mean(\.top1Agreement),hitAt10:mean(\.hitAt10),meanRank:mean(\.meanRank),meanReciprocalRank:mean(\.meanReciprocalRank))
    }
    private init(top1Agreement: Double, hitAt10: Double, meanRank: Double, meanReciprocalRank: Double) { self.top1Agreement = top1Agreement; self.hitAt10 = hitAt10; self.meanRank = meanRank; self.meanReciprocalRank = meanReciprocalRank }
}
public struct JSpaceLayerAgreement: Codable, Equatable, Sendable {
    public let layer: Int
    public let promptCount: Int
    public let positionCount: Int
    public let jacobian: JSpaceAgreementMetrics
    public let ordinary: JSpaceAgreementMetrics
    public let tokenWeightedJacobian: JSpaceAgreementMetrics
    public let tokenWeightedOrdinary: JSpaceAgreementMetrics
    /// Primary aggregation: equal prompt weight. Repeated timing captures are not extra observations.
    public static func summarize(_ prompts: [[JSpaceAgreement]], layer: Int) throws -> Self {
        try require(!prompts.isEmpty && prompts.allSatisfy { !$0.isEmpty && $0.allSatisfy { $0.layer == layer } && Set($0.map(\.position)).count == $0.count },"Invalid agreement prompt/layer census")
        let all = prompts.flatMap { $0 }
        return try Self(layer:layer,promptCount:prompts.count,positionCount:all.count,jacobian:.mean(prompts.map { try JSpaceAgreementMetrics(ranks:$0.map(\.jacobianRank)) }),ordinary:.mean(prompts.map { try JSpaceAgreementMetrics(ranks:$0.map(\.ordinaryRank)) }),tokenWeightedJacobian:JSpaceAgreementMetrics(ranks:all.map(\.jacobianRank)),tokenWeightedOrdinary:JSpaceAgreementMetrics(ranks:all.map(\.ordinaryRank)))
    }
}
