import Foundation
import KodaCore

public struct ContinuationSuite: Codable, Equatable, Sendable {
    public let schemaVersion: Int
    public let id: String
    public let version: String
    public let cases: [EvaluationCase]
    public let scoring: ScoringSettings
    public init(id: String, version: String = "1", cases: [EvaluationCase], scoring: ScoringSettings = ScoringSettings()) {
        schemaVersion = 1; self.id = id; self.version = version; self.cases = cases; self.scoring = scoring
    }
    public func validate() throws {
        try require(schemaVersion == 1,"Unsupported continuation suite schema")
        try validateIdentity(id,version); try scoring.validate()
        try require((1...512).contains(cases.count) && Set(cases.map(\.id)).count == cases.count,"Continuation suite requires 1...512 unique case IDs")
        for item in cases { try item.validate() }
        try require(JSONArtifact.encode(self).count <= 8*1024*1024,"Continuation suite exceeds 8 MiB")
    }
    public static func load(_ data: Data) throws -> Self {
        try require(data.count <= 8*1024*1024,"Continuation suite exceeds 8 MiB")
        func object(_ raw: Any?, keys: Set<String>) throws -> [String:Any] {
            guard let raw = raw as? [String:Any] else { throw KodaError.invalid("Expected suite object") }
            try require(Set(raw.keys).isSubset(of:keys),"Unknown suite fields: \(Set(raw.keys).subtracting(keys).sorted())")
            return raw
        }
        let raw = try object(JSONSerialization.jsonObject(with:data),keys:["schemaVersion","id","version","cases","scoring"])
        _ = try object(raw["scoring"],keys:["mode","maximumPrefixTokens","maximumContinuationTokens"])
        guard let cases = raw["cases"] as? [Any] else { throw KodaError.invalid("Missing suite cases") }
        for item in cases { _ = try object(item,keys:["id","prefix","continuation"]) }
        let suite = try JSONDecoder().decode(Self.self,from:data); try suite.validate(); return suite
    }
    public var evaluationSuite: EvaluationSuite<EvaluationCase> {
        EvaluationSuite(id:id,version:version,samples:cases.map { EvaluationSample(id:$0.id,input:$0) },metadata:["scoringMode":scoring.mode.rawValue,"maximumPrefixTokens":String(scoring.maximumPrefixTokens),"maximumContinuationTokens":String(scoring.maximumContinuationTokens),"inputPolicy":"raw text; addSpecialTokens=true; joint-boundary check; no truncation; fresh nil cache"])
    }
}
public struct ConditionalLikelihood: Codable, Equatable, Sendable {
    public let prefixTokenIDs: [Int]
    public let scores: ContinuationScores
    public init(prefixTokenIDs: [Int], scores: ContinuationScores) throws {
        try require(!prefixTokenIDs.isEmpty && prefixTokenIDs.count <= 256 && prefixTokenIDs.allSatisfy { $0 >= 0 },"Invalid conditional-likelihood prefix IDs")
        try scores.validate()
        self.prefixTokenIDs = prefixTokenIDs; self.scores = scores
    }
}
public enum ContinuationMetrics {
    public static func standard() -> [Evaluator<EvaluationCase,ConditionalLikelihood>] {
        [
            Evaluator(definition:MetricDefinition(id:"caseMeanNLL",direction:.lowerIsBetter)) { _,output in
                try output.scores.validate(); return .score(output.scores.candidateMeanNLL)
            },
            Evaluator(definition:MetricDefinition(id:"tokenMeanNLL",direction:.lowerIsBetter,aggregation:.weightedMean)) { _,output in
                try output.scores.validate(); return .score(output.scores.candidateMeanNLL,weight:Double(output.scores.tokenCount))
            },
            Evaluator(definition:MetricDefinition(id:"perplexity",direction:.lowerIsBetter,aggregation:.perplexity,parameters:["units":"continuation tokens","logBase":"e"])) { _,output in
                try output.scores.validate(); return .score(output.scores.candidateMeanNLL,weight:Double(output.scores.tokenCount))
            },
            Evaluator(definition:MetricDefinition(id:"greedyMatch",direction:.higherIsBetter)) { _,output in
                try output.scores.validate(); return output.scores.candidateGreedyMatch ? .pass() : .fail()
            },
            Evaluator(definition:MetricDefinition(id:"tokenAccuracy",direction:.higherIsBetter,aggregation:.weightedMean)) { _,output in
                try output.scores.validate()
                let correct = output.scores.tokens.filter { $0.targetID == $0.candidateTopToken }.count
                return .score(Double(correct)/Double(output.scores.tokenCount),weight:Double(output.scores.tokenCount))
            }
        ]
    }
}
public enum TextMetrics {
    /// Exact UTF8 bytes: no trimming, case folding or Unicode normalization.
    public static func exactMatch<Input: Sendable>(reference: @escaping @Sendable (Input) -> String) -> Evaluator<Input,String> {
        Evaluator(definition:MetricDefinition(id:"exactMatch",direction:.higherIsBetter,parameters:["comparison":"UTF8 bytes; no normalization"])) { input,output in
            reference(input).utf8.elementsEqual(output.utf8) ? .pass() : .fail()
        }
    }
}
