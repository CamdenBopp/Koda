import Foundation
import KodaCore
import KodaNumerics
import KodaTracing
import KodaEvaluation

public struct AdditiveWriterSite: Codable, Equatable, Sendable {
    public let path: String
    public let layer: Int
    public let residualQuantity: SemanticQuantity
    public init(path: String, layer: Int, residualQuantity: SemanticQuantity) { self.path = path; self.layer = layer; self.residualQuantity = residualQuantity }
}
public struct AdditiveCalibrationSample: Codable, Equatable, Sendable {
    public let id: String
    public let prompt: String
    public let group: String // positive/negative, no correctness inference
    public let positions: [Int]? // nil means last prefix token
    public init(id: String, prompt: String, group: String, positions: [Int]? = nil) { self.id = id; self.prompt = prompt; self.group = group; self.positions = positions }
}
public struct AdditiveExperimentConfiguration: Codable, Equatable, Sendable {
    public let schemaVersion: Int
    public let id: String
    public let sites: [AdditiveWriterSite]
    public let calibration: [AdditiveCalibrationSample]
    public let validation: [EvaluationCase]
    public let scoring: ScoringSettings
    public let generationProblems: [GenerationProblem]
    public let generation: GenerationSettings
    public let strength: Double
    public let controlSeeds: [UInt64]
    public let runtimeBakedTolerance: Double
    public let controlNormRelativeTolerance: Double
    public init(id: String, sites: [AdditiveWriterSite], calibration: [AdditiveCalibrationSample], validation: [EvaluationCase], scoring: ScoringSettings, generationProblems: [GenerationProblem], generation: GenerationSettings, strength: Double, controlSeeds: [UInt64], runtimeBakedTolerance: Double, controlNormRelativeTolerance: Double) throws {
        schemaVersion = 1; self.id = id; self.sites = sites; self.calibration = calibration; self.validation = validation; self.scoring = scoring; self.generationProblems = generationProblems; self.generation = generation; self.strength = strength; self.controlSeeds = controlSeeds; self.runtimeBakedTolerance = runtimeBakedTolerance; self.controlNormRelativeTolerance = controlNormRelativeTolerance; try validate()
    }
    public func validate() throws {
        try scoring.validate(); try generation.validate()
        try require(schemaVersion == 1 && !id.isEmpty && id.utf8.count <= 128 && (1...4).contains(sites.count) && Set(sites.map(\.path)).count == sites.count,"Invalid additive experiment/site declaration")
        for site in sites { try require((0..<1024).contains(site.layer) && site.path == "model.layers.\(site.layer).mlp.down_proj" && site.residualQuantity.isResidual,"Initial additive adapter requires explicit MLP writer/residual sites") }
        try require((2...32).contains(calibration.count) && Set(calibration.map(\.id)).count == calibration.count && calibration.contains { $0.group == "positive" } && calibration.contains { $0.group == "negative" },"Calibration needs unique positive/negative cases")
        for sample in calibration {
            try require(["positive","negative"].contains(sample.group) && !sample.id.isEmpty && sample.id.utf8.count <= 128 && !sample.prompt.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty && sample.prompt.utf8.count <= 16384,"Invalid calibration prompt/group")
            if let positions = sample.positions { try require(!positions.isEmpty && positions == positions.sorted() && Set(positions).count == positions.count && positions.allSatisfy { (0..<256).contains($0) },"Invalid explicit calibration positions") }
        }
        try require((1...16).contains(validation.count) && Set(validation.map(\.id)).count == validation.count && (1...16).contains(generationProblems.count) && Set(generationProblems.map(\.id)).count == generationProblems.count,"Invalid additive validation/generation census")
        for sample in validation { try sample.validate() }
        for problem in generationProblems { try problem.validate() }
        let prompts = calibration.map(\.prompt)+validation.map(\.prefix)+generationProblems.map(\.prompt)
        try require(Set(prompts).count == prompts.count,"Calibration/validation/generation prompts must be disjoint")
        try require(strength.isFinite && abs(strength) <= 1 && strength != 0 && (2...4).contains(controlSeeds.count) && Set(controlSeeds).count == controlSeeds.count,"Additive experiment requires nonzero bounded strength and 2...4 distinct controls")
        try require(runtimeBakedTolerance.isFinite && (0...1).contains(runtimeBakedTolerance) && controlNormRelativeTolerance.isFinite && (0.001...0.1).contains(controlNormRelativeTolerance),"Invalid declared additive tolerances")
        try require(generationProblems.count*generation.seeds.count*(2+controlSeeds.count)*generation.maximumNewTokens <= 8192,"Generation experiment exceeds candidate-token budget")
        try require(JSONArtifact.encode(self).count <= 2*1024*1024,"Additive configuration exceeds 2 MiB")
    }
    public static func load(from url: URL) throws -> Self {
        let data = try JSONArtifact.readData(from:url,maximumBytes:2*1024*1024)
        func object(_ value: Any?, keys: Set<String>) throws -> [String:Any] {
            guard let result = value as? [String:Any] else { throw KodaError.invalid("Expected additive configuration object") }
            try require(Set(result.keys).isSubset(of:keys),"Unknown additive configuration fields: \(Set(result.keys).subtracting(keys).sorted())"); return result
        }
        let raw = try object(JSONSerialization.jsonObject(with:data),keys:["schemaVersion","id","sites","calibration","validation","scoring","generationProblems","generation","strength","controlSeeds","runtimeBakedTolerance","controlNormRelativeTolerance"])
        _ = try object(raw["scoring"],keys:["mode","maximumPrefixTokens","maximumContinuationTokens"])
        let generation = try object(raw["generation"],keys:["maximumNewTokens","maximumPrefixTokens","temperature","seeds","thinking"])
        if let thinking = generation["thinking"], !(thinking is NSNull) { _ = try object(thinking,keys:["startToken","endToken","startsInsideThinking"]) }
        for site in raw["sites"] as? [Any] ?? [] { _ = try object(site,keys:["path","layer","residualQuantity"]) }
        for sample in raw["calibration"] as? [Any] ?? [] { _ = try object(sample,keys:["id","prompt","group","positions"]) }
        for sample in raw["validation"] as? [Any] ?? [] { _ = try object(sample,keys:["id","prefix","continuation"]) }
        for problem in raw["generationProblems"] as? [Any] ?? [] { _ = try object(problem,keys:["id","prompt","expectedAnswer","grading"]) }
        let result = try JSONDecoder().decode(Self.self,from:data); try result.validate(); return result
    }
}
public struct WriterCalibration: Codable, Equatable, Sendable {
    public let site: AdditiveWriterSite
    public let rowCount: Int
    public let positiveRows: Int
    public let negativeRows: Int
    public let meanInput: [Double]
    public let meanOutputNorm: Double
    public let positiveResidualMean: [Double]
    public let negativeResidualMean: [Double]
    public let fitted: AdditiveRankOne
    public init(site: AdditiveWriterSite, rowCount: Int, positiveRows: Int, negativeRows: Int, meanInput: [Double], meanOutputNorm: Double, positiveResidualMean: [Double], negativeResidualMean: [Double], fitted: AdditiveRankOne) throws {
        self.site = site; self.rowCount = rowCount; self.positiveRows = positiveRows; self.negativeRows = negativeRows; self.meanInput = meanInput; self.meanOutputNorm = meanOutputNorm; self.positiveResidualMean = positiveResidualMean; self.negativeResidualMean = negativeResidualMean; self.fitted = fitted; try validate()
    }
    public func validate() throws {
        try fitted.validate()
        try require(positiveRows > 0 && negativeRows > 0 && rowCount == positiveRows+negativeRows,"Invalid calibration row census")
        let reconstructed = try AdditiveRankOne(meanInput:meanInput,meanOutputNorm:meanOutputNorm,direction:zip(positiveResidualMean,negativeResidualMean).map(-),strength:fitted.strength)
        try require(positiveResidualMean.count == negativeResidualMean.count && reconstructed == fitted,"Calibration operator disagrees with sufficient statistics")
    }
}
