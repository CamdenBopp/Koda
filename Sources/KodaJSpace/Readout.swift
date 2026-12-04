import Foundation
import KodaCore

public struct JSpaceTokenScore: Codable, Equatable, Sendable, Identifiable {
    public let tokenID: Int
    public let display: String
    public let score: Double
    public let rank: Int // one-based, full vocabulary, ascending ID breaks exact ties
    public var id: Int { tokenID }
    public init(tokenID: Int, display: String, score: Double, rank: Int) { self.tokenID = tokenID; self.display = display; self.score = score; self.rank = rank }
}
public enum JSpaceVocabulary {
    public static func ranked(_ scores: [Float], topK: Int, tracked: [Int], display: (Int) -> String) throws -> (top: [JSpaceTokenScore],tracked: [JSpaceTokenScore]) {
        try require((2...262144).contains(scores.count) && scores.allSatisfy(\.isFinite) && (1...min(20,scores.count)).contains(topK) && tracked.count <= 128 && Set(tracked).count == tracked.count && tracked.allSatisfy { scores.indices.contains($0) },"Invalid J-space vocabulary/ranking request")
        let order = scores.indices.sorted { scores[$0] == scores[$1] ? $0 < $1:scores[$0] > scores[$1] }
        var rank = [Int](repeating:0,count:scores.count); for (index,token) in order.enumerated() { rank[token] = index+1 }
        func result(_ token: Int) -> JSpaceTokenScore { JSpaceTokenScore(tokenID:token,display:display(token),score:Double(scores[token]),rank:rank[token]) }
        return (Array(order.prefix(topK)).map(result),tracked.map(result))
    }
}
public struct JSpaceResidualRows: Codable, Equatable, Sendable {
    public let layer: Int
    public let values: [Float] // selected position, hidden coordinate
    public init(layer: Int, values: [Float]) { self.layer = layer; self.values = values }
}
public struct JSpaceCell: Codable, Equatable, Sendable, Identifiable {
    public let layer: Int
    public let position: Int
    public let kind: String // jacobian, ordinaryLogitLens, modelOutput
    public let top: [JSpaceTokenScore]
    public let tracked: [JSpaceTokenScore]
    public var id: String { "\(kind):\(layer):\(position)" }
    public init(layer: Int, position: Int, kind: String, top: [JSpaceTokenScore], tracked: [JSpaceTokenScore]) { self.layer = layer; self.position = position; self.kind = kind; self.top = top; self.tracked = tracked }
}
public struct JSpaceReadout: Codable, Equatable, Sendable {
    public let schemaVersion: Int
    public let kind: String
    public let runID: String
    public let lensSHA256: String
    public let binding: JSpaceBinding
    public let prompt: String
    public let inputTokenIDs: [Int]
    public let tokenDisplays: [String]
    public let positions: [Int]
    public let sourceLayers: [Int]
    public let residuals: [JSpaceResidualRows]
    public let trackedTokenIDs: [Int]
    public let cells: [JSpaceCell]
    public let topK: Int
    public let decoderMaximumError: Double
    public let producer: String
    public init(runID: String, lensSHA256: String, binding: JSpaceBinding, prompt: String, inputTokenIDs: [Int], tokenDisplays: [String], positions: [Int], sourceLayers: [Int], residuals: [JSpaceResidualRows], trackedTokenIDs: [Int], cells: [JSpaceCell], topK: Int, decoderMaximumError: Double) throws {
        schemaVersion = 1; kind = "koda-jspace-readout"; self.runID = runID; self.lensSHA256 = lensSHA256; self.binding = binding; self.prompt = prompt; self.inputTokenIDs = inputTokenIDs; self.tokenDisplays = tokenDisplays; self.positions = positions; self.sourceLayers = sourceLayers; self.residuals = residuals; self.trackedTokenIDs = trackedTokenIDs; self.cells = cells; self.topK = topK; self.decoderMaximumError = decoderMaximumError; producer = binding.producer; try validate()
    }
    public func validate() throws {
        try binding.validate(); try jrequireText(prompt,max:16384)
        try require(schemaVersion == 1 && kind == "koda-jspace-readout" && UUID(uuidString:runID) != nil && jdigest(lensSHA256) && producer == binding.producer && decoderMaximumError.isFinite && (0...1e-5).contains(decoderMaximumError),"Invalid J-space readout/decoder identity")
        try require((1...64).contains(inputTokenIDs.count) && inputTokenIDs.allSatisfy { (0..<binding.vocabulary).contains($0) } && tokenDisplays.count == inputTokenIDs.count && tokenDisplays.allSatisfy { $0.utf8.count <= 4096 } && (1...16).contains(positions.count) && Set(positions).count == positions.count && positions.allSatisfy { inputTokenIDs.indices.contains($0) },"Invalid J-space token/position census")
        try require((1...4).contains(sourceLayers.count) && sourceLayers == sourceLayers.sorted() && Set(sourceLayers).count == sourceLayers.count && sourceLayers.allSatisfy { $0 >= 0 && $0 < binding.layerCount-1 } && residuals.map(\.layer) == sourceLayers+[binding.layerCount-1],"Invalid J-space layer/residual census")
        for residual in residuals { try require(residual.values.count == positions.count*binding.width && residual.values.allSatisfy(\.isFinite),"Invalid J-space residual axes/values") }
        try require((1...min(20,binding.vocabulary)).contains(topK) && trackedTokenIDs.count <= 128 && trackedTokenIDs == trackedTokenIDs.sorted() && Set(trackedTokenIDs).count == trackedTokenIDs.count && trackedTokenIDs.allSatisfy { (0..<binding.vocabulary).contains($0) },"Invalid J-space tracked vocabulary")
        let expected = Set((sourceLayers.flatMap { layer in positions.flatMap { p in ["jacobian:\(layer):\(p)","ordinaryLogitLens:\(layer):\(p)"] } })+positions.map { "modelOutput:\(binding.layerCount-1):\($0)" })
        try require(cells.count == expected.count && Set(cells.map(\.id)) == expected,"Missing/duplicate J-space cells")
        for cell in cells {
            try require(cell.top.count == topK && cell.top.map(\.rank) == Array(1...topK) && Set(cell.top.map(\.tokenID)).count == topK && cell.tracked.map(\.tokenID) == trackedTokenIDs && Set(cell.tracked.map(\.rank)).count == cell.tracked.count,"Invalid J-space cell ranking census")
            for token in cell.top+cell.tracked { try require((0..<binding.vocabulary).contains(token.tokenID) && (1...binding.vocabulary).contains(token.rank) && token.score.isFinite && Double(Float(token.score)) == token.score && token.display.utf8.count <= 4096,"Invalid J-space Float32 vocabulary score") }
            for index in cell.top.indices.dropFirst() { let a = cell.top[index-1], b = cell.top[index]; try require(a.score > b.score || (a.score == b.score && a.tokenID < b.tokenID),"Invalid J-space full-vocabulary tie order") }
            for token in cell.tracked { if let top = cell.top.first(where: { $0.tokenID == token.tokenID }) { try require(token == top,"Tracked/top J-space score mismatch") } }
            for token in cell.tracked where token.rank <= topK { try require(cell.top[token.rank-1] == token,"Tracked J-space rank contradicts saved top list") }
        }
    }
    public func writeNew(to url: URL) throws { try validate(); try require(JSONArtifact.encode(self).count <= 16*1024*1024,"J-space readout exceeds 16 MiB"); try JSONArtifact.writeNew(self,to:url) }
    public static func load(from url: URL) throws -> Self { let value = try JSONDecoder().decode(Self.self,from:JSONArtifact.readData(from:url,maximumBytes:16*1024*1024)); try value.validate(); return value }
}

public struct JSpacePromptFit: Codable, Equatable, Sendable {
    public let id: String
    public let text: String
    public let inputTokenIDs: [Int]
    public let validPositions: [Int]
    public let operators: [JSpaceOperator]
    public init(id: String, text: String, inputTokenIDs: [Int], validPositions: [Int], operators: [JSpaceOperator]) { self.id = id; self.text = text; self.inputTokenIDs = inputTokenIDs; self.validPositions = validPositions; self.operators = operators }
}
public struct JSpaceFitArchive: Codable, Sendable {
    public let schemaVersion: Int
    public let configuration: JSpaceConfiguration
    public let lens: JSpaceLens
    public let prompts: [JSpacePromptFit]
    public init(configuration: JSpaceConfiguration, lens: JSpaceLens, prompts: [JSpacePromptFit]) throws { schemaVersion = 1; self.configuration = configuration; self.lens = lens; self.prompts = prompts; try validate() }
    public func validate() throws {
        try configuration.validate(); try lens.validate()
        try require(prompts.count*lens.operators.count*lens.binding.width*lens.binding.width <= 2_097_152,"J-space calibration coefficient budget exceeded")
        try require(schemaVersion == 1 && prompts.count == lens.promptCount && prompts.count == configuration.calibration.count && prompts.map(\.id) == configuration.calibration.map(\.id) && prompts.map(\.text) == configuration.calibration.map(\.text) && lens.operators.map(\.layer) == configuration.sourceLayers && lens.skipFirst == configuration.skipFirst && lens.maximumTokens == configuration.maximumTokens,"J-space fit archive/calibration identity mismatch")
        for prompt in prompts {
            try require(prompt.inputTokenIDs.count <= lens.maximumTokens && prompt.inputTokenIDs.count > lens.skipFirst+1 && prompt.inputTokenIDs.allSatisfy { (0..<lens.binding.vocabulary).contains($0) } && prompt.validPositions == Array(lens.skipFirst..<(prompt.inputTokenIDs.count-1)) && prompt.operators.map(\.layer) == configuration.sourceLayers && prompt.operators.allSatisfy { $0.width == lens.binding.width },"J-space calibration token/matrix census mismatch")
        }
        try require(JSpaceOperator.mean(prompts.map(\.operators)) == lens.operators,"J-space matrices disagree with equal-prompt Float32 mean")
    }
    public func writeNew(to url: URL) throws { try validate(); try require(JSONArtifact.encode(self).count <= 80*1024*1024,"J-space fit archive exceeds JSON budget"); try JSONArtifact.writeNew(self,to:url) }
    public static func load(from url: URL) throws -> Self { let value = try JSONDecoder().decode(Self.self,from:JSONArtifact.readData(from:url,maximumBytes:80*1024*1024)); try value.validate(); return value }
}

extension JSpaceResidualRows {
    private enum CodingKeys: String, CodingKey { case layer,values }
    public init(from decoder: any Decoder) throws { let c = try decoder.container(keyedBy:CodingKeys.self); layer = try c.decode(Int.self,forKey:.layer); values = try jarray(Float.self,c,.values,maximum:16384) }
}
extension JSpaceCell {
    private enum CodingKeys: String, CodingKey { case layer,position,kind,top,tracked }
    public init(from decoder: any Decoder) throws { let c = try decoder.container(keyedBy:CodingKeys.self); layer = try c.decode(Int.self,forKey:.layer); position = try c.decode(Int.self,forKey:.position); kind = try c.decode(String.self,forKey:.kind); top = try jarray(JSpaceTokenScore.self,c,.top,maximum:20); tracked = try jarray(JSpaceTokenScore.self,c,.tracked,maximum:128) }
}
extension JSpaceReadout {
    private enum CodingKeys: String, CodingKey { case schemaVersion,kind,runID,lensSHA256,binding,prompt,inputTokenIDs,tokenDisplays,positions,sourceLayers,residuals,trackedTokenIDs,cells,topK,decoderMaximumError,producer }
    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy:CodingKeys.self)
        schemaVersion = try c.decode(Int.self,forKey:.schemaVersion); kind = try c.decode(String.self,forKey:.kind); runID = try c.decode(String.self,forKey:.runID); lensSHA256 = try c.decode(String.self,forKey:.lensSHA256); binding = try c.decode(JSpaceBinding.self,forKey:.binding); prompt = try c.decode(String.self,forKey:.prompt); topK = try c.decode(Int.self,forKey:.topK); decoderMaximumError = try c.decode(Double.self,forKey:.decoderMaximumError); producer = try c.decode(String.self,forKey:.producer)
        inputTokenIDs = try jarray(Int.self,c,.inputTokenIDs,maximum:64); tokenDisplays = try jarray(String.self,c,.tokenDisplays,maximum:64); positions = try jarray(Int.self,c,.positions,maximum:16); sourceLayers = try jarray(Int.self,c,.sourceLayers,maximum:4); residuals = try jarray(JSpaceResidualRows.self,c,.residuals,maximum:5); trackedTokenIDs = try jarray(Int.self,c,.trackedTokenIDs,maximum:128); cells = try jarray(JSpaceCell.self,c,.cells,maximum:144)
    }
}
extension JSpacePromptFit {
    private enum CodingKeys: String, CodingKey { case id,text,inputTokenIDs,validPositions,operators }
    public init(from decoder: any Decoder) throws { let c = try decoder.container(keyedBy:CodingKeys.self); id = try c.decode(String.self,forKey:.id); text = try c.decode(String.self,forKey:.text); inputTokenIDs = try jarray(Int.self,c,.inputTokenIDs,maximum:64); validPositions = try jarray(Int.self,c,.validPositions,maximum:64); operators = try jarray(JSpaceOperator.self,c,.operators,maximum:4) }
}
extension JSpaceFitArchive {
    private enum CodingKeys: String, CodingKey { case schemaVersion,configuration,lens,prompts }
    public init(from decoder: any Decoder) throws { let c = try decoder.container(keyedBy:CodingKeys.self); schemaVersion = try c.decode(Int.self,forKey:.schemaVersion); configuration = try c.decode(JSpaceConfiguration.self,forKey:.configuration); lens = try c.decode(JSpaceLens.self,forKey:.lens); prompts = try jarray(JSpacePromptFit.self,c,.prompts,maximum:8) }
}
