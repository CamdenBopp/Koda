import Foundation
import KodaCore
import KodaEvaluation

public struct GenerationProblem: Codable, Equatable, Sendable {
    public let id: String
    public let prompt: String
    public let expectedAnswer: String
    public let grading: String // trimmedExact or trimmedPrefix, versioned in settings
    public init(id: String, prompt: String, expectedAnswer: String, grading: String = "trimmedExact") { self.id = id; self.prompt = prompt; self.expectedAnswer = expectedAnswer; self.grading = grading }
    public func validate() throws {
        try require(!id.isEmpty && id.utf8.count <= 128 && !prompt.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty && prompt.utf8.count <= 16384 && !expectedAnswer.isEmpty && expectedAnswer.utf8.count <= 4096 && ["trimmedExact","trimmedPrefix"].contains(grading),"Invalid generated-answer fixture")
    }
    public func correct(_ answer: String) -> Bool {
        let text = answer.trimmingCharacters(in:.whitespacesAndNewlines)
        return grading == "trimmedPrefix" ? text.hasPrefix(expectedAnswer):text == expectedAnswer
    }
}
public struct ThinkingBoundary: Codable, Equatable, Sendable {
    public let startToken: String
    public let endToken: String
    public let startsInsideThinking: Bool
    public init(startToken: String, endToken: String, startsInsideThinking: Bool = false) { self.startToken = startToken; self.endToken = endToken; self.startsInsideThinking = startsInsideThinking }
}
public struct ResolvedThinkingBoundary: Codable, Equatable, Sendable {
    public let startID: Int
    public let endID: Int
    public let startsInsideThinking: Bool
    public init(startID: Int, endID: Int, startsInsideThinking: Bool) { self.startID = startID; self.endID = endID; self.startsInsideThinking = startsInsideThinking }
}
public struct GenerationSettings: Codable, Equatable, Sendable {
    public let maximumNewTokens: Int
    public let maximumPrefixTokens: Int
    public let temperature: Double
    public let seeds: [UInt64]
    public let thinking: ThinkingBoundary?
    public init(maximumNewTokens: Int = 16, maximumPrefixTokens: Int = 128, temperature: Double = 0, seeds: [UInt64] = [42], thinking: ThinkingBoundary? = nil) {
        self.maximumNewTokens = maximumNewTokens; self.maximumPrefixTokens = maximumPrefixTokens; self.temperature = temperature; self.seeds = seeds; self.thinking = thinking
    }
    public func validate() throws {
        try require((1...256).contains(maximumNewTokens) && (1...256).contains(maximumPrefixTokens) && temperature.isFinite && (temperature == 0 || (0.05...2).contains(temperature)),"Invalid bounded generation settings")
        try require((1...4).contains(seeds.count) && Set(seeds).count == seeds.count,"Generation requires 1...4 unique sample seeds")
        if let thinking { try require(!thinking.startToken.isEmpty && !thinking.endToken.isEmpty && thinking.startToken != thinking.endToken && thinking.startToken.utf8.count <= 128 && thinking.endToken.utf8.count <= 128,"Invalid explicit thinking boundaries") }
    }
}
public struct TokenPhaseCounts: Codable, Equatable, Sendable {
    public let thinking: Int?
    public let answer: Int?
    public let unclassified: Int
    public let markers: Int
    public let stop: Int
    public static func classify(_ tokens: [Int], stopIDs: [Int], boundary: ResolvedThinkingBoundary?) throws -> Self {
        try require(!stopIDs.isEmpty && Set(stopIDs).count == stopIDs.count && stopIDs.allSatisfy { $0 >= 0 },"Missing/invalid stop identity")
        if let boundary { try require(boundary.startID >= 0 && boundary.endID >= 0 && boundary.startID != boundary.endID && !stopIDs.contains(boundary.startID) && !stopIDs.contains(boundary.endID),"Thinking and stop identities overlap") }
        var phase = boundary?.startsInsideThinking == true ? 1:0, thinking = 0, answer = 0, unclassified = 0, markers = 0, stop = 0
        for token in tokens {
            try require(token >= 0,"Invalid generated token")
            if stopIDs.contains(token) { stop += 1 }
            else if let boundary, token == boundary.startID { markers += 1; phase = 1 }
            else if let boundary, token == boundary.endID { markers += 1; phase = 2 }
            else if phase == 1 { thinking += 1 }
            else if phase == 2 { answer += 1 }
            else { unclassified += 1 }
        }
        return Self(thinking:boundary == nil ? nil:thinking,answer:boundary == nil ? nil:answer,unclassified:unclassified,markers:markers,stop:stop)
    }
    public static func answerTokens(_ tokens: [Int], stopIDs: [Int], boundary: ResolvedThinkingBoundary?) -> [Int] {
        guard let boundary else { return tokens.filter { !stopIDs.contains($0) } }
        var inAnswer = false, result = [Int]()
        for token in tokens {
            if token == boundary.startID { inAnswer = false }
            else if token == boundary.endID { inAnswer = true }
            else if inAnswer && !stopIDs.contains(token) { result.append(token) }
        }
        return result
    }
}
public struct GeneratedSample: Codable, Equatable, Sendable {
    public let problemID: String
    public let sampleIndex: Int
    public let seed: UInt64
    public let armID: String
    public let promptTokenIDs: [Int]
    public let generatedTokenIDs: [Int] // includes terminal EOS candidate, if any
    public let responseText: String
    public let gradedText: String
    public let finishReason: String // stopToken or tokenLimit
    public let correct: Bool
    public let phases: TokenPhaseCounts
    public let forwardCount: Int
    public let cacheOffset: Int
    public init(problemID: String, sampleIndex: Int, seed: UInt64, armID: String, promptTokenIDs: [Int], generatedTokenIDs: [Int], responseText: String, gradedText: String, finishReason: String, correct: Bool, phases: TokenPhaseCounts, forwardCount: Int, cacheOffset: Int) {
        self.problemID = problemID; self.sampleIndex = sampleIndex; self.seed = seed; self.armID = armID; self.promptTokenIDs = promptTokenIDs; self.generatedTokenIDs = generatedTokenIDs; self.responseText = responseText; self.gradedText = gradedText; self.finishReason = finishReason; self.correct = correct; self.phases = phases; self.forwardCount = forwardCount; self.cacheOffset = cacheOffset
    }
}
public struct GenerationLedger: Codable, Equatable, Sendable {
    public let schemaVersion: Int
    public let runID: String
    public let armID: String
    public let modelArtifacts: [String:String]
    public let specificationSHA256: String
    public let settings: GenerationSettings
    public let problems: [GenerationProblem]
    public let stopIDs: [Int]
    public let thinking: ResolvedThinkingBoundary?
    public let samples: [GeneratedSample]
    public let producer: String
    public init(runID: String, armID: String, modelArtifacts: [String:String], specificationSHA256: String, settings: GenerationSettings, problems: [GenerationProblem], stopIDs: [Int], thinking: ResolvedThinkingBoundary?, samples: [GeneratedSample], producer: String) throws {
        schemaVersion = 1; self.runID = runID; self.armID = armID; self.modelArtifacts = modelArtifacts; self.specificationSHA256 = specificationSHA256; self.settings = settings; self.problems = problems; self.stopIDs = stopIDs; self.thinking = thinking; self.samples = samples; self.producer = producer; try validate()
    }
    public func validate() throws {
        try settings.validate()
        func digest(_ value: String) -> Bool { value.utf8.count == 64 && value.utf8.allSatisfy { (48...57).contains($0) || (97...102).contains($0) } }
        try require(schemaVersion == 1 && UUID(uuidString:runID) != nil && !armID.isEmpty && armID.utf8.count <= 128 && !producer.isEmpty && producer.utf8.count <= 4096 && digest(specificationSHA256) && !modelArtifacts.isEmpty && modelArtifacts.count <= 4096 && modelArtifacts.allSatisfy { !$0.key.isEmpty && $0.key.utf8.count <= 1024 && digest($0.value) },"Invalid generation ledger identity")
        try require((1...16).contains(problems.count) && Set(problems.map(\.id)).count == problems.count && samples.count == problems.count*settings.seeds.count && (thinking != nil) == (settings.thinking != nil),"Incomplete generation census/boundaries")
        for problem in problems { try problem.validate() }
        _ = try TokenPhaseCounts.classify([],stopIDs:stopIDs,boundary:thinking)
        if let thinking { try require(thinking.startsInsideThinking == settings.thinking?.startsInsideThinking,"Resolved thinking state differs from declaration") }
        for (index,sample) in samples.enumerated() {
            let problem = problems[index/settings.seeds.count], seedIndex = index%settings.seeds.count
            try require(sample.problemID == problem.id && sample.sampleIndex == seedIndex && sample.seed == settings.seeds[seedIndex] && sample.armID == armID,"Generation ordering/duplicate/pair identity mismatch")
            try require((1...settings.maximumPrefixTokens).contains(sample.promptTokenIDs.count) && sample.promptTokenIDs.allSatisfy { $0 >= 0 } && (1...settings.maximumNewTokens).contains(sample.generatedTokenIDs.count),"Generation token bounds exceeded")
            try require(sample.promptTokenIDs == samples[index-seedIndex].promptTokenIDs && sample.responseText.utf8.count <= 1024*1024 && sample.gradedText.utf8.count <= 1024*1024,"Generation prompt identity/text bounds mismatch")
            if thinking?.startsInsideThinking == true { try require((sample.promptTokenIDs.lastIndex(of:thinking!.startID) ?? -1) > (sample.promptTokenIDs.lastIndex(of:thinking!.endID) ?? -1),"Prompt lacks declared open thinking boundary") }
            let stopped = stopIDs.contains(sample.generatedTokenIDs.last!)
            try require(sample.finishReason == (stopped ? "stopToken":"tokenLimit") && (stopped || sample.generatedTokenIDs.count == settings.maximumNewTokens) && sample.generatedTokenIDs.dropLast().allSatisfy { !stopIDs.contains($0) },"Invalid generation stopping/cap evidence")
            try require(sample.phases == TokenPhaseCounts.classify(sample.generatedTokenIDs,stopIDs:stopIDs,boundary:thinking) && sample.correct == problem.correct(sample.gradedText),"Generation phase/grading mismatch")
            try require(sample.forwardCount == sample.generatedTokenIDs.count && sample.cacheOffset == sample.promptTokenIDs.count+sample.generatedTokenIDs.count-1,"Generation lookahead/cache census mismatch")
        }
    }
    public func writeNew(to url: URL) throws { try validate(); try require(JSONArtifact.encode(self).count <= 16*1024*1024,"Generation ledger exceeds 16 MiB"); try JSONArtifact.writeNew(self,to:url) }
    public static func load(from url: URL) throws -> Self {
        let ledger = try JSONDecoder().decode(Self.self,from:JSONArtifact.readData(from:url,maximumBytes:16*1024*1024)); try ledger.validate(); return ledger
    }
}
public struct PairedGenerationComparison: Codable, Sendable {
    public let baseArm: String
    public let candidateArm: String
    public let problemCount: Int
    public let samplesPerProblem: Int
    public let accuracyDelta: Double
    public let accuracyInterval: ConfidenceInterval
    public let meanNewTokenDelta: Double
    public let newTokenInterval: ConfidenceInterval
    public let meanThinkingTokenDelta: Double?
    public let baseCapHits: Int
    public let candidateCapHits: Int
    public static func compare(base: GenerationLedger, candidate: GenerationLedger, seed: UInt64) throws -> Self {
        try base.validate(); try candidate.validate()
        try require(base.armID != candidate.armID && base.runID == candidate.runID && base.specificationSHA256 == candidate.specificationSHA256 && base.modelArtifacts == candidate.modelArtifacts && base.problems == candidate.problems && base.settings == candidate.settings && base.stopIDs == candidate.stopIDs && base.thinking == candidate.thinking && base.producer == candidate.producer && base.samples.map(\.promptTokenIDs) == candidate.samples.map(\.promptTokenIDs),"Generation arms have different pairing/settings/tokenization")
        var accuracy = [Double](), tokens = [Double](), thinking = [Double]()
        let count = base.settings.seeds.count
        for index in base.problems.indices {
            let range = index*count..<(index+1)*count
            accuracy.append(range.reduce(0) { $0+(candidate.samples[$1].correct ? 1.0:0)-(base.samples[$1].correct ? 1.0:0) }/Double(count))
            tokens.append(range.reduce(0) { $0+Double(candidate.samples[$1].generatedTokenIDs.count-base.samples[$1].generatedTokenIDs.count) }/Double(count))
            if base.thinking != nil { thinking.append(range.reduce(0) { $0+Double(candidate.samples[$1].phases.thinking!-base.samples[$1].phases.thinking!) }/Double(count)) }
        }
        return Self(baseArm:base.armID,candidateArm:candidate.armID,problemCount:base.problems.count,samplesPerProblem:count,accuracyDelta:accuracy.reduce(0,+)/Double(accuracy.count),accuracyInterval:try Uncertainty.bootstrapMean95(accuracy,seed:seed),meanNewTokenDelta:tokens.reduce(0,+)/Double(tokens.count),newTokenInterval:try Uncertainty.bootstrapMean95(tokens,seed:seed),meanThinkingTokenDelta:thinking.isEmpty ? nil:thinking.reduce(0,+)/Double(thinking.count),baseCapHits:base.samples.filter { $0.finishReason == "tokenLimit" }.count,candidateCapHits:candidate.samples.filter { $0.finishReason == "tokenLimit" }.count)
    }
}
