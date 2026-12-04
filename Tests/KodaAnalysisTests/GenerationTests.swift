import Foundation
import Testing
import KodaCore
import KodaAnalysis

private let generationRun = "DB125EB8-1111-4444-8888-91DCD320D292"
private func ledger(_ arm: String = "base", correctness: [Bool] = [true,false,false,false], lengths: [Int] = [2,4,3,4]) throws -> GenerationLedger {
    let problems = [GenerationProblem(id:"a",prompt:"A",expectedAnswer:"yes"),GenerationProblem(id:"b",prompt:"B",expectedAnswer:"yes")]
    let settings = GenerationSettings(maximumNewTokens:4,seeds:[7,8])
    let samples = try lengths.indices.map { index in
        let tokens = [Int](repeating:3,count:lengths[index]-(lengths[index] < 4 ? 1:0))+(lengths[index] < 4 ? [9]:[])
        return GeneratedSample(problemID:problems[index/2].id,sampleIndex:index%2,seed:settings.seeds[index%2],armID:arm,promptTokenIDs:[1,2],generatedTokenIDs:tokens,responseText:correctness[index] ? "yes":"no",gradedText:correctness[index] ? "yes":"no",finishReason:lengths[index] < 4 ? "stopToken":"tokenLimit",correct:correctness[index],phases:try TokenPhaseCounts.classify(tokens,stopIDs:[9],boundary:nil),forwardCount:tokens.count,cacheOffset:tokens.count+1)
    }
    return try GenerationLedger(runID:generationRun,armID:arm,modelArtifacts:["model":String(repeating:"a",count:64)],specificationSHA256:String(repeating:"b",count:64),settings:settings,problems:problems,stopIDs:[9],thinking:nil,samples:samples,producer:"independent-fixture-1")
}
private func mutatedLedger(_ change: (inout [String:Any]) -> Void) throws -> GenerationLedger {
    var raw = try JSONSerialization.jsonObject(with:JSONArtifact.encode(ledger())) as! [String:Any]
    change(&raw)
    return try JSONDecoder().decode(GenerationLedger.self,from:JSONSerialization.data(withJSONObject:raw))
}

@Test func generationPhasesPartitionMarkersThinkingAnswerAndStop() throws {
    let boundary = ResolvedThinkingBoundary(startID:7,endID:8,startsInsideThinking:false)
    let tokens = [1,7,2,3,8,4,9]
    let phases = try TokenPhaseCounts.classify(tokens,stopIDs:[9],boundary:boundary)
    #expect(phases.thinking == 2 && phases.answer == 1 && phases.unclassified == 1 && phases.markers == 2 && phases.stop == 1)
    #expect(TokenPhaseCounts.answerTokens(tokens,stopIDs:[9],boundary:boundary) == [4])
    let unknown = try TokenPhaseCounts.classify(tokens,stopIDs:[9],boundary:nil)
    #expect(unknown.thinking == nil && unknown.answer == nil && unknown.unclassified == 6)
    #expect(try TokenPhaseCounts.classify([2,8,4,9],stopIDs:[9],boundary:.init(startID:7,endID:8,startsInsideThinking:true)).thinking == 1)
    #expect(throws: KodaError.self) { try TokenPhaseCounts.classify([],stopIDs:[7],boundary:boundary) }
    #expect(throws: KodaError.self) { try TokenPhaseCounts.classify([-1],stopIDs:[9],boundary:nil) }
}

@Test func generationCensusRejectsMissingDuplicateForeignAndLookaheadSamples() throws {
    try ledger().validate()
    for mutation in [0,1,2,3,4,5,6] {
        let altered = try mutatedLedger { raw in
            var samples = raw["samples"] as! [[String:Any]]
            switch mutation {
            case 0: samples.removeLast()
            case 1: samples[1] = samples[0]
            case 2: samples[0]["armID"] = "other"
            case 3: samples[0]["forwardCount"] = 3
            case 4: samples[0]["cacheOffset"] = 4
            case 5: samples[1]["promptTokenIDs"] = [1,3]
            default: samples[0]["generatedTokenIDs"] = [9,3]
            }
            raw["samples"] = samples
        }
        #expect(throws: KodaError.self) { try altered.validate() }
    }
    #expect(throws: KodaError.self) { try mutatedLedger { $0["specificationSHA256"] = String(repeating:"z",count:64) }.validate() }
}

@Test func generationPairingBootstrapsProblemsRatherThanIndependentCompletions() throws {
    let base = try ledger(), candidate = try ledger("fitted",correctness:[true,true,true,false],lengths:[3,2,2,4])
    let comparison = try PairedGenerationComparison.compare(base:base,candidate:candidate,seed:42)
    #expect(comparison.problemCount == 2 && comparison.samplesPerProblem == 2 && comparison.accuracyDelta == 0.5)
    #expect(comparison.accuracyInterval.lower == 0.5 && comparison.accuracyInterval.upper == 0.5)
    #expect(comparison.meanNewTokenDelta == -0.5 && comparison.newTokenInterval.lower == -0.5 && comparison.newTokenInterval.upper == -0.5)
    #expect(comparison.baseCapHits == 2 && comparison.candidateCapHits == 1 && comparison.meanThinkingTokenDelta == nil)
    #expect(throws: KodaError.self) { try PairedGenerationComparison.compare(base:base,candidate:base,seed:42) }
    let foreign = try mutatedLedger { $0["runID"] = UUID().uuidString }
    #expect(throws: KodaError.self) { try PairedGenerationComparison.compare(base:candidate,candidate:foreign,seed:42) }
    let mixed = try mutatedLedger { raw in var settings = raw["settings"] as! [String:Any]; settings["temperature"] = 0.8; raw["settings"] = settings }
    #expect(throws: KodaError.self) { try PairedGenerationComparison.compare(base:candidate,candidate:mixed,seed:42) }
}

@Test func generationEOSOnLastAllowedCandidateStillCountsAsStop() throws {
    let changed = try mutatedLedger { raw in
        var samples = raw["samples"] as! [[String:Any]], sample = samples[1]
        sample["generatedTokenIDs"] = [3,3,3,9]; sample["finishReason"] = "stopToken"
        sample["phases"] = ["unclassified":3,"markers":0,"stop":1]
        samples[1] = sample; raw["samples"] = samples
    }
    try changed.validate()
    #expect(changed.samples[1].phases.stop == 1 && changed.samples[1].forwardCount == 4 && changed.samples[1].cacheOffset == 5)
}

@Test func generationLedgersAreImmutableAndRevalidateOnRead() throws {
    let file = FileManager.default.temporaryDirectory.appendingPathComponent("koda-ledger-\(UUID().uuidString).json")
    defer { try? FileManager.default.removeItem(at:file) }
    let original = try ledger(); try original.writeNew(to:file)
    #expect(try GenerationLedger.load(from:file) == original)
    #expect(throws: (any Error).self) { try original.writeNew(to:file) }
    try JSONArtifact.encode(mutatedLedger { $0["stopIDs"] = [] }).write(to:file)
    #expect(throws: KodaError.self) { try GenerationLedger.load(from:file) }
}

@Test func additiveConfigurationRejectsUnknownNestedFieldsAndLeakedPrompts() throws {
    let root = URL(fileURLWithPath:#filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    let original = try AdditiveExperimentConfiguration.load(from:root.appendingPathComponent("Examples/additive-small.json"))
    let file = FileManager.default.temporaryDirectory.appendingPathComponent("koda-additive-config-\(UUID().uuidString).json")
    defer { try? FileManager.default.removeItem(at:file) }
    for nested in [false,true] {
        var raw = try JSONSerialization.jsonObject(with:JSONArtifact.encode(original)) as! [String:Any]
        if nested { var settings = raw["generation"] as! [String:Any]; settings["temperatur"] = 0; raw["generation"] = settings }
        else { raw["typo"] = 1 }
        try JSONSerialization.data(withJSONObject:raw).write(to:file)
        #expect(throws: KodaError.self) { try AdditiveExperimentConfiguration.load(from:file) }
    }
    var raw = try JSONSerialization.jsonObject(with:JSONArtifact.encode(original)) as! [String:Any]
    var problems = raw["generationProblems"] as! [[String:Any]]; problems[0]["prompt"] = original.calibration[0].prompt; raw["generationProblems"] = problems
    #expect(throws: KodaError.self) { try JSONDecoder().decode(AdditiveExperimentConfiguration.self,from:JSONSerialization.data(withJSONObject:raw)).validate() }
}
