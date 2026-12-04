import Foundation
import Testing
import KodaCore
import KodaTracing
import KodaEvaluation
import KodaAnalysis

@Test func attentionContextPatchingPreservesHeadsAndFutureTeacherForcedRows() throws {
    let hashes = ["model":String(repeating:"a",count:64)]
    let source = try SemanticSnapshot(modelArtifacts:hashes,producer:"fixture",modelType:"qwen2",layer:2,quantity:.attentionContext,source:"runtime-cache-attention",prompt:"A B",inputTokenIDs:[1,2],originalShape:[1,2,2,2],dtype:"bfloat16",positions:[1],values:[3,4,7,8])
    let snapshot = try AttentionContextSnapshot(observation:source)
    let plan = try AttentionContextPatchPlan(snapshot:snapshot,targetTokenIDs:[2,3],alignment:[InvocationTokenAlignment(sourcePosition:1,targetPosition:0)],modelArtifacts:hashes,producer:"fixture",layer:2)
    let payload = try plan.replacement(shape:[1,2,3,2],dtype:"bfloat16")
    #expect(payload.mask == [true,false,false,true,false,false])
    #expect(payload.values == [3,4,0,0,0,0,7,8,0,0,0,0])
    #expect(throws: KodaError.self) { try plan.replacement(shape:[1,1,3,2],dtype:"bfloat16") }
    #expect(throws: KodaError.self) { try plan.replacement(shape:[1,2,3,2],dtype:"float32") }
    #expect(throws: KodaError.self) { try AttentionContextPatchPlan(snapshot:snapshot,targetTokenIDs:[1],alignment:[InvocationTokenAlignment(sourcePosition:0,targetPosition:0)],modelArtifacts:hashes,producer:"fixture",layer:2) }
}
@Test func causalRecoveryIsUnclippedAndUndefinedWithoutPositiveCleanGap() throws {
    #expect(try CausalEffect(cleanNLL:1,corruptedNLL:3,patchedNLL:0).recoveryFraction == 1.5)
    #expect(try CausalEffect(cleanNLL:3,corruptedNLL:1,patchedNLL:0).recoveryFraction == nil)
    #expect(try CausalEffect(cleanNLL:1,corruptedNLL:3,patchedNLL:5).nllGain == -2)
    #expect(throws: KodaError.self) { try CausalEffect(cleanNLL:0,corruptedNLL:1e-5,patchedNLL:Double.greatestFiniteMagnitude) }
}
@Test func uncertaintyUsesCasesAndHasDeterministicConservativeBounds() throws {
    let allCorrect = try Uncertainty.wilson95(successes:10,total:10)
    #expect(allCorrect.lower > 0.72 && allCorrect.lower < 0.73 && allCorrect.upper == 1)
    let half = try Uncertainty.wilson95(successes:50,total:100)
    #expect(abs(half.lower-0.40383153)<1e-7 && abs(half.upper-0.59616847)<1e-7)
    #expect(try Uncertainty.bootstrapMean95([2,2,2],seed:42).lower == 2)
    #expect(try Uncertainty.bootstrapMean95([-2,0,3,8],seed:42) == Uncertainty.bootstrapMean95([-2,0,3,8],seed:42))
    #expect(throws: KodaError.self) { try Uncertainty.wilson95(successes:0,total:0) }
}
@Test func causalConfigurationRejectsSplitLeakageAmbiguousMappingsAndMissingAudit() throws {
    let root = URL(fileURLWithPath:#filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    let file = root.appendingPathComponent("Examples/causal-geography.json")
    let original = try CausalSweepConfiguration.load(from:file); try original.validate()
    var raw = try JSONSerialization.jsonObject(with:Data(contentsOf:file)) as! [String:Any]
    var pairs = raw["pairs"] as! [[String:Any]]
    pairs[4]["cleanPrompt"] = pairs[0]["cleanPrompt"]; raw["pairs"] = pairs
    #expect(throws: KodaError.self) { try JSONDecoder().decode(CausalSweepConfiguration.self,from:JSONSerialization.data(withJSONObject:raw)).validate() }
    raw = try JSONSerialization.jsonObject(with:Data(contentsOf:file)) as! [String:Any]
    pairs = raw["pairs"] as! [[String:Any]]
    pairs[0]["alignment"] = [["sourcePosition":0,"targetPosition":1],["sourcePosition":1,"targetPosition":1]]; raw["pairs"] = pairs
    #expect(throws: KodaError.self) { try JSONDecoder().decode(CausalSweepConfiguration.self,from:JSONSerialization.data(withJSONObject:raw)).validate() }
    raw = try JSONSerialization.jsonObject(with:Data(contentsOf:file)) as! [String:Any]
    pairs = raw["pairs"] as! [[String:Any]]
    for index in pairs.indices { pairs[index]["split"] = "discovery" }; raw["pairs"] = pairs
    #expect(throws: KodaError.self) { try JSONDecoder().decode(CausalSweepConfiguration.self,from:JSONSerialization.data(withJSONObject:raw)).validate() }
    raw = try JSONSerialization.jsonObject(with:Data(contentsOf:file)) as! [String:Any]; raw["typo"] = false
    let temporary = FileManager.default.temporaryDirectory.appendingPathComponent("koda-causal-unknown-\(UUID().uuidString).json")
    defer { try? FileManager.default.removeItem(at:temporary) }
    try JSONSerialization.data(withJSONObject:raw).write(to:temporary)
    #expect(throws: KodaError.self) { try CausalSweepConfiguration.load(from:temporary) }
}
@Test func publicBenchmarkPreservesNumericLabelsAndDisjointFrozenQuestions() throws {
    let root = URL(fileURLWithPath:#filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    let benchmark = try MultipleChoiceBenchmark.load(from:root.appendingPathComponent("Examples/Data/ARCChallenge/benchmark.json"))
    #expect(benchmark.questions.filter { $0.split == "test" }.count == 64 && benchmark.questions.filter { $0.split == "validation" }.count == 16)
    let numeric = MultipleChoiceQuestion(id:"numeric",question:"Independently authored fixture",choices:.init(text:["red","green","blue"],label:["1","2","3"]),answerKey:"2")
    try numeric.validate(); #expect(numeric.prompt.contains("2. green") && numeric.answerKey == "2")
}
@Test func preservationConstraintsRejectDamagingWinnerAndKeepDeterministicFeasibleTies() throws {
    let evidence = [
        CausalSelectionEvidence(siteID:"damaging",discoveryMeanNLLGain:4,maximumPreservationNLLIncrease:3,maximumPreservationForwardKL:2),
        CausalSelectionEvidence(siteID:"first",discoveryMeanNLLGain:1,maximumPreservationNLLIncrease:0.2,maximumPreservationForwardKL:0.1),
        CausalSelectionEvidence(siteID:"second",discoveryMeanNLLGain:1,maximumPreservationNLLIncrease:0.1,maximumPreservationForwardKL:0.01)
    ]
    let policy = CausalSelectionPolicy(minimumDiscoveryMeanNLLGain:0.1,maximumPreservationNLLIncrease:0.2,maximumPreservationForwardKL:0.1)
    let decision = try CausalSelectionDecision.decide(evidence:evidence,policy:policy)
    #expect(decision.status == .selected && decision.selectedSiteID == "first")
    #expect(decision.candidates[0].checks.filter { !$0.passed }.count == 2 && decision.candidates[1].feasible)
    #expect(try CausalSelectionDecision.decide(evidence:evidence,policy:nil).selectedSiteID == "damaging")
    let none = try CausalSelectionDecision.decide(evidence:evidence,policy:.init(minimumDiscoveryMeanNLLGain:5))
    #expect(none.status == .noFeasibleSite && none.selectedSiteID == nil && none.candidates.allSatisfy { !$0.feasible })
    #expect(throws: KodaError.self) { try CausalSelectionDecision.decide(evidence:evidence,policy:.init(maximumPreservationForwardKL:-1)) }
    #expect(throws: KodaError.self) { try CausalSelectionDecision.decide(evidence:evidence,policy:.init(minimumDiscoveryMeanNLLGain:.nan)) }
}
@Test func legacyCausalConfigurationPreservesAbsentPolicyAndNumericFields() throws {
    let root = URL(fileURLWithPath:#filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    let configuration = try CausalSweepConfiguration.load(from:root.appendingPathComponent("Examples/causal-geography.json"))
    #expect(!configuration.usesVersion2 && configuration.resolvedNumerics == .rowwiseFloat32)
    let raw = try JSONSerialization.jsonObject(with:JSONArtifact.encode(configuration)) as! [String:Any]
    #expect(raw["numerics"] == nil && raw["selectionPolicy"] == nil)
    var modern = raw; modern["numerics"] = "batchedFloat32"; modern["selectionPolicy"] = ["maximumPreservationForwardKL":0.1]
    let decoded = try JSONDecoder().decode(CausalSweepConfiguration.self,from:JSONSerialization.data(withJSONObject:modern))
    try decoded.validate(); #expect(decoded.usesVersion2 && decoded.resolvedNumerics == .batchedFloat32)
}
