import Foundation
import Testing
import Koda

@Test func jspaceBenchmarkFreezesExplicitPositionsAndRejectsPriorPromptOverlap() throws {
    let prompt = JSpacePrompt(id:"held-out",text:"The red ball rolled past the open door.",positions:[-3,-2])
    let config = try JSpaceBenchmarkConfiguration(id:"fixture",sourceLayers:[0],minimumPosition:2,maximumTokens:16,repetitions:2,prompts:[prompt])
    #expect(try config.positions(for:prompt,tokenCount:8) == [5,6])
    #expect(throws: KodaError.self) { try config.positions(for:prompt,tokenCount:4) }
    #expect(throws: KodaError.self) { try config.positions(for:prompt,tokenCount:17) }
    #expect(throws: KodaError.self) { try config.validateExclusions([" THE RED  BALL ROLLED PAST THE OPEN DOOR. "]) }
    #expect(throws: KodaError.self) { try config.validateExclusions(["The red ball rolled"]) }
    #expect(throws: KodaError.self) { try JSpaceBenchmarkConfiguration(id:"fixture",sourceLayers:[0],prompts:[JSpacePrompt(id:"x",text:"X")]) }
    let aliases = JSpacePrompt(id:"alias",text:"Other",positions:[1,-3])
    #expect(throws: KodaError.self) { try config.positions(for:aliases,tokenCount:4) }
    #expect(throws: KodaError.self) { try config.positions(for:JSpacePrompt(id:"empty",text:"Empty",positions:[]),tokenCount:8) }
    try config.validateExclusions(["An unrelated paragraph about music."])
}
@Test func jspaceBenchmarkMetricsKeepPromptWeightSeparateFromTokenWeight() throws {
    func row(_ position: Int, _ j: Int, _ o: Int) -> JSpaceAgreement { JSpaceAgreement(layer:0,position:position,modelTokenID:3,jacobianTopTokenID:j == 1 ? 3:0,ordinaryTopTokenID:o == 1 ? 3:0,jacobianRank:j,ordinaryRank:o) }
    let summary = try JSpaceLayerAgreement.summarize([[row(0,1,11)],[row(0,11,1),row(1,11,1),row(2,11,1)]],layer:0)
    #expect(summary.promptCount == 2 && summary.positionCount == 4)
    #expect(summary.jacobian.top1Agreement == 0.5 && summary.ordinary.hitAt10 == 0.5)
    #expect(summary.tokenWeightedJacobian.top1Agreement == 0.25 && summary.tokenWeightedOrdinary.top1Agreement == 0.75)
    #expect(summary.jacobian.meanRank == 6)
    #expect(abs(summary.jacobian.meanReciprocalRank-(1+1.0/11)/2) < 1e-15)
    #expect(throws: KodaError.self) { try JSpaceAgreementMetrics(ranks:[]) }
    #expect(throws: KodaError.self) { try JSpaceAgreementMetrics(ranks:[0]) }
    #expect(throws: KodaError.self) { try JSpaceLayerAgreement.summarize([[row(0,1,1),row(0,2,2)]],layer:0) }
}
@Test func jspaceBenchmarkMeasuresModelPredictionRatherThanCorpusNextToken() throws {
    let binding = JSpaceBinding(modelID:"synthetic",artifacts:["weights":String(repeating:"a",count:64)],architecture:"synthetic",width:1,vocabulary:12,layerCount:2,compute:"all-real-parameters-float32;raw-text-special-tokens;nil-cache",decoder:"rmsnorm+dense-head",producer:"fixture")
    let actual = try JSpaceVocabulary.ranked((0..<12).map(Float.init),topK:10,tracked:[11],display:{ String($0) })
    let ordinary = try JSpaceVocabulary.ranked([Float](repeating:0,count:12),topK:10,tracked:[11],display:{ String($0) })
    let cells = [JSpaceCell(layer:0,position:0,kind:"jacobian",top:actual.top,tracked:actual.tracked),JSpaceCell(layer:0,position:0,kind:"ordinaryLogitLens",top:ordinary.top,tracked:ordinary.tracked),JSpaceCell(layer:1,position:0,kind:"modelOutput",top:actual.top,tracked:actual.tracked)]
    let readout = try JSpaceReadout(runID:UUID().uuidString,lensSHA256:String(repeating:"b",count:64),binding:binding,prompt:"Fixture",inputTokenIDs:[2,4],tokenDisplays:["a","b"],positions:[0],sourceLayers:[0],residuals:[JSpaceResidualRows(layer:0,values:[0]),JSpaceResidualRows(layer:1,values:[0])],trackedTokenIDs:[11],cells:cells,topK:10,decoderMaximumError:0)
    let rows = try JSpaceAgreement.measure(readout,layers:[0])
    #expect(rows[0].modelTokenID == 11 && rows[0].modelTokenID != readout.inputTokenIDs[1])
    #expect(rows[0].jacobianRank == 1 && rows[0].ordinaryRank == 12 && rows[0].ordinaryTopTokenID == 0)
    #expect(throws: KodaError.self) { try JSpaceAgreement.measure(readout,layers:[1]) }
}
@Test func jspaceBenchmarkConfigurationRejectsUnknownKeysAndPreservesFingerprint() throws {
    let config = try JSpaceBenchmarkConfiguration(id:"fixture",sourceLayers:[0],prompts:[JSpacePrompt(id:"a",text:"Unique sentence",positions:[-2])])
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent("jspace-benchmark-\(UUID().uuidString)"); defer { try? FileManager.default.removeItem(at:directory) }
    let url = directory.appendingPathComponent("configuration.json")
    try JSONArtifact.writeNew(config,to:url)
    #expect(try JSpaceBenchmarkConfiguration.load(from:url).fingerprint == config.fingerprint)
    var raw = try JSONSerialization.jsonObject(with:JSONArtifact.encode(config)) as! [String:Any]; raw["selectBest"] = true
    try JSONSerialization.data(withJSONObject:raw).write(to:url)
    #expect(throws: KodaError.self) { try JSpaceBenchmarkConfiguration.load(from:url) }
}
