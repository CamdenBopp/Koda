import Foundation
import Testing
import Koda

private func jspaceBinding() -> JSpaceBinding { JSpaceBinding(modelID:"independent-untrained-fixture",artifacts:["weights":String(repeating:"a",count:64)],architecture:"synthetic",width:2,vocabulary:4,layerCount:2,compute:"all-real-parameters-float32;raw-text-special-tokens;nil-cache",decoder:"rmsnorm+dense-head",producer:"independent-jspace-fixture-1") }
private func jspaceReadout() throws -> JSpaceReadout {
    let binding = jspaceBinding(), lens = try JSpaceLens(binding:binding,skipFirst:0,maximumTokens:8,promptCount:1,operators:[JSpaceOperator(layer:0,width:2,values:[1,2,3,4])])
    let top = [JSpaceTokenScore(tokenID:1,display:" alpha",score:2,rank:1),JSpaceTokenScore(tokenID:0,display:"beta",score:1,rank:2)]
    return try JSpaceReadout(runID:lens.runID,lensSHA256:lens.fingerprint,binding:binding,prompt:"Fixture",inputTokenIDs:[0],tokenDisplays:["Fixture"],positions:[0],sourceLayers:[0],residuals:[JSpaceResidualRows(layer:0,values:[1,2]),JSpaceResidualRows(layer:1,values:[3,4])],trackedTokenIDs:[1],cells:[JSpaceCell(layer:0,position:0,kind:"jacobian",top:top,tracked:[top[0]]),JSpaceCell(layer:0,position:0,kind:"ordinaryLogitLens",top:top,tracked:[top[0]]),JSpaceCell(layer:1,position:0,kind:"modelOutput",top:top,tracked:[top[0]])],topK:2,decoderMaximumError:0)
}
@Test func jspaceOperatorsKeepTargetSourceOrientationAndFloat32PromptMeans() throws {
    let a = try JSpaceOperator(layer:0,width:2,values:[1,2,3,4]), b = try JSpaceOperator(layer:0,width:2,values:[5,6,7,8])
    #expect(try a.transport([5,6]) == [17,39])
    #expect(try JSpaceOperator.mean([[a],[b]])[0].values == [3,4,5,6])
    #expect(throws: KodaError.self) { try JSpaceOperator(layer:0,width:2,values:[.nan,2,3,4]) }
    #expect(throws: KodaError.self) { try a.transport([1]) }
    #expect(throws: KodaError.self) { try JSONDecoder().decode(JSpaceOperator.self,from:Data("{\"layer\":0,\"width\":2048,\"values\":[]}".utf8)) }
}
@Test func jspaceFitArchiveEnforcesExactMasksAndEqualPromptRatherThanTokenWeight() throws {
    let a = try JSpaceOperator(layer:0,width:2,values:[1,2,3,4]), b = try JSpaceOperator(layer:0,width:2,values:[5,6,7,8]), mean = try JSpaceOperator.mean([[a],[b]])
    let config = try JSpaceConfiguration(id:"fixture",sourceLayers:[0],skipFirst:0,maximumTokens:8,calibration:[JSpacePrompt(id:"a",text:"A"),JSpacePrompt(id:"b",text:"B")],inspection:[JSpacePrompt(id:"c",text:"C")],topK:2)
    let lens = try JSpaceLens(binding:jspaceBinding(),skipFirst:0,maximumTokens:8,promptCount:2,operators:mean)
    let prompts = [JSpacePromptFit(id:"a",text:"A",inputTokenIDs:[0,1,2,3],validPositions:[0,1,2],operators:[a]),JSpacePromptFit(id:"b",text:"B",inputTokenIDs:[0,1,2,3,0,1],validPositions:[0,1,2,3,4],operators:[b])]
    let archive = try JSpaceFitArchive(configuration:config,lens:lens,prompts:prompts); try archive.validate()
    let weighted = try JSpaceLens(binding:jspaceBinding(),skipFirst:0,maximumTokens:8,promptCount:2,operators:[JSpaceOperator(layer:0,width:2,values:[3.5,4.5,5.5,6.5])])
    #expect(throws: KodaError.self) { try JSpaceFitArchive(configuration:config,lens:weighted,prompts:prompts) }
    let wrongMask = JSpacePromptFit(id:"a",text:"A",inputTokenIDs:[0,1,2,3],validPositions:[0,1,2,3],operators:[a])
    #expect(throws: KodaError.self) { try JSpaceFitArchive(configuration:config,lens:lens,prompts:[wrongMask,prompts[1]]) }
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent("koda-jspace-\(UUID().uuidString)"); defer { try? FileManager.default.removeItem(at:directory) }
    try archive.writeNew(to:directory.appendingPathComponent("fit.json")); try lens.writeNew(to:directory.appendingPathComponent("lens.json"))
    #expect(try JSpaceLens.load(from:directory.appendingPathComponent("lens.json")) == lens)
    #expect(try JSpaceFitArchive.load(from:directory.appendingPathComponent("fit.json")).lens == lens)
    #expect(throws: (any Error).self) { try lens.writeNew(to:directory.appendingPathComponent("lens.json")) }
}
@Test func jspaceRanksUseTheFullVocabularyOneBasedRanksAndLowestIDTies() throws {
    let ranked = try JSpaceVocabulary.ranked([1,2,2,-1,0],topK:3,tracked:[4,0],display:{ "token-\($0)" })
    #expect(ranked.top.map(\.tokenID) == [1,2,0] && ranked.top.map(\.rank) == [1,2,3])
    #expect(ranked.tracked.map(\.rank) == [4,3])
    #expect(throws: KodaError.self) { try JSpaceVocabulary.ranked([1,.infinity],topK:1,tracked:[],display:{ String($0) }) }
}
@Test func jspaceReadoutsRejectMissingCellsMixedRanksAndUnknownSchemas() throws {
    let readout = try jspaceReadout(); try readout.validate()
    for mutation in 0..<3 {
        var raw = try JSONSerialization.jsonObject(with:JSONArtifact.encode(readout)) as! [String:Any]
        if mutation == 0 { var cells = raw["cells"] as! [Any]; cells.removeLast(); raw["cells"] = cells }
        else if mutation == 1 { raw["schemaVersion"] = 99 }
        else { var cells = raw["cells"] as! [[String:Any]], top = cells[0]["top"] as! [[String:Any]]; top[0]["rank"] = 2; cells[0]["top"] = top; raw["cells"] = cells }
        let changed = try JSONDecoder().decode(JSpaceReadout.self,from:JSONSerialization.data(withJSONObject:raw))
        #expect(throws: KodaError.self) { try changed.validate() }
    }
    #expect(try JSONDecoder().decode(JSpaceReadout.self,from:JSONArtifact.encode(readout)) == readout)
}
