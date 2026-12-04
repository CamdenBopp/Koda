import Foundation
import Testing
import Koda
@testable import KodaMLX

private func benchmarkFixture(_ directory: URL) throws -> NativeJSpaceBenchmark {
    let binding = JSpaceBinding(modelID:"synthetic",artifacts:["weights":String(repeating:"a",count:64)],architecture:"synthetic",width:1,vocabulary:12,layerCount:3,compute:"all-real-parameters-float32;raw-text-special-tokens;nil-cache",decoder:"rmsnorm+dense-head",producer:jspaceProducer)
    let source = try JSpaceConfiguration(id:"source",sourceLayers:[0,1],skipFirst:0,maximumTokens:8,calibration:[JSpacePrompt(id:"a",text:"Calibration text")],inspection:[JSpacePrompt(id:"b",text:"Prior inspection")])
    let original = try JSpaceLens(binding:binding,skipFirst:0,maximumTokens:8,promptCount:1,operators:[JSpaceOperator(layer:0,width:1,values:[2]),JSpaceOperator(layer:1,width:1,values:[3])])
    let c = try JSpaceBenchmarkConfiguration(id:"fixture",sourceLayers:[1],minimumPosition:0,maximumTokens:8,repetitions:2,prompts:[JSpacePrompt(id:"held",text:"Fresh held-out paragraph",positions:[-2])])
    let lens = try selectedJSpaceLens(original,configuration:c)
    let ranked = try JSpaceVocabulary.ranked((0..<12).map(Float.init),topK:10,tracked:[0,11],display:{ String($0) })
    let flat = try JSpaceVocabulary.ranked([Float](repeating:0,count:12),topK:10,tracked:[0,11],display:{ String($0) })
    let readout = try JSpaceReadout(runID:lens.runID,lensSHA256:lens.fingerprint,binding:binding,prompt:c.prompts[0].text,inputTokenIDs:[1,2,3],tokenDisplays:["a","b","c"],positions:[1],sourceLayers:[1],residuals:[JSpaceResidualRows(layer:1,values:[2]),JSpaceResidualRows(layer:2,values:[3])],trackedTokenIDs:[0,11],cells:[JSpaceCell(layer:1,position:1,kind:"jacobian",top:ranked.top,tracked:ranked.tracked),JSpaceCell(layer:1,position:1,kind:"ordinaryLogitLens",top:flat.top,tracked:flat.tracked),JSpaceCell(layer:2,position:1,kind:"modelOutput",top:ranked.top,tracked:ranked.tracked)],topK:10,decoderMaximumError:0)
    let captures = try (0..<2).map { JSpaceBenchmarkCapture(source:0,prompt:0,repetition:$0,readoutSeconds:Double($0+1),measurements:try JSpaceAgreement.measure(readout,layers:[1])) }
    try JSONArtifact.writeNew(c,to:directory.appendingPathComponent("configuration.json")); try original.writeNew(to:directory.appendingPathComponent("lens-0.json"))
    for capture in captures { try readout.writeNew(to:directory.appendingPathComponent(capture.filename)) }
    var files = [String:String](); for name in ["configuration.json","lens-0.json"]+captures.map(\.filename) { files[name] = try ArtifactHash.file(directory.appendingPathComponent(name)) }
    let report = try NativeJSpaceBenchmark(schemaVersion:1,producer:"koda-jspace-agreement-1;\(jspaceProducer)",configuration:c,configurationSHA256:c.fingerprint,sources:[JSpaceBenchmarkSource(runID:original.runID,sourceReportSHA256:String(repeating:"c",count:64),sourceFitSHA256:String(repeating:"d",count:64),originalLensFingerprint:original.fingerprint,configuration:source)],captures:captures,summaries:benchmarkSummaries(configuration:c,sourceCount:1,captures:captures),files:files,modelLoadSeconds:0,elapsedSeconds:3,peakMLXBytes:0,peakProcessResidentBytes:0,semantics:"Explicitly synthetic test, not model evidence")
    try JSONArtifact.writeNew(report,to:directory.appendingPathComponent("report.json")); return report
}

@Test func benchmarkUsesIdenticalLayerSelectionWithoutChangingOriginalFit() throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent("jspace-benchmark-\(UUID().uuidString)"); defer { try? FileManager.default.removeItem(at:directory) }
    let report = try benchmarkFixture(directory), original = try JSpaceLens.load(from:directory.appendingPathComponent("lens-0.json"))
    let selected = try selectedJSpaceLens(original,configuration:report.configuration)
    #expect(original.operators.map(\.layer) == [0,1] && selected.operators.map(\.layer) == [1])
    #expect(selected.runID == original.runID && selected.promptCount == original.promptCount && selected.binding == original.binding)
    #expect(try selected.fingerprint != original.fingerprint)
    let loaded = try NativeJSpaceBenchmark.load(from:directory)
    #expect(loaded.summaries[0].layers[0].positionCount == 1)
    #expect(loaded.summaries[0].layers[0].jacobian.top1Agreement == 1)
    #expect(loaded.summaries[0].repetitionReadoutSeconds == [1,2])
    #expect(loaded.summaries[0].medianReadoutSeconds == 1.5)
    let early = try JSpaceBenchmarkConfiguration(id:"too-early",sourceLayers:[1],minimumPosition:0,prompts:report.configuration.prompts)
    let excluded = try JSpaceLens(runID:original.runID,binding:original.binding,skipFirst:2,maximumTokens:8,promptCount:1,operators:original.operators)
    #expect(throws: KodaError.self) { try selectedJSpaceLens(excluded,configuration:early) }
}
@Test func benchmarkArtifactCheckRejectsAggregateCaptureAndRepeatedEvidenceTampering() throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent("jspace-benchmark-\(UUID().uuidString)"); defer { try? FileManager.default.removeItem(at:directory) }
    let report = try benchmarkFixture(directory), reportURL = directory.appendingPathComponent("report.json")
    for mutation in 0..<3 {
        var raw = try JSONSerialization.jsonObject(with:JSONArtifact.encode(report)) as! [String:Any]
        if mutation == 0 {
            var summaries = raw["summaries"] as! [[String:Any]], layers = summaries[0]["layers"] as! [[String:Any]], metrics = layers[0]["jacobian"] as! [String:Any]
            metrics["hitAt10"] = 0; layers[0]["jacobian"] = metrics; summaries[0]["layers"] = layers; raw["summaries"] = summaries
        } else if mutation == 1 {
            var captures = raw["captures"] as! [[String:Any]]; captures[1]["repetition"] = 0; raw["captures"] = captures
        } else {
            let readoutURL = directory.appendingPathComponent("readout-0-0-1.json")
            var readout = try JSONSerialization.jsonObject(with:Data(contentsOf:readoutURL)) as! [String:Any], residuals = readout["residuals"] as! [[String:Any]]
            residuals[0]["values"] = [9]; readout["residuals"] = residuals
            try JSONSerialization.data(withJSONObject:readout).write(to:readoutURL)
            var files = raw["files"] as! [String:String]; files["readout-0-0-1.json"] = try ArtifactHash.file(readoutURL); raw["files"] = files
        }
        try JSONSerialization.data(withJSONObject:raw).write(to:reportURL)
        #expect(throws: KodaError.self) { try NativeJSpaceBenchmark.load(from:directory) }
    }
}
