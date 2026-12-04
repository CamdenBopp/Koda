import Foundation
import Testing
import Koda

private let fingerprints = ["model.safetensors":String(repeating:"a",count:64),"tokenizer.json":String(repeating:"b",count:64)]
private func snapshot(values: [Float] = [1,2,3,4], width: Int = 2) throws -> ActivationSnapshot {
    try ActivationSnapshot(modelArtifacts:fingerprints,producer:"fixture-1",site:ActivationSite(path:"layer.out",featureWidth:width,outputDType:.bfloat16),inputTokenIDs:[10,20,30],sourcePrompt:"fixture",positions:[0,2],values:values)
}
private func plan(_ s: ActivationSnapshot, _ alignment: [TokenAlignment]) throws -> ActivationPatchPlan {
    try ActivationPatchPlan(snapshot:s,targetTokenIDs:[40,50],alignment:alignment,modelArtifacts:fingerprints,producer:"fixture-1",sitePath:"layer.out")
}
@Test func activationSnapshotRoundtripsFiniteFloatBits() throws {
    let values: [Float] = [Float(bitPattern:1),Float(bitPattern:0x3f800001),Float(bitPattern:0x80000000),Float.greatestFiniteMagnitude]
    let original = try snapshot(values:values)
    let decoded = try JSONDecoder().decode(ActivationSnapshot.self,from:JSONArtifact.encode(original))
    try decoded.validate()
    #expect(decoded.values.map(\.bitPattern) == values.map(\.bitPattern))
    #expect(try decoded.fingerprint() == original.fingerprint())
    let file = FileManager.default.temporaryDirectory.appendingPathComponent("koda-snapshot-\(UUID().uuidString).json")
    defer { try? FileManager.default.removeItem(at:file) }
    try JSONArtifact.writeNew(original,to:file)
    #expect(try ActivationSnapshot.load(from:file).values.map(\.bitPattern) == values.map(\.bitPattern))
}
@Test func alignmentReplacesOnlyMappedPrefixRowsAndSupportsSourceFanout() throws {
    let s = try snapshot()
    let p = try plan(s,[TokenAlignment(sourcePosition:2,targetPosition:1),TokenAlignment(sourcePosition:2,targetPosition:0)])
    #expect(p.alignment.map(\.targetPosition) == [0,1])
    let replacement = try p.replacement(contextTokenCount:4,featureWidth:2,outputDType:.bfloat16)
    #expect(replacement.mask == [1,1,0,0]) // Future teacher-forced rows stay untouched.
    #expect(replacement.values == [3,4,3,4,0,0,0,0])
    #expect(try s.row(at:0) == [1,2])
    #expect(throws: KodaError.self) { try s.row(at:1) }
}
@Test func alignmentRejectsAmbiguityMissingRowsIdentityAndDescriptorChanges() throws {
    let s = try snapshot()
    for mapping in [[],[TokenAlignment(sourcePosition:1,targetPosition:0)],[TokenAlignment(sourcePosition:0,targetPosition:2)],[TokenAlignment(sourcePosition:-1,targetPosition:0)],[TokenAlignment(sourcePosition:0,targetPosition:0),TokenAlignment(sourcePosition:2,targetPosition:0)]] {
        #expect(throws: KodaError.self) { try plan(s,mapping) }
    }
    for (hashes,producer,path) in [(fingerprints,"other","layer.out"),(["model.safetensors":String(repeating:"c",count:64)],"fixture-1","layer.out"),(fingerprints,"fixture-1","other.out")] {
        #expect(throws: KodaError.self) { try ActivationPatchPlan(snapshot:s,targetTokenIDs:[1],alignment:[TokenAlignment(sourcePosition:0,targetPosition:0)],modelArtifacts:hashes,producer:producer,sitePath:path) }
    }
    let p = try plan(s,[TokenAlignment(sourcePosition:0,targetPosition:0)])
    #expect(throws: KodaError.self) { try p.replacement(contextTokenCount:1,featureWidth:2,outputDType:.bfloat16) }
    #expect(throws: KodaError.self) { try p.replacement(contextTokenCount:2,featureWidth:3,outputDType:.bfloat16) }
    #expect(throws: KodaError.self) { try p.replacement(contextTokenCount:2,featureWidth:2,outputDType:.float32) }
    #expect(throws: KodaError.self) { try p.replacement(contextTokenCount:Int.max,featureWidth:2,outputDType:.bfloat16) }
}
@Test func activationSnapshotRejectsMalformedAndOversizedEvidence() throws {
    let s = try snapshot()
    for (key,value) in [("axes",["feature","position","batch"] as Any),("featureWidth",Int.max as Any),("role","residual-stream" as Any)] {
        var json = try JSONSerialization.jsonObject(with:JSONArtifact.encode(s)) as! [String:Any]
        var site = json["site"] as! [String:Any]; site[key] = value; json["site"] = site
        #expect(throws: KodaError.self) {
            let decoded = try JSONDecoder().decode(ActivationSnapshot.self,from:JSONSerialization.data(withJSONObject:json))
            try decoded.validate()
        }
    }
    #expect(throws: KodaError.self) { try snapshot(values:[.infinity,2,3,4]) }
    #expect(throws: KodaError.self) { try snapshot(values:[1,2,3]) }
    #expect(throws: KodaError.self) { try ActivationSnapshot(modelArtifacts:["weights":"invalid"],producer:"fixture",site:s.site,inputTokenIDs:[1],positions:[0],values:[1,2]) }
    #expect(throws: KodaError.self) { try ActivationSnapshot(modelArtifacts:fingerprints,producer:"fixture",site:s.site,inputTokenIDs:[1],positions:[0,0],values:[1,2,3,4]) }
    let excess = ActivationSnapshot.maximumValueBytes/4+1
    #expect(throws: KodaError.self) { try ActivationSnapshot(modelArtifacts:fingerprints,producer:"fixture",site:ActivationSite(path:"site",featureWidth:excess,outputDType:.float32),inputTokenIDs:[1],positions:[0],values:[Float](repeating:0,count:excess)) }
    var extraRows = try JSONSerialization.jsonObject(with:JSONArtifact.encode(s)) as! [String:Any]
    extraRows["values"] = [1,2,3,4,5]
    #expect(throws: KodaError.self) { try JSONDecoder().decode(ActivationSnapshot.self,from:JSONSerialization.data(withJSONObject:extraRows)) }
    let wide = try ActivationSnapshot(modelArtifacts:fingerprints,producer:"fixture-1",site:ActivationSite(path:"layer.out",featureWidth:32768,outputDType:.bfloat16),inputTokenIDs:[1],positions:[0],values:[Float](repeating:0,count:32768))
    let p = try plan(wide,[TokenAlignment(sourcePosition:0,targetPosition:0)])
    #expect(throws: KodaError.self) { try p.replacement(contextTokenCount:383,featureWidth:32768,outputDType:.bfloat16) }
    let file = FileManager.default.temporaryDirectory.appendingPathComponent("koda-oversize-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at:file) }
    FileManager.default.createFile(atPath:file.path,contents:nil)
    let handle = try FileHandle(forWritingTo:file)
    try handle.truncate(atOffset:UInt64(ActivationSnapshot.maximumJSONBytes+1)); try handle.close()
    #expect(throws: KodaError.self) { try ActivationSnapshot.load(from:file) }
}
