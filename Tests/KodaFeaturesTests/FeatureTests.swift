import Foundation
import Testing
import KodaCore
import KodaTracing
import KodaFeatures

private func temporaryFeatureDirectory() -> URL { FileManager.default.temporaryDirectory.appendingPathComponent("koda-features-\(UUID().uuidString)") }
private func changedCatalog(_ change: (inout [String:Any]) -> Void) throws -> FeatureCatalog {
    var raw = try JSONSerialization.jsonObject(with:JSONArtifact.encode(FeatureFixtures.demo().catalog)) as! [String:Any]
    change(&raw); return try JSONDecoder().decode(FeatureCatalog.self,from:JSONSerialization.data(withJSONObject:raw))
}

@Test func featureIdentitiesAreOpaqueCaseSensitiveAndSourceQualified() throws {
    let a = FeatureID(modelID:"model",sourceID:"source-a",index:"007"), b = FeatureID(modelID:"model",sourceID:"source-a",index:"7"), c = FeatureID(modelID:"model",sourceID:"source-b",index:"007"), d = FeatureID(modelID:"Model",sourceID:"source-a",index:"007")
    #expect(Set([a,b,c,d]).count == 4)
    #expect(FeatureID(modelID:"ab",sourceID:"c",index:"x").stableKey != FeatureID(modelID:"a",sourceID:"bc",index:"x").stableKey)
    #expect(FeatureID(modelID:"model",sourceID:"source-a",index:"café") != FeatureID(modelID:"model",sourceID:"source-a",index:"cafe\u{301}"))
    let fixture = try FeatureFixtures.demo(), space = fixture.catalog.spaces[0]
    let records = ["7","007","symbolic-A"].map { FeatureRecord(id:FeatureID(modelID:space.modelID,sourceID:space.sourceID,index:$0)) }
    let catalog = try FeatureCatalog(title:"Opaque keys",spaces:[space],features:records)
    #expect(try catalog.search("").map(\.id.index) == ["007","7","symbolic-A"])
    #expect(try catalog.search("symbolic-a").map(\.id.index) == ["symbolic-A"])
}

@Test func featureSearchIsLiteralCanonicalCaseInsensitiveAndExactlyScoped() throws {
    let fixture = try FeatureFixtures.demo(), space = fixture.catalog.spaces[0]
    let feature = FeatureRecord(id:FeatureID(modelID:space.modelID,sourceID:space.sourceID,index:"apple"),explanations:[FeatureExplanation(text:"Orchard café planning",author:"User",method:"human")])
    let catalog = try FeatureCatalog(title:"Search fixture",spaces:[space],features:[feature])
    #expect(try catalog.search(" ORCHARD ").count == 1)
    #expect(try catalog.search("cafe\u{301}").count == 1)
    #expect(try catalog.search("cafe").isEmpty && catalog.search("fruit").isEmpty)
    #expect(try catalog.search("Orchard",sourceID:"other").isEmpty)
    #expect(try catalog.search("Orchard",modelID:space.modelID.uppercased()).isEmpty)
    #expect(throws: KodaError.self) { try catalog.search("",collectionID:"missing") }
}

@Test func signedFeatureEvidenceKeepsTokensMissingRowsAndSyntheticOrigin() throws {
    let demo = try FeatureFixtures.demo(), record = demo.catalog.features[0], example = record.examples[0]
    #expect(example.tokens.map(\.display).joined() == "Copper kettle beside a blue cup.")
    #expect(example.values == [2,1,0,0,-2,-1,0] && record.peakMagnitude == 2)
    #expect(example.tokenDisplay == "synthetic" && demo.catalog.spaces.allSatisfy { $0.origin == .synthetic })
    let s = demo.snapshot
    let subset = try SemanticSnapshot(modelArtifacts:s.modelArtifacts,producer:s.producer,modelType:s.modelType,layer:s.layer,quantity:s.quantity,source:s.source,prompt:s.prompt,inputTokenIDs:s.inputTokenIDs,originalShape:s.originalShape,dtype:s.dtype,positions:[1,3],values:[1,2,0,-1,0,0,0,0])
    let catalog = try FeatureCatalogBuilder.build(snapshot:subset,space:demo.catalog.spaces[0],indices:[0])
    #expect(catalog.features[0].examples[0].value(at:0) == nil && catalog.features[0].examples[0].value(at:3) == 0)
    #expect(throws: KodaError.self) { try FeatureCatalogBuilder.build(snapshot:subset,space:demo.catalog.spaces[0],indices:[0,0]) }
    #expect(throws: KodaError.self) { try FeatureCatalogBuilder.build(snapshot:subset,space:demo.catalog.spaces[0],indices:[0],tokenLabels:["bad"]) }
}

@Test func centeredReluSAEUsesExplicitAxesBiasAndPreservesReconstructionError() throws {
    let encoder = try Matrix(rows:3,columns:2,values:[1,0,0,1,-1,1]), decoder = try Matrix(rows:2,columns:3,values:[1,0,1,0,1,1]), eb: [Double] = [-1,0,1], db: [Double] = [1,2]
    let fingerprint = try SparseDictionary.parameterDigest(encoder:encoder,decoder:decoder,encoderBias:eb,decoderBias:db)
    let space = FeatureSpace(modelID:"untrained",sourceID:"three-latents",modelArtifacts:["fixture":String(repeating:"a",count:64)],layer:0,quantity:.residualPreAttention,width:3,representation:.saeLatent,dictionarySHA256:fingerprint,origin:.synthetic,attribution:"Independent hand-calculated fixture")
    let sae = try SparseDictionary(space:space,encoder:encoder,decoder:decoder,encoderBias:eb,decoderBias:db,attribution:space.attribution)
    #expect(try sae.encode([3,4]) == [1,2,1])
    #expect(try sae.decode([1,2,1]) == [3,5])
    #expect(try sae.replacingLatent(in:[3,4],index:0,value:3) == [5,4])
    #expect(try sae.encodeRows([[3,4],[1,0]],indices:[2,0]) == [[1,1],[0,0]])
    #expect(throws: KodaError.self) { try sae.encode([3]) }
    #expect(throws: KodaError.self) { try sae.decode([-1,0,0]) }
    #expect(throws: KodaError.self) { try sae.replacingLatent(in:[3,4],index:3,value:1) }
    #expect(throws: KodaError.self) { try SparseDictionary(space:space,encoder:encoder,decoder:decoder,encoderBias:[0,0,0],decoderBias:db,attribution:space.attribution) }
}

@Test func featureCollectionsKeepOrderNotesIdentityAndCatalogScope() throws {
    let demo = try FeatureFixtures.demo(), a = demo.catalog.features[0].id, b = demo.catalog.features[1].id
    let original = FeatureCollection(name:"Investigate",features:[a,b])
    let edited = original.adding(a,note:"Needs a causal test")
    #expect(edited.features == [a,b] && edited.notesByFeature[a.stableKey] == "Needs a causal test")
    #expect(edited.removing(a).adding(a).features == [b,a])
    let catalog = try demo.catalog.addingCollection(edited)
    #expect(catalog.catalogID == demo.catalog.catalogID && catalog.collections.last?.notesByFeature[a.stableKey] == "Needs a causal test")
    #expect(try catalog.search("",collectionID:edited.id).count == 2)
    let labeled = try catalog.addingExplanation(FeatureExplanation(text:"Provisional copper association",author:"Independent tester",method:"human"),to:a)
    #expect(labeled.collections == catalog.collections && labeled.features[0].id == a)
    #expect(try labeled.search("Provisional copper").map(\.id) == [a])
    #expect(throws: KodaError.self) { try catalog.addingCollection(edited) }
    #expect(throws: KodaError.self) { try catalog.addingCollection(FeatureCollection(name:"Unknown",features:[FeatureID(modelID:"other",sourceID:"other",index:"0")])) }
}

@Test func featureCatalogRejectsDuplicateDanglingAndMisalignedEvidence() throws {
    for mutation in 0..<5 {
        let changed = try changedCatalog { raw in
            var features = raw["features"] as! [[String:Any]]
            switch mutation {
            case 0: features.append(features[0])
            case 1: var examples = features[0]["examples"] as! [[String:Any]]; examples.append(examples[0]); features[0]["examples"] = examples
            case 2: var examples = features[0]["examples"] as! [[String:Any]]; examples[0]["values"] = [1]; features[0]["examples"] = examples
            case 3: var explanations = features[0]["explanations"] as! [[String:Any]]; explanations[0]["evidenceExampleIDs"] = ["missing"]; features[0]["explanations"] = explanations
            default: raw["schemaVersion"] = 99
            }
            raw["features"] = features
        }
        #expect(throws: KodaError.self) { try changed.validate() }
    }
}

@Test func featureBundlesReplaySourcesAndRejectTamperedValuesEvenWithNewHash() throws {
    let directory = temporaryFeatureDirectory(); defer { try? FileManager.default.removeItem(at:directory) }
    let demo = try FeatureFixtures.demo()
    try FeatureBundle.writeNew(catalog:demo.catalog,snapshots:[demo.snapshot],dictionaries:[demo.dictionary],to:directory)
    #expect(try FeatureBundle.load(from:directory) == demo.catalog)
    #expect(throws: (any Error).self) { try FeatureBundle.writeNew(catalog:demo.catalog,snapshots:[demo.snapshot],dictionaries:[demo.dictionary],to:directory) }
    let url = directory.appendingPathComponent("catalog.json")
    var raw = try JSONSerialization.jsonObject(with:Data(contentsOf:url)) as! [String:Any], features = raw["features"] as! [[String:Any]], examples = features[0]["examples"] as! [[String:Any]], values = examples[0]["values"] as! [Double]
    values[0] += 1; examples[0]["values"] = values; features[0]["examples"] = examples; raw["features"] = features
    try JSONSerialization.data(withJSONObject:raw).write(to:url)
    let manifestURL = directory.appendingPathComponent("manifest.json")
    var manifest = try JSONSerialization.jsonObject(with:Data(contentsOf:manifestURL)) as! [String:Any]; manifest["catalogSHA256"] = try sha256(Data(contentsOf:url))
    try JSONSerialization.data(withJSONObject:manifest).write(to:manifestURL)
    #expect(throws: KodaError.self) { try FeatureBundle.load(from:directory) }
}

@Test func featureArtifactsRoundTripPlainTextAndRejectNonfiniteObservations() throws {
    let directory = temporaryFeatureDirectory(); defer { try? FileManager.default.removeItem(at:directory) }
    let demo = try FeatureFixtures.demo(), file = directory.appendingPathComponent("catalog.json")
    let original = demo.catalog.features[0]
    let literal = FeatureRecord(id:original.id,coordinate:original.coordinate,explanations:[FeatureExplanation(text:"<script>no execution</script>\n🌿 café",author:"Independent test",method:"external",reference:"https://example.invalid",licenseID:nil)],examples:original.examples)
    let catalog = try FeatureCatalog(title:"Plain text",spaces:demo.catalog.spaces,features:[literal])
    try catalog.writeNew(to:file); #expect(try FeatureCatalog.load(from:file) == catalog)
    let example = FeatureActivationExample(id:"nonfinite",prompt:"x",tokens:[FeatureToken(tokenID:1,display:"x")],positions:[0],values:[.infinity],snapshotSHA256:String(repeating:"a",count:64),snapshotRunID:UUID().uuidString,producer:"fixture",tokenDisplay:"synthetic")
    #expect(throws: KodaError.self) { try FeatureCatalog(title:"Invalid",spaces:[demo.catalog.spaces[0]],features:[FeatureRecord(id:original.id,examples:[example])]) }
}

@Test func featureReadersBoundArraysAndKeepTheValidArtifactAfterFailure() async throws {
    let directory = temporaryFeatureDirectory(); defer { try? FileManager.default.removeItem(at:directory) }
    let original = try FeatureFixtures.demo().catalog, file = directory.appendingPathComponent("valid.json")
    try original.writeNew(to:file)
    var raw = try JSONSerialization.jsonObject(with:JSONArtifact.encode(original)) as! [String:Any], records = raw["features"] as! [[String:Any]], examples = records[0]["examples"] as! [[String:Any]]
    examples[0]["tokens"] = [[String:Any]](repeating:["tokenID":1,"display":"x"],count:257); records[0]["examples"] = examples; raw["features"] = records
    #expect(throws: KodaError.self) { try JSONDecoder().decode(FeatureCatalog.self,from:JSONSerialization.data(withJSONObject:raw)) }
    #expect(try FeatureCatalog.load(from:file) == original)
    let cancelled = Task {
        withUnsafeCurrentTask { $0?.cancel() }
        return try FeatureCatalog.load(from:file)
    }
    do { _ = try await cancelled.value; Issue.record("Cancelled feature read completed") } catch is CancellationError { }
}
