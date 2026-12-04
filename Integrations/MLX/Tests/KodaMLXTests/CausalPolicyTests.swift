import Foundation
import Testing
import Koda
@testable import KodaMLX

private func policyFixture(modern: Bool) throws -> (CausalSweepConfiguration,[CausalSweepRecord]) {
    let alignment = [InvocationTokenAlignment(sourcePosition:0,targetPosition:0)]
    let pairs = [CausalPair(id:"discover",split:.discovery,cleanPrompt:"clean",corruptedPrompt:"corrupt",continuation:" X",alignment:alignment),CausalPair(id:"audit",split:.audit,cleanPrompt:"audit clean",corruptedPrompt:"audit corrupt",continuation:" X",alignment:alignment)]
    let probes = [PreservationProbe(sample:EvaluationCase(id:"a",prefix:"probe a",continuation:" X"),alignment:alignment),PreservationProbe(sample:EvaluationCase(id:"b",prefix:"probe b",continuation:" X"),alignment:alignment)]
    let config = CausalSweepConfiguration(id:"independent-policy-fixture",sites:[CausalSite(id:"site",path:"a")],pairs:pairs,preservation:probes,numerics:modern ? .batchedFloat32:nil,selectionPolicy:modern ? CausalSelectionPolicy(minimumDiscoveryMeanNLLGain:0.1,maximumPreservationNLLIncrease:0.2):nil)
    func scores(_ baseline: Double, _ candidate: Double, _ kl: Double) throws -> ContinuationScores {
        try ContinuationScores(tokens:[TokenComparison(targetID:0,baselineNLL:baseline,candidateNLL:candidate,forwardKL:kl,baselineTopToken:0,candidateTopToken:0)])
    }
    let parity = TraceParityEvidence(positions:1,vocabulary:64,comparedValues:64,perPositionMaximumError:[0])
    let preservation = try [CausalPreservationResult(id:"a",prefixTokenIDs:[1],alignment:alignment,scores:scores(1,0.7,0.1),restoration:parity),CausalPreservationResult(id:"b",prefixTokenIDs:[1],alignment:alignment,scores:scores(1,1.4,0.2),restoration:parity)]
    let rows = try pairs.enumerated().map { index,pair in
        let audit = pair.split == .audit
        let corruptNLL = audit ? 4.0:3.0, patchedNLL = audit ? 1.5:2.0
        let probes = audit ? [preservation[0],CausalPreservationResult(id:"b",prefixTokenIDs:[1],alignment:alignment,scores:try scores(1,2.5,0.5),restoration:parity)]:preservation
        return CausalSweepRecord(pairID:pair.id,split:pair.split,siteID:"site",sourceFile:"source-\(index)-0.json",cleanPrefixTokenIDs:[1],corruptedPrefixTokenIDs:[0],clean:try scores(1,1,0),patched:try scores(corruptNLL,patchedNLL,0.5),effect:try CausalEffect(cleanNLL:1,corruptedNLL:corruptNLL,patchedNLL:patchedNLL),sourceRecaptureError:0,wrapperParity:parity,restorationParity:parity,preservation:probes)
    }
    return (config,rows)
}
@Test func discoveryPolicyUsesWorstProbeAndNeverAuditEvidence() throws {
    let (configuration,rows) = try policyFixture(modern:true)
    let discovery = [rows[0]]
    let decision = try decideCausal(records:discovery,configuration:configuration)
    // Mean preservation increase is 0.05, but the second probe increases by 0.4.
    #expect(decision.status == .noFeasibleSite)
    #expect(abs(decision.candidates[0].evidence.maximumPreservationNLLIncrease-0.4)<1e-12)
    #expect(try decideCausal(records:rows,configuration:configuration) == decision)
    let changedPolicy = CausalSelectionPolicy(minimumDiscoveryMeanNLLGain:0.1,maximumPreservationNLLIncrease:0.5)
    #expect(try CausalSelectionDecision.decide(evidence:decision.candidates.map(\.evidence),policy:changedPolicy).selectedSiteID == "site")
}
@Test func rejectedCausalReportsHaveNoInventedAuditAndLegacyReportsStillValidate() throws {
    for modern in [false,true] {
        let (configuration,fixtureRows) = try policyFixture(modern:modern)
        let rows = modern ? [fixtureRows[0]]:fixtureRows
        let decision = try decideCausal(records:rows,configuration:configuration)
        let hashes = ["model":String(repeating:"a",count:64)]
        let report = NativeCausalSweep(schemaVersion:modern ? 2:1,configuration:configuration,modelArtifacts:hashes,producer:causalProducer(configuration),specificationSHA256:try causalFingerprint(configuration,hashes),selectedSiteID:decision.selectedSiteID,selectionRule:"fixture",summaries:try summarizeCausal(records:rows,configuration:configuration),records:rows,auditMeanNLLGain:modern ? nil:fixtureRows[1].effect.nllGain,auditInterval:modern ? nil:try Uncertainty.bootstrapMean95([fixtureRows[1].effect.nllGain],seed:configuration.seed),selectionDecision:modern ? decision:nil,auditCaseCount:modern ? 0:nil,files:Dictionary(uniqueKeysWithValues:rows.map { ($0.sourceFile,String(repeating:"b",count:64)) }),elapsedSeconds:1,modelLoadCount:1,forwardCount:modern ? 14:26,peakMLXBytes:0,semantics:"independently authored metadata-only test fixture")
        try report.validate()
        let data = try JSONArtifact.encode(report)
        try JSONDecoder().decode(NativeCausalSweep.self,from:data).validate()
        if modern {
            var raw = try JSONSerialization.jsonObject(with:data) as! [String:Any]
            raw["auditMeanNLLGain"] = 0
            #expect(throws: KodaError.self) { try JSONDecoder().decode(NativeCausalSweep.self,from:JSONSerialization.data(withJSONObject:raw)).validate() }
            raw = try JSONSerialization.jsonObject(with:data) as! [String:Any]
            var selection = raw["selectionDecision"] as! [String:Any], candidates = selection["candidates"] as! [[String:Any]]
            candidates[0]["feasible"] = true; selection["candidates"] = candidates; raw["selectionDecision"] = selection
            #expect(throws: KodaError.self) { try JSONDecoder().decode(NativeCausalSweep.self,from:JSONSerialization.data(withJSONObject:raw)).validate() }
        }
    }
}
