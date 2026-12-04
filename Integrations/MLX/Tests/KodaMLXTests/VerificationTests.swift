import Foundation
import Testing
import Koda
@testable import KodaMLX

private func fixtureData() throws -> Data {
    try Data(contentsOf:Bundle.module.url(forResource:"identity-report",withExtension:"json")!)
}
private func report(changing transform: (inout [String:Any]) -> Void = { _ in }) throws -> NativeReport {
    var json = try JSONSerialization.jsonObject(with:fixtureData()) as! [String:Any]
    transform(&json)
    return try JSONDecoder().decode(NativeReport.self,from:JSONSerialization.data(withJSONObject:json))
}
@Test func identityRejectsChangedBasePatchAndConfiguration() throws {
    let r = try report(), bytes = Data("synthetic-patch".utf8)
    try validatePatchIdentity(report:r,currentArtifacts:r.artifactSHA256,patchBytes:bytes)
    var withoutInventory = r.artifactSHA256; withoutInventory.removeValue(forKey:"pinned-tree.json")
    try validatePatchIdentity(report:r,currentArtifacts:withoutInventory,patchBytes:bytes)
    var changed = r.artifactSHA256; changed["tokenizer.json"] = "changed"
    #expect(throws: KodaError.self) { try validatePatchIdentity(report:r,currentArtifacts:changed,patchBytes:bytes) }
    #expect(throws: KodaError.self) { try validatePatchIdentity(report:r,currentArtifacts:r.artifactSHA256,patchBytes:Data("corrupt".utf8)) }
    let policyTampered = try report { json in
        var config = json["configuration"] as! [String:Any]
        var policy = config["acceptance"] as! [String:Any]
        policy["maximumMeanNLLRegression"] = 100
        config["acceptance"] = policy; json["configuration"] = config
    }
    #expect(throws: KodaError.self) { try validatePatchIdentity(report:policyTampered,currentArtifacts:r.artifactSHA256,patchBytes:bytes) }
    let traversal = try report { json in
        var patch = json["patch"] as! [String:Any]; patch["file"] = "../outside.safetensors"; json["patch"] = patch
    }
    #expect(throws: KodaError.self) { try validatePatchIdentity(report:traversal,currentArtifacts:r.artifactSHA256,patchBytes:bytes) }
    let old = try report { $0["schemaVersion"] = 1 }
    #expect(throws: KodaError.self) { try validatePatchIdentity(report:old,currentArtifacts:r.artifactSHA256,patchBytes:bytes) }
}
@Test func savedScoreComparisonRequiresIdenticalCasesAndPredictions() throws {
    let rows = try report().patch!.bakedValidation
    #expect(try recordedMetricError(actual:rows,recorded:rows) == 0)
    let first = rows[0]
    let changed = NativeRecord(id:first.id,prefixTokens:first.prefixTokens,expectedNextToken:first.expectedNextToken,baselineNLL:first.baselineNLL,candidateNLL:first.candidateNLL+0.1,forwardKL:first.forwardKL,baselineTopToken:first.baselineTopToken,candidateTopToken:first.candidateTopToken)
    #expect(abs(try recordedMetricError(actual:[changed],recorded:[first])-0.1) < 1e-10)
    let other = NativeRecord(id:"other",prefixTokens:first.prefixTokens,expectedNextToken:first.expectedNextToken,baselineNLL:first.baselineNLL,candidateNLL:first.candidateNLL,forwardKL:first.forwardKL,baselineTopToken:first.baselineTopToken,candidateTopToken:first.candidateTopToken)
    #expect(throws: KodaError.self) { try recordedMetricError(actual:[other],recorded:[first]) }
    #expect(throws: KodaError.self) { try maximumLogitError([[1,2]],[[1]]) }
}

private func searchReport(changing transform: (inout [String:Any]) -> Void = { _ in }) throws -> NativeReport {
    let data = try Data(contentsOf:Bundle.module.url(forResource:"search-report",withExtension:"json")!)
    var json = try JSONSerialization.jsonObject(with:data) as! [String:Any]
    transform(&json)
    return try JSONDecoder().decode(NativeReport.self,from:JSONSerialization.data(withJSONObject:json))
}
@Test func savedSearchReplaysAndRejectsInconsistentSelection() throws {
    try validateSearchJournal(searchReport())
    let wrongWinner = try searchReport { $0["strength"] = 0 }
    #expect(throws: KodaError.self) { try validateSearchJournal(wrongWinner) }
    let wrongScore = try searchReport { json in
        var trials = json["candidateTrials"] as! [[String:Any]]
        trials[0]["objective"] = 123.0; json["candidateTrials"] = trials
    }
    #expect(throws: KodaError.self) { try validateSearchJournal(wrongScore) }
    let wrongState = try searchReport { json in
        var sampler = json["sampler"] as! [String:Any]
        sampler["random"] = ["state":0]; json["sampler"] = sampler
    }
    #expect(throws: KodaError.self) { try validateSearchJournal(wrongState) }
    let changedPolicy = try searchReport { json in
        var trials = json["candidateTrials"] as! [[String:Any]]
        var checks = trials[0]["validationChecks"] as! [[String:Any]]
        checks[0]["maximumAllowed"] = 999; trials[0]["validationChecks"] = checks; json["candidateTrials"] = trials
    }
    #expect(throws: KodaError.self) { try validateSearchJournal(changedPolicy) }
}
@Test func baselineCacheAdmissionRejectsOverflowWithoutAllocation() throws {
    #expect(try baselineCacheBytes(cases:2,vocabulary:3) == 144)
    #expect(throws: KodaError.self) { try baselineCacheBytes(cases:500,vocabulary:128000) }
    #expect(throws: KodaError.self) { try baselineCacheBytes(cases:2,vocabulary:Int.max) }
    #expect(throws: KodaError.self) { try baselineCacheBytes(cases:0,vocabulary:3) }
}
