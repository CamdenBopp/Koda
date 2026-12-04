import Foundation
import Testing
import Koda
@testable import KodaMLX

@Test func materializationRequiresReplayAndPolicyAcceptance() throws {
    func verification(replay: Bool, nll: Double) throws -> PatchVerification {
        let row = QualityObservation(baselineNLL:1,candidateNLL:nll,forwardKL:0,baselineCorrect:true,candidateCorrect:true)
        let decision = try AcceptanceDecision.evaluate(validation:[row],audit:[row],runtimeDrift:0,policy:AcceptancePolicy())
        return PatchVerification(schemaVersion:1,baseIdentityMatches:true,patchSHA256:"test",configurationSHA256:"test",scoresMatchRecorded:replay,maximumRecordedMetricError:0,restorationMaxLogitError:0,acceptance:decision,validation:[],audit:[])
    }
    try requireMaterializable(verification(replay:true,nll:0.9))
    #expect(throws: KodaError.self) { try requireMaterializable(verification(replay:false,nll:0.9)) }
    #expect(throws: ArtifactPolicyRejection.self) { try requireMaterializable(verification(replay:true,nll:1.1)) }
}
@Test func shardMapMustMatchActualOwnershipAndStayContained() throws {
    let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at:dir,withIntermediateDirectories:false)
    defer { try? FileManager.default.removeItem(at:dir) }
    let index = dir.appendingPathComponent("model.safetensors.index.json")
    try Data(#"{"metadata":{"total_size":4},"weight_map":{"a":"one.safetensors","b":"two.safetensors"}}"#.utf8).write(to:index)
    let owners = ["a":"one.safetensors","b":"two.safetensors"]
    try validateShardIndex(index,owners:owners,directory:dir)
    #expect(throws: KodaError.self) { try validateShardIndex(index,owners:["a":"one.safetensors"],directory:dir) }
    try Data(#"{"weight_map":{"a":"../escape.safetensors"}}"#.utf8).write(to:index)
    #expect(throws: KodaError.self) { try validateShardIndex(index,owners:["a":"../escape.safetensors"],directory:dir) }
    try Data(#"{"weight_map":{"a":"one.safetensors","a":"one.safetensors"}}"#.utf8).write(to:index)
    #expect(throws: KodaError.self) { try validateShardIndex(index,owners:["a":"one.safetensors"],directory:dir) }
}
@Test func completeCheckpointComparesCandidateNotItsNewBaseline() throws {
    let before = NativeRecord(id:"x",prefixTokens:[1],expectedNextToken:2,baselineNLL:3,candidateNLL:1,forwardKL:0.01,baselineTopToken:0,candidateTopToken:2)
    let reloaded = NativeRecord(id:"x",prefixTokens:[1],expectedNextToken:2,baselineNLL:1,candidateNLL:1,forwardKL:0,baselineTopToken:2,candidateTopToken:2)
    let check = try candidateReloadError(actual:[reloaded],expected:[before])
    #expect(check.0 == 0 && check.1)
}
