import Foundation
import Testing
import Koda
import MLX
@testable import KodaMLX

@Test func traceParityDetectsEarlierPositionErrorsEvenWhenFinalPositionMatches() throws {
    let baseline = MLXArray([Float(1),2,3,4,5,6],[1,3,2])
    let changed = MLXArray([Float(1.5),2,3,3,5,6],[1,3,2])
    let evidence = try allPositionTraceParity(changed,baseline)
    #expect(evidence.perPositionMaximumError == [0.5,1,0])
    #expect(evidence.maximumError == 1 && evidence.comparedValues == 6)
    try evidence.validate()
    #expect(throws: KodaError.self) { try allPositionTraceParity(MLXArray([Float.nan,2,3,4,5,6],[1,3,2]),baseline) }
    #expect(throws: KodaError.self) { try allPositionTraceParity(MLXArray([Float(1),2],[1,1,2]),baseline) }
}
@Test func partialTraceDiagnosticsBindModelInputAndNeverValidateAsCompleted() throws {
    let paths = ["layer"], limits = TraceLimits(), hashes = ["model":String(repeating:"a",count:64)]
    let recorder = try TraceRecorder(requestedPaths:paths,modules:[TraceModule(id:0,registeredPaths:paths,kind:.denseLinear,training:false)])
    let partial = try recorder.abort(KodaError.invalid("fixture"))
    let diagnostic = NativeTraceDiagnostic(schemaVersion:1,outcome:.failed,trace:partial,modelArtifacts:hashes,producer:nativeTraceProducer,prompt:"A",inputTokenIDs:[1],requestedPaths:paths,limits:limits,reason:"fixture",moduleRestoration:"verified",numericalRestoration:"not-measured-after-failure",specificationSHA256:try nativeTraceFingerprint(modelArtifacts:hashes,producer:nativeTraceProducer,prompt:"A",inputTokenIDs:[1],paths:paths,limits:limits))
    let file = FileManager.default.temporaryDirectory.appendingPathComponent("koda-diagnostic-\(UUID().uuidString).json")
    defer { try? FileManager.default.removeItem(at:file) }
    try diagnostic.writeNew(to:file)
    #expect(try NativeTraceDiagnostic.load(from:file).outcome == .failed)
    var raw = try JSONSerialization.jsonObject(with:JSONArtifact.encode(diagnostic)) as! [String:Any]
    raw["inputTokenIDs"] = [2]
    let corrupt = try JSONDecoder().decode(NativeTraceDiagnostic.self,from:JSONSerialization.data(withJSONObject:raw))
    #expect(throws: KodaError.self) { try corrupt.validate() }
}
@Test func completedCaptureRetainsMeasuredParityInFailedVerificationDiagnostic() throws {
    let paths = ["layer"], limits = TraceLimits(), hashes = ["model":String(repeating:"a",count:64)]
    let recorder = try TraceRecorder(requestedPaths:paths,modules:[TraceModule(id:0,registeredPaths:paths,kind:.denseLinear,training:false)])
    let metadata = try recorder.complete()
    var diagnostic = NativeTraceDiagnostic(schemaVersion:1,outcome:.failed,trace:metadata,modelArtifacts:hashes,producer:nativeTraceProducer,prompt:"A",inputTokenIDs:[1],requestedPaths:paths,limits:limits,reason:"post-capture verification failed",moduleRestoration:"verified",numericalRestoration:"measured",specificationSHA256:try nativeTraceFingerprint(modelArtifacts:hashes,producer:nativeTraceProducer,prompt:"A",inputTokenIDs:[1],paths:paths,limits:limits))
    #expect(throws: KodaError.self) { try diagnostic.validate() }
    diagnostic.restorationParity = TraceParityEvidence(positions:1,vocabulary:2,comparedValues:2,perPositionMaximumError:[0])
    diagnostic.wrapperParity = TraceParityEvidence(positions:1,vocabulary:2,comparedValues:2,perPositionMaximumError:[0.2])
    try diagnostic.validate()
    let roundtrip = try JSONDecoder().decode(NativeTraceDiagnostic.self,from:JSONArtifact.encode(diagnostic))
    try roundtrip.validate()
    #expect(roundtrip.trace?.outcome == .completed && roundtrip.outcome == .failed && roundtrip.wrapperParity?.maximumError == 0.2)
}
