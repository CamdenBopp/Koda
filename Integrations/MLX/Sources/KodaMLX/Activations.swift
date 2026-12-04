import Foundation
import Darwin
import Koda
import MLX
import MLXLLM
import MLXLMCommon

// Exact dependency identity; this is deliberately narrower than cross-backend transfer.
let activationProducer = "koda-activation-1;mlx=7ede4fd6d05f63305c1c0ebf4f8c1909a637c574;lm=4ab267996c83a1ae60789850cddfe646043cc36d;tokenizer=bd29696aa427a913812c7ef5cb03874633b04bfa"
private let activationAbsoluteTolerance = 1e-4

func activationVocabulary(_ context: ModelContext) throws -> Int {
    let count: Int
    if let model = context.model as? LlamaModel { count = model.vocabularySize }
    else if let model = context.model as? Qwen2Model { count = model.vocabularySize }
    else if let model = context.model as? Qwen3Model { count = model.vocabularySize }
    else { throw KodaError.invalid("Activation snapshot inference currently supports Llama, Qwen2 and Qwen3 model vocabulary contracts") }
    try require(count > 0,"Invalid model vocabulary")
    return count
}
func validateActivationTokens(_ ids: [Int], vocabulary: Int) throws {
    try require(!ids.isEmpty && ids.allSatisfy { $0 >= 0 && $0 < vocabulary },"Activation token ID exceeds model vocabulary")
}
private func activationForward(_ context: ModelContext, ids: [Int], control: Intervention? = nil) throws -> [[Double]] {
    try Task.checkCancellation()
    try validateActivationTokens(ids,vocabulary:activationVocabulary(context))
    control?.resetObservation()
    let output = context.model(LMInput.Text(tokens:MLXArray(ids).expandedDimensions(axis:0)),cache:nil,state:nil).logits
    try control?.checkObservation()
    return try selectedLogitRows(output,inputLength:ids.count,positions:[ids.count-1])
}
private func residentPeak() -> UInt64 {
    var usage = rusage(); getrusage(RUSAGE_SELF,&usage)
    return UInt64(max(0,usage.ru_maxrss))
}

public struct ActivationCaptureReport: Codable, Sendable {
    public let schemaVersion: Int
    public let snapshotSHA256: String
    public let site: ActivationSite
    public let tokenCount: Int
    public let positions: [Int]
    public let valueBytes: Int
    public let verificationAbsoluteTolerance: Double
    public let unmodifiedWrapperMaxLogitError: Double
    public let restorationMaxLogitError: Double
    public let elapsedSeconds: Double
    public let peakMLXBytes: Int
    public let peakProcessResidentBytes: UInt64
    public let environment: String
}
public struct ActivationCapture: Sendable {
    public let snapshot: ActivationSnapshot
    public let report: ActivationCaptureReport
}
public struct ActivationPatchReport: Codable, Sendable {
    public let schemaVersion: Int
    public let snapshotSHA256: String
    public let modelArtifacts: [String:String]
    public let producer: String
    public let site: ActivationSite
    public let alignment: [TokenAlignment]
    public let target: EvaluationCase
    public let scoring: ScoringSettings
    public let sourceInputTokenIDs: [Int]
    public let verificationAbsoluteTolerance: Double
    public let sourceRecaptureMaxAbsoluteError: Double
    public let unmodifiedWrapperMaxLogitError: Double
    public let maximumCandidateLogitChange: Double
    public let restorationMaxLogitError: Double
    public let result: NativeRecord
    public let semantics: String
    public let elapsedSeconds: Double
    public let peakMLXBytes: Int
    public let peakProcessResidentBytes: UInt64
    public let environment: String
}

extension NativeExperiment {
    /// Bounded CPU snapshot of selected token rows from one ordinary/quantized Linear output.
    public static func capture(directory: URL, sitePath: String, prompt: String, positions: [Int]? = nil, maximumTokens: Int = 256) async throws -> ActivationCapture {
        let directory = try localModelDirectory(directory)
        try require(!prompt.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty && prompt.utf8.count <= 16384,"Invalid capture prompt")
        try require((1...256).contains(maximumTokens),"Capture token bound must be 1...256")
        let started = Date(), hashes = try localArtifactHashes(directory)
        let container = try await LLMModelFactory.shared.loadContainer(from:directory,using:LocalTokenizerLoader())
        let result = try await container.perform { context in
            let ids = context.tokenizer.encode(text:prompt,addSpecialTokens:true)
            try require(ids.count <= maximumTokens,"Capture prompt exceeds token bound; no truncation is performed")
            try validateActivationTokens(ids,vocabulary:activationVocabulary(context))
            let selected = positions ?? Array(ids.indices)
            try require(!selected.isEmpty && Set(selected).count == selected.count && selected.allSatisfy { ids.indices.contains($0) },"Invalid capture positions")
            let control = Intervention(); control.capturePositions = selected.sorted()
            let baseline = try activationForward(context,ids:ids)
            let wrapped = try withProjection(context.model,path:sitePath,intervention:control) {
                try activationForward(context,ids:ids,control:control)
            }
            let wrapperError = try maximumLogitError(wrapped,baseline)
            let restoreError = try maximumLogitError(activationForward(context,ids:ids),baseline)
            try require(wrapperError <= activationAbsoluteTolerance && restoreError <= activationAbsoluteTolerance,"Capture changed model logits")
            guard let width = control.observedWidth, let dtype = control.observedDType, let rows = control.capturedRows else { throw KodaError.invalid("Site did not produce a supported activation capture") }
            let snapshot = try ActivationSnapshot(modelArtifacts:hashes,producer:activationProducer,site:ActivationSite(path:sitePath,featureWidth:width,outputDType:dtype),inputTokenIDs:ids,sourcePrompt:prompt,positions:control.capturePositions!,values:rows)
            try require(JSONArtifact.encode(snapshot).count <= ActivationSnapshot.maximumJSONBytes,"Encoded snapshot exceeds JSON budget")
            return ActivationCapture(snapshot:snapshot,report:ActivationCaptureReport(schemaVersion:1,snapshotSHA256:try snapshot.fingerprint(),site:snapshot.site,tokenCount:ids.count,positions:snapshot.positions,valueBytes:snapshot.valueBytes,verificationAbsoluteTolerance:activationAbsoluteTolerance,unmodifiedWrapperMaxLogitError:wrapperError,restorationMaxLogitError:restoreError,elapsedSeconds:Date().timeIntervalSince(started),peakMLXBytes:Memory.peakMemory,peakProcessResidentBytes:residentPeak(),environment:ProcessInfo.processInfo.operatingSystemVersionString))
        }
        try require(localArtifactHashes(directory) == hashes,"Model artifacts changed during activation capture")
        try Task.checkCancellation()
        return result
    }

    /// Replay a saved observation, then replace explicitly aligned target-prefix rows.
    /// No cached state, weights or MLX objects escape the container's exclusive closure.
    public static func patchActivation(directory: URL, snapshot: ActivationSnapshot, target: EvaluationCase, alignment: [TokenAlignment], settings: ScoringSettings = ScoringSettings()) async throws -> ActivationPatchReport {
        let directory = try localModelDirectory(directory)
        try snapshot.validate(); try target.validate(); try settings.validate()
        let started = Date(), hashes = try localArtifactHashes(directory)
        try require(snapshot.modelArtifacts == hashes && snapshot.producer == activationProducer,"Activation snapshot model/tokenizer/backend identity mismatch")
        let container = try await LLMModelFactory.shared.loadContainer(from:directory,using:LocalTokenizerLoader())
        let report = try await container.perform { context in
            let vocabulary = try activationVocabulary(context)
            try validateActivationTokens(snapshot.inputTokenIDs,vocabulary:vocabulary)
            if let prompt = snapshot.sourcePrompt {
                try require(context.tokenizer.encode(text:prompt,addSpecialTokens:true) == snapshot.inputTokenIDs,"Snapshot prompt/token identity mismatch")
            }
            let targetIDs = context.tokenizer.encode(text:target.prefix,addSpecialTokens:true)
            try validateActivationTokens(targetIDs,vocabulary:vocabulary)
            try validateActivationTokens(context.tokenizer.encode(text:target.prefix+target.continuation,addSpecialTokens:true),vocabulary:vocabulary)
            let plan = try ActivationPatchPlan(snapshot:snapshot,targetTokenIDs:targetIDs,alignment:alignment,modelArtifacts:hashes,producer:activationProducer,sitePath:snapshot.site.path)
            let control = Intervention(); control.capturePositions = snapshot.positions
            let sourceBaseline = try activationForward(context,ids:snapshot.inputTokenIDs)
            let sourceWrapped = try withProjection(context.model,path:snapshot.site.path,intervention:control) {
                try activationForward(context,ids:snapshot.inputTokenIDs,control:control)
            }
            try require(control.observedWidth == snapshot.site.featureWidth && control.observedDType == snapshot.site.outputDType,"Snapshot site shape/dtype changed")
            let recaptured = control.capturedRows ?? []
            try require(recaptured.count == snapshot.values.count && recaptured.allSatisfy(\.isFinite),"Source recapture shape/value mismatch")
            let recaptureError = zip(recaptured,snapshot.values).map { abs(Double($0)-Double($1)) }.max() ?? 0
            try require(recaptureError <= activationAbsoluteTolerance,"Saved activations do not match a fresh source capture")
            var wrapperError = try maximumLogitError(sourceWrapped,sourceBaseline)
            let scoring = try NativeScoring(context:context,samples:[target],settings:settings)
            control.capturePositions = nil
            var candidate: NativeRecord?, changed = 0.0
            try withProjection(context.model,path:snapshot.site.path,intervention:control) {
                wrapperError = try max(wrapperError,maximumLogitError(scoring.allLogits(control:control),scoring.baseline))
                try require(wrapperError <= activationAbsoluteTolerance,"Disabled activation wrapper changed logits")
                control.patchPlan = plan
                candidate = try scoring.records([0],control:control)[0]
                changed = try maximumLogitError(scoring.allLogits(control:control),scoring.baseline)
            }
            let restoration = try max(maximumLogitError(scoring.allLogits(),scoring.baseline),maximumLogitError(activationForward(context,ids:snapshot.inputTokenIDs),sourceBaseline))
            try require(restoration <= activationAbsoluteTolerance,"Model differs after activation patch restoration")
            guard let candidate else { throw KodaError.invalid("Activation patch produced no record") }
            return ActivationPatchReport(schemaVersion:1,snapshotSHA256:try snapshot.fingerprint(),modelArtifacts:hashes,producer:activationProducer,site:snapshot.site,alignment:plan.alignment,target:target,scoring:settings,sourceInputTokenIDs:snapshot.inputTokenIDs,verificationAbsoluteTolerance:activationAbsoluteTolerance,sourceRecaptureMaxAbsoluteError:recaptureError,unmodifiedWrapperMaxLogitError:wrapperError,maximumCandidateLogitChange:changed,restorationMaxLogitError:restoration,result:candidate,semantics:"Selected ordinary/quantized Linear output [1,position,feature]; mapped target-prefix rows are replaced with recorded Float32 values cast back to the observed dtype. Explicit absolute token positions, gold-prefix teacher forcing, raw text, no truncation, fresh nil cache. Other rows are selected unchanged. Source values are recaptured before use. This measures a site-specific intervention, not a complete causal explanation or weight edit.",elapsedSeconds:Date().timeIntervalSince(started),peakMLXBytes:Memory.peakMemory,peakProcessResidentBytes:residentPeak(),environment:ProcessInfo.processInfo.operatingSystemVersionString)
        }
        try require(localArtifactHashes(directory) == hashes,"Model artifacts changed during activation patching")
        try Task.checkCancellation()
        return report
    }
}
