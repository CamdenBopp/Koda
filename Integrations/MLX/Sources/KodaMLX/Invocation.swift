import Foundation
import Koda
import MLX
import MLXLLM
import MLXLMCommon

struct InvocationCaptureRequest: Sendable {
    let selection: InvocationSelection
    let positions: [Int]?
}
struct CapturedInvocation: Sendable {
    let module: TraceModule
    let event: TraceEvent
    let positions: [Int]
    let values: [Float]
}
let invocationProducer = "koda-invocation-1;\(activationProducer)"
public struct NativeInvocationCapture: Codable, Sendable {
    public let snapshot: InvocationSnapshot
    public let report: NativeTraceReport
    public let snapshotSHA256: String
    public func validate() throws {
        try snapshot.validate(); try report.validate()
        try require(snapshotSHA256 == snapshot.fingerprint() && snapshot.traceRunID == report.trace.runID && snapshot.modelArtifacts == report.modelArtifacts && report.trace.modules.contains(snapshot.module) && report.trace.events.contains(snapshot.event) && snapshot.sourceInvocationCount == report.trace.invocationCounts[snapshot.module.id],"Invocation capture/report mismatch")
    }
}
public struct NativeInvocationPatchReport: Codable, Sendable {
    public let schemaVersion: Int
    public let snapshotSHA256: String
    public let modelArtifacts: [String:String]
    public let producer: String
    public let target: EvaluationCase
    public let settings: ScoringSettings
    public let selection: InvocationSelection
    public let alignment: [InvocationTokenAlignment]
    public let sourceRecaptureMaxError: Double
    public let wrapperParity: TraceParityEvidence
    public let restorationParity: TraceParityEvidence
    public let effect: TraceParityEvidence
    public let trace: MetadataTrace
    public let result: NativeRecord
    public func validate() throws {
        try target.validate(); try settings.validate(); try selection.validate(); try trace.validate(); try result.continuation?.validate()
        try wrapperParity.validate(); try restorationParity.validate(); try effect.validate()
        try require(schemaVersion == 1 && producer == invocationProducer && trace.outcome == .completed && sourceRecaptureMaxError.isFinite && sourceRecaptureMaxError >= 0 && sourceRecaptureMaxError <= 1e-4 && wrapperParity.maximumError <= 1e-4 && restorationParity.maximumError <= 1e-4,"Invocation patch verification failed")
        try require(snapshotSHA256.utf8.count == 64 && snapshotSHA256.utf8.allSatisfy { (48...57).contains($0) || (97...102).contains($0) } && !modelArtifacts.isEmpty && modelArtifacts.allSatisfy { !$0.key.isEmpty && $0.value.utf8.count == 64 && $0.value.utf8.allSatisfy { (48...57).contains($0) || (97...102).contains($0) } },"Invalid invocation report fingerprints")
        try require(result.id == target.id && !result.prefixTokens.isEmpty && result.prefixTokens.count <= settings.maximumPrefixTokens && result.prefixTokens.allSatisfy { $0 >= 0 },"Invocation target record mismatch")
        let positions = settings.mode == .firstToken ? result.prefixTokens.count : result.prefixTokens.count+result.scoredTokenCount-1
        try require([wrapperParity,restorationParity,effect].allSatisfy { $0.positions == positions && $0.vocabulary == wrapperParity.vocabulary },"Invocation parity coverage mismatch")
        try require(trace.requestedPaths == [selection.path] && trace.modules.count == 1 && trace.modules[0].registeredPaths.contains(selection.path) && trace.events.contains { $0.moduleID == trace.modules[0].id && $0.invocation == selection.invocation && $0.output.shape[1] == positions },"Invocation selection not observed")
        try require(!alignment.isEmpty && alignment.count <= 256 && Set(alignment.map(\.targetPosition)).count == alignment.count && alignment.allSatisfy { $0.sourcePosition >= 0 && $0.sourcePosition < 256 && result.prefixTokens.indices.contains($0.targetPosition) },"Invalid invocation report alignment")
        try validateScoringRecord(result,mode:settings.mode)
    }
    public func writeNew(to url: URL) throws { try validate(); try require(JSONArtifact.encode(self).count <= MetadataTrace.maximumJSONBytes,"Invocation report JSON budget exceeded"); try JSONArtifact.writeNew(self,to:url) }
    public static func load(from url: URL) throws -> Self {
        let report = try JSONDecoder().decode(Self.self,from:JSONArtifact.readData(from:url,maximumBytes:MetadataTrace.maximumJSONBytes)); try report.validate(); return report
    }
}
extension NativeExperiment {
    public static func captureInvocation(directory: URL, selection: InvocationSelection, prompt: String, positions: [Int]? = nil, limits: TraceLimits = TraceLimits()) async throws -> NativeInvocationCapture {
        try selection.validate()
        let request = InvocationCaptureRequest(selection:selection,positions:positions?.sorted())
        let (report,payload) = try await traceWithCapture(directory:directory,sitePaths:[selection.path],prompt:prompt,limits:limits,maximumTokens:256,capture:request)
        guard let payload else { throw KodaError.invalid("Invocation payload missing") }
        let snapshot = try InvocationSnapshot(modelArtifacts:report.modelArtifacts,producer:invocationProducer,sourcePrompt:prompt,inputTokenIDs:report.inputTokenIDs,traceRunID:report.trace.runID,module:payload.module,event:payload.event,sourceInvocationCount:report.trace.invocationCounts[payload.module.id],positions:payload.positions,values:payload.values)
        let result = NativeInvocationCapture(snapshot:snapshot,report:report,snapshotSHA256:try snapshot.fingerprint())
        try result.validate(); return result
    }
    public static func patchInvocation(directory: URL, snapshot: InvocationSnapshot, selection: InvocationSelection, target: EvaluationCase, alignment: [InvocationTokenAlignment], settings: ScoringSettings = ScoringSettings()) async throws -> NativeInvocationPatchReport {
        try snapshot.validate(); try selection.validate(); try target.validate(); try settings.validate()
        let directory = try localModelDirectory(directory), hashes = try localArtifactHashes(directory)
        try require(snapshot.modelArtifacts == hashes && snapshot.producer == invocationProducer,"Invocation model/tokenizer/producer mismatch")
        let container = try await LLMModelFactory.shared.loadContainer(from:directory,using:LocalTokenizerLoader())
        let report = try await container.perform { context in
            let vocabulary = try activationVocabulary(context)
            try validateActivationTokens(snapshot.inputTokenIDs,vocabulary:vocabulary)
            try require(context.tokenizer.encode(text:snapshot.sourcePrompt,addSpecialTokens:true) == snapshot.inputTokenIDs,"Invocation source text/token mismatch")
            let targetIDs = context.tokenizer.encode(text:target.prefix,addSpecialTokens:true)
            try validateActivationTokens(targetIDs,vocabulary:vocabulary)
            let plan = try InvocationPatchPlan(snapshot:snapshot,target:selection,targetTokenIDs:targetIDs,alignment:alignment,modelArtifacts:hashes,producer:invocationProducer)
            func forward(_ ids: [Int]) throws -> MLXArray {
                try Task.checkCancellation(); try validateActivationTokens(ids,vocabulary:vocabulary)
                let output = context.model(LMInput.Text(tokens:MLXArray(ids).expandedDimensions(axis:0)),cache:nil,state:nil).logits
                try require(output.nbytes <= 256*1024*1024,"Invocation logits exceed budget"); eval(output); return output
            }
            let request = InvocationCaptureRequest(selection:InvocationSelection(path:snapshot.module.registeredPaths[0],invocation:snapshot.event.invocation),positions:snapshot.positions)
            let (payload,sourceTrace) = try withTracedProjections(context.model,paths:[request.selection.path],limits:TraceLimits(),capture:request) { control in
                _ = try forward(snapshot.inputTokenIDs); try control.check(); return control.captured!
            }
            try require(payload.module.registeredPaths == snapshot.module.registeredPaths && payload.module.kind == snapshot.module.kind && payload.module.training == snapshot.module.training && payload.event.input == snapshot.event.input && payload.event.output == snapshot.event.output && sourceTrace.invocationCounts[payload.module.id] == snapshot.sourceInvocationCount && payload.values.count == snapshot.values.count,"Invocation source call profile mismatch")
            let sourceError = zip(payload.values,snapshot.values).map { abs(Double($0)-Double($1)) }.max() ?? 0
            try require(sourceError <= 1e-4,"Invocation source payload differs from fresh capture")
            let scoring = try NativeScoring(context:context,samples:[target],settings:settings,vocabularySize:vocabulary)
            let input = scoring.plans[0].inputIDs, baseline = try forward(scoring.plans[0].inputIDs)
            let (unmodified,_) = try withTracedProjections(context.model,paths:[selection.path],limits:TraceLimits()) { _ in try forward(input) }
            let wrapper = try allPositionTraceParity(unmodified,baseline)
            let (candidate,trace) = try withTracedProjections(context.model,paths:[selection.path],limits:TraceLimits(),patch:plan) { _ in try forward(input) }
            let rows = try selectedLogitRows(candidate,inputLength:input.count,positions:scoring.plans[0].positions)
            let record = try scoring.record(index:0,candidateRows:rows)
            let effect = try allPositionTraceParity(candidate,baseline)
            let restored = try allPositionTraceParity(forward(input),baseline)
            return NativeInvocationPatchReport(schemaVersion:1,snapshotSHA256:try snapshot.fingerprint(),modelArtifacts:hashes,producer:invocationProducer,target:target,settings:settings,selection:selection,alignment:plan.alignment,sourceRecaptureMaxError:sourceError,wrapperParity:wrapper,restorationParity:restored,effect:effect,trace:trace,result:record)
        }
        try report.validate(); try require(localArtifactHashes(directory) == hashes,"Model changed during invocation patch")
        try Task.checkCancellation(); return report
    }
}
