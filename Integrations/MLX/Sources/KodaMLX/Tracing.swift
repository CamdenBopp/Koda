import Foundation
import Darwin
import Koda
import MLX
import MLXNN
import MLXLLM
import MLXLMCommon

/// Registration addresses, not proof of every reference used by a model forward.
func traceRegistry(_ model: Module, checkCancellation: Bool = true) throws -> [(String,Module)] {
    var result = [(String,Module)](), paths = Set<String>()
    func walk(_ module: Module, _ prefix: String, _ ancestors: Set<ObjectIdentifier>, _ depth: Int) throws {
        if checkCancellation { try Task.checkCancellation() }
        let id = ObjectIdentifier(module)
        try require(depth <= 128 && !ancestors.contains(id),"Trace discovery depth/cycle limit")
        var ancestry = ancestors; ancestry.insert(id)
        for (key,child) in module.children().flattened().sorted(by: { $0.0 < $1.0 }) {
            let path = prefix.isEmpty ? key : prefix+"."+key
            try require(!key.isEmpty && path.utf8.count <= 1024 && paths.insert(path).inserted && result.count < 16384,"Ambiguous or excessive trace registration addresses")
            result.append((path,child)); try walk(child,path,ancestry,depth+1)
        }
    }
    try walk(model,"",[],0); return result
}

/// Resolve a leaf update at its nearest registered parent. Sparse indices at the
/// model root can otherwise be interpreted as a dictionary instead of an array.
func replaceRegisteredModules(_ model: Module, replacements: [String:Module], checkCancellation: Bool = true) throws {
    let registry = [("",model)] + (try traceRegistry(model,checkCancellation:checkCancellation))
    var updates = [ObjectIdentifier:(Module,[String:Module])](), order = [ObjectIdentifier]()
    for (path,replacement) in replacements.sorted(by: { $0.key < $1.key }) {
        guard let parent = registry.filter({ $0.0.isEmpty || path.hasPrefix($0.0+".") }).max(by: { $0.0.count < $1.0.count }) else { throw KodaError.invalid("Missing module parent") }
        let key = parent.0.isEmpty ? path : String(path.dropFirst(parent.0.count+1))
        let parentID = ObjectIdentifier(parent.1)
        if updates[parentID] == nil { order.append(parentID); updates[parentID] = (parent.1,[:]) }
        var entries = updates[parentID]!.1
        if key.contains(".") {
            let container = key.split(separator:".")[0]+"."
            for (sibling,module) in parent.1.children().flattened() where sibling.hasPrefix(container) && entries[sibling] == nil { entries[sibling] = module }
        }
        entries[key] = replacement
        updates[parentID] = (parent.1,entries)
    }
    for id in order { let (parent,entries) = updates[id]!; try parent.update(modules:.unflattened(entries),verify:.noUnusedKeys) }
}

public struct LinearTraceFailure: Error, Sendable, CustomStringConvertible {
    public let trace: MetadataTrace
    public let moduleIdentitiesRestored: Bool
    public let reason: String
    public var description: String { "\(trace.outcome.rawValue) trace (\(trace.events.count) events), module identities restored: \(moduleIdentitiesRestored); \(reason)" }
}
// All access is locked. The recorder is touched only on its original graph-building
// thread; foreign callers can set a failure but cannot inspect arrays/recorder state.
final class LinearTraceControl: @unchecked Sendable {
    let recorder: TraceRecorder
    let modules: [TraceModule]
    let capture: InvocationCaptureRequest?
    let patch: InvocationPatchPlan?
    private(set) var captured: CapturedInvocation?
    private var patchCount = 0
    private let owner = pthread_self()
    private let lock = NSLock()
    private var failure: (any Error)?
    init(_ recorder: TraceRecorder, modules: [TraceModule], capture: InvocationCaptureRequest? = nil, patch: InvocationPatchPlan? = nil) {
        self.recorder = recorder; self.modules = modules; self.capture = capture; self.patch = patch
    }
    @discardableResult func observe(moduleID: Int, input: MLXArray, output: MLXArray) -> MLXArray {
        lock.lock(); defer { lock.unlock() }
        guard failure == nil else { return output }
        do {
            try require(pthread_equal(owner,pthread_self()) != 0,"Cross-thread trace construction is unsupported")
            let event = try recorder.record(moduleID:moduleID,input:TraceTensorMetadata(shape:input.shape,dtype:String(describing:input.dtype)),output:TraceTensorMetadata(shape:output.shape,dtype:String(describing:output.dtype)))
            let module = modules[moduleID]
            if let capture, module.registeredPaths.contains(capture.selection.path), event.invocation == capture.selection.invocation {
                let positions = capture.positions ?? Array(0..<output.shape[1])
                try require(!positions.isEmpty && positions == positions.sorted() && Set(positions).count == positions.count && positions.allSatisfy { $0 >= 0 && $0 < output.shape[1] },"Invalid per-invocation positions")
                let (count,overflow) = positions.count.multipliedReportingOverflow(by:output.shape[2])
                try require(!overflow && count <= InvocationSnapshot.maximumValueBytes/4,"Per-invocation capture exceeds 8 MiB")
                let values = positions.flatMap { output[0,$0].asArray(Float.self) }
                try require(values.allSatisfy(\.isFinite),"Nonfinite per-invocation values")
                captured = CapturedInvocation(module:module,event:event,positions:positions,values:values)
            }
            if let patch, module.registeredPaths.contains(patch.selection.path), event.invocation == patch.selection.invocation {
                let replacement = try patch.replacement(module:module,input:event.input,output:event.output)
                patchCount += 1
                return which(MLXArray(replacement.mask,[1,output.shape[1],1]),MLXArray(replacement.values,output.shape).asType(output.dtype),output)
            }
        } catch { failure = error }
        return output
    }
    func check() throws {
        lock.lock(); defer { lock.unlock() }
        if let failure { throw failure }
        try Task.checkCancellation()
        if capture != nil { try require(captured != nil,"Selected capture invocation was not observed") }
        if patch != nil { try require(patchCount == 1,"Selected patch invocation was not observed exactly once") }
    }
}
private final class TracedLinear: Linear {
    let control: LinearTraceControl, moduleID: Int
    init(_ original: Linear, _ control: LinearTraceControl, _ moduleID: Int) {
        self.control = control; self.moduleID = moduleID
        super.init(weight:original.weight,bias:original.bias); train(original.training)
    }
    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let y = super.callAsFunction(x); return control.observe(moduleID:moduleID,input:x,output:y)
    }
}
private final class TracedQuantizedLinear: QuantizedLinear {
    let control: LinearTraceControl, moduleID: Int
    init(_ original: QuantizedLinear, _ control: LinearTraceControl, _ moduleID: Int) {
        self.control = control; self.moduleID = moduleID
        super.init(weight:original.weight,bias:original.bias,scales:original.scales,biases:original.biases,groupSize:original.groupSize,bits:original.bits,mode:original.mode,globalScale:original.globalScale)
        train(original.training)
    }
    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let y = super.callAsFunction(x); return control.observe(moduleID:moduleID,input:x,output:y)
    }
}

func withTracedProjections<T>(_ model: Module, paths: [String], limits: TraceLimits, capture: InvocationCaptureRequest? = nil, patch: InvocationPatchPlan? = nil, body: (LinearTraceControl) throws -> T) throws -> (T,MetadataTrace) {
    try limits.validate()
    try require((1...64).contains(paths.count) && Set(paths).count == paths.count && paths.allSatisfy { !$0.isEmpty && $0.utf8.count <= 1024 },"Trace requires 1...64 unique registered paths")
    let registry = try traceRegistry(model)
    let selected = try paths.map { path -> Module in
        guard let module = registry.first(where: { $0.0 == path })?.1 else { throw KodaError.invalid("Unknown trace module: \(path)") }
        return module
    }
    let selectedIDs = Set(selected.map(ObjectIdentifier.init))
    let groups = Dictionary(grouping:registry.filter { selectedIDs.contains(ObjectIdentifier($0.1)) },by: { ObjectIdentifier($0.1) }).values.sorted { $0.map(\.0).sorted()[0] < $1.map(\.0).sorted()[0] }
    var descriptors = [TraceModule](), originals = [String:Module](), originalModes = [String:Bool]()
    for (id,group) in groups.enumerated() {
        let original = group[0].1
        let kind: TraceModuleKind
        if type(of:original) == QuantizedLinear.self { kind = .quantizedLinear }
        else if type(of:original) == Linear.self { kind = .denseLinear }
        else { throw KodaError.invalid("Trace supports ordinary Linear/QuantizedLinear only") }
        descriptors.append(TraceModule(id:id,registeredPaths:group.map(\.0).sorted(),kind:kind,training:original.training))
        for (path,module) in group { originals[path] = module; originalModes[path] = module.training }
    }
    let recorder = try TraceRecorder(requestedPaths:paths,modules:descriptors,limits:limits)
    try capture?.selection.validate()
    try require(capture == nil || patch == nil,"Capture and patch require separate scoped forwards")
    let control = LinearTraceControl(recorder,modules:descriptors,capture:capture,patch:patch)
    var replacements = [String:Module]()
    for descriptor in descriptors {
        let original = originals[descriptor.registeredPaths[0]]!
        let wrapper: Module
        if let quantized = original as? QuantizedLinear { wrapper = TracedQuantizedLinear(quantized,control,descriptor.id) }
        else { wrapper = TracedLinear(original as! Linear,control,descriptor.id) }
        for path in descriptor.registeredPaths { replacements[path] = wrapper }
    }
    func verify(_ expected: [String:Module], modes: [String:Bool]? = nil, checkCancellation: Bool = true) throws {
        let actual = Dictionary(uniqueKeysWithValues:try traceRegistry(model,checkCancellation:checkCancellation))
        for (path,module) in expected {
            try require(actual[path] === module,"Trace module identity mismatch: \(path)")
            if let modes { try require(module.training == modes[path],"Trace changed module training mode") }
        }
    }
    func restore() throws {
        try replaceRegisteredModules(model,replacements:originals,checkCancellation:false)
        try (model as? any LanguageModel)?.prepare()
        try verify(originals,modes:originalModes,checkCancellation:false)
    }
    do {
        try replaceRegisteredModules(model,replacements:replacements)
        try (model as? any LanguageModel)?.prepare()
        try verify(replacements,modes:originalModes)
        let result = try body(control); try control.check()
        try restore()
        return (result,try recorder.complete())
    } catch {
        let reason = error
        // Cancelled tasks must still restore. Discovery for verification therefore
        // cannot use its usual task-cancellation checks on this cleanup path.
        var restored = false, message = String(describing:reason)
        do { try restore(); restored = true }
        catch { message += "; restoration failed: \(error)" }
        let partial = try recorder.abort(reason)
        throw LinearTraceFailure(trace:partial,moduleIdentitiesRestored:restored,reason:String(message.prefix(1000)))
    }
}

private let legacyTraceProducer = "koda-linear-metadata-1;\(activationProducer)"
let nativeTraceProducer = "koda-linear-metadata-2;\(activationProducer)"
private struct NativeTraceSpecification: Encodable {
    let modelArtifacts: [String:String]
    let producer: String
    let prompt: String
    let inputTokenIDs: [Int]
    let requestedPaths: [String]
    let limits: TraceLimits
}
func nativeTraceFingerprint(modelArtifacts: [String:String], producer: String, prompt: String, inputTokenIDs: [Int], paths: [String], limits: TraceLimits) throws -> String {
    sha256(try JSONArtifact.encode(NativeTraceSpecification(modelArtifacts:modelArtifacts,producer:producer,prompt:prompt,inputTokenIDs:inputTokenIDs,requestedPaths:paths.sorted(),limits:limits)))
}
public struct NativeTraceReport: Codable, Sendable {
    public let schemaVersion: Int
    public let trace: MetadataTrace
    public let modelArtifacts: [String:String]
    public let producer: String
    public let specificationSHA256: String
    public let prompt: String
    public let inputTokenIDs: [Int]
    public let baselineTopToken: Int
    public let tracedTopToken: Int
    public let wrapperMaxLogitError: Double
    public let restorationMaxLogitError: Double
    public let wrapperParity: TraceParityEvidence?
    public let restorationParity: TraceParityEvidence?
    public let absoluteTolerance: Double
    public let replayAvailability: String
    public let completionBoundary: String
    public let graphConstructionSeconds: Double
    public let outputCompletionSeconds: Double
    public let elapsedSeconds: Double
    public let peakMLXBytes: Int
    public let environment: String
    public func validate() throws {
        try trace.validate()
        try require([1,2].contains(schemaVersion) && trace.outcome == .completed && replayAvailability == "unavailable-metadata-only" && completionBoundary == "full-model-logits-eval; event-values-unverified","Invalid native trace boundary/status")
        try require(!modelArtifacts.isEmpty && modelArtifacts.allSatisfy { !$0.key.isEmpty && $0.value.count == 64 && $0.value.utf8.allSatisfy { (48...57).contains($0) || (97...102).contains($0) } },"Invalid native trace identity")
        try require(producer == (schemaVersion == 1 ? legacyTraceProducer : nativeTraceProducer) && !prompt.isEmpty && prompt.utf8.count <= 16384 && (1...256).contains(inputTokenIDs.count) && inputTokenIDs.allSatisfy { $0 >= 0 },"Invalid native trace input/producer")
        if schemaVersion == 2 {
            guard let wrapperParity, let restorationParity else { throw KodaError.invalid("Missing all-position trace parity") }
            try wrapperParity.validate(); try restorationParity.validate()
            try require(wrapperParity.positions == inputTokenIDs.count && restorationParity.positions == inputTokenIDs.count && wrapperParity.vocabulary == restorationParity.vocabulary && wrapperParity.maximumError == wrapperMaxLogitError && restorationParity.maximumError == restorationMaxLogitError,"Trace parity coverage mismatch")
        } else { try require(wrapperParity == nil && restorationParity == nil,"Historical trace has unexpected parity semantics") }
        try require(specificationSHA256 == sha256(JSONArtifact.encode(NativeTraceSpecification(modelArtifacts:modelArtifacts,producer:producer,prompt:prompt,inputTokenIDs:inputTokenIDs,requestedPaths:trace.requestedPaths,limits:trace.limits))),"Trace specification fingerprint mismatch")
        try require(baselineTopToken >= 0 && tracedTopToken == baselineTopToken && absoluteTolerance == 1e-4 && [wrapperMaxLogitError,restorationMaxLogitError].allSatisfy { $0.isFinite && $0 >= 0 && $0 <= absoluteTolerance },"Trace parity/restoration checks failed")
        try require([graphConstructionSeconds,outputCompletionSeconds,elapsedSeconds].allSatisfy { $0.isFinite && $0 >= 0 },"Invalid trace timing")
    }
    public func writeNew(to url: URL) throws {
        try validate(); try require(JSONArtifact.encode(self).count <= MetadataTrace.maximumJSONBytes,"Native trace exceeds JSON budget")
        try JSONArtifact.writeNew(self,to:url)
    }
    public static func load(from url: URL) throws -> Self {
        let report = try JSONDecoder().decode(Self.self,from:JSONArtifact.readData(from:url,maximumBytes:MetadataTrace.maximumJSONBytes))
        try report.validate(); return report
    }
}
extension NativeExperiment {
    public static func trace(directory: URL, sitePaths: [String], prompt: String, limits: TraceLimits = TraceLimits(), maximumTokens: Int = 256) async throws -> NativeTraceReport {
        try await traceWithCapture(directory:directory,sitePaths:sitePaths,prompt:prompt,limits:limits,maximumTokens:maximumTokens,capture:nil).0
    }
    static func traceWithCapture(directory: URL, sitePaths: [String], prompt: String, limits: TraceLimits, maximumTokens: Int, capture: InvocationCaptureRequest?) async throws -> (NativeTraceReport,CapturedInvocation?) {
        try limits.validate()
        try require((1...64).contains(sitePaths.count) && Set(sitePaths).count == sitePaths.count && sitePaths.allSatisfy { !$0.isEmpty && $0.utf8.count <= 1024 },"Trace requires 1...64 unique registered paths")
        try require(!prompt.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty && prompt.utf8.count <= 16384 && (1...256).contains(maximumTokens),"Invalid trace prompt/token bound")
        let directory = try localModelDirectory(directory), started = Date(), hashes = try localArtifactHashes(directory)
        let container = try await LLMModelFactory.shared.loadContainer(from:directory,using:LocalTokenizerLoader())
        let report = try await container.perform { context in
            let ids = context.tokenizer.encode(text:prompt,addSpecialTokens:true)
            try require(ids.count <= maximumTokens,"Trace prompt exceeds token bound")
            try validateActivationTokens(ids,vocabulary:activationVocabulary(context))
            func forward() throws -> MLXArray {
                try Task.checkCancellation()
                let logits = context.model(LMInput.Text(tokens:MLXArray(ids).expandedDimensions(axis:0)),cache:nil,state:nil).logits
                try require(logits.nbytes <= 256*1024*1024,"Trace model logits exceed 256 MiB")
                return logits
            }
            let original = try forward(); eval(original)
            let baseline = try selectedLogitRows(original,inputLength:ids.count,positions:[ids.count-1])
            let tracedResult: ((MLXArray,Double,Double,CapturedInvocation?),MetadataTrace)
            do { tracedResult = try withTracedProjections(context.model,paths:sitePaths,limits:limits,capture:capture) { control in
                let begin = ProcessInfo.processInfo.systemUptime
                let logits = try forward()
                let submitted = ProcessInfo.processInfo.systemUptime
                try control.check(); eval(logits); try control.check()
                let finished = ProcessInfo.processInfo.systemUptime
                return (logits,submitted-begin,finished-submitted,control.captured)
            } } catch {
                let failure = error as? LinearTraceFailure
                let outcome = failure?.trace.outcome ?? (error is CancellationError ? .cancelled : .failed)
                let diagnostic = NativeTraceDiagnostic(schemaVersion:1,outcome:outcome,trace:failure?.trace,modelArtifacts:hashes,producer:nativeTraceProducer,prompt:prompt,inputTokenIDs:ids,requestedPaths:sitePaths.sorted(),limits:limits,reason:String(String(describing:error).prefix(1800)),moduleRestoration:failure.map { $0.moduleIdentitiesRestored ? "verified" : "failed" } ?? "not-installed",numericalRestoration:"not-measured-after-failure",specificationSHA256:try nativeTraceFingerprint(modelArtifacts:hashes,producer:nativeTraceProducer,prompt:prompt,inputTokenIDs:ids,paths:sitePaths,limits:limits))
                try diagnostic.validate(); throw NativeTraceFailure(diagnostic:diagnostic)
            }
            let ((traced,construction,completion,payload),metadata) = tracedResult
            var measuredRestoration: TraceParityEvidence?, measuredWrapper: TraceParityEvidence?
            do {
            let restored = try forward(); eval(restored)
            let restoration = try allPositionTraceParity(restored,original); measuredRestoration = restoration
            let drift = try allPositionTraceParity(traced,original); measuredWrapper = drift
            func top(_ values: [Double]) -> Int {
                var best = 0
                for i in values.indices where values[i] > values[best] { best = i }
                return best
            }
            let fingerprint = sha256(try JSONArtifact.encode(NativeTraceSpecification(modelArtifacts:hashes,producer:nativeTraceProducer,prompt:prompt,inputTokenIDs:ids,requestedPaths:metadata.requestedPaths,limits:limits)))
            let last = try selectedLogitRows(traced,inputLength:ids.count,positions:[ids.count-1])
            let result = NativeTraceReport(schemaVersion:2,trace:metadata,modelArtifacts:hashes,producer:nativeTraceProducer,specificationSHA256:fingerprint,prompt:prompt,inputTokenIDs:ids,baselineTopToken:top(baseline[0]),tracedTopToken:top(last[0]),wrapperMaxLogitError:drift.maximumError,restorationMaxLogitError:restoration.maximumError,wrapperParity:drift,restorationParity:restoration,absoluteTolerance:1e-4,replayAvailability:"unavailable-metadata-only",completionBoundary:"full-model-logits-eval; event-values-unverified",graphConstructionSeconds:construction,outputCompletionSeconds:completion,elapsedSeconds:Date().timeIntervalSince(started),peakMLXBytes:Memory.peakMemory,environment:ProcessInfo.processInfo.operatingSystemVersionString)
            try result.validate(); return (result,payload)
            } catch {
                var diagnostic = NativeTraceDiagnostic(schemaVersion:1,outcome:error is CancellationError ? .cancelled : .failed,trace:metadata,modelArtifacts:hashes,producer:nativeTraceProducer,prompt:prompt,inputTokenIDs:ids,requestedPaths:sitePaths.sorted(),limits:limits,reason:String(String(describing:error).prefix(1800)),moduleRestoration:"verified",numericalRestoration:measuredRestoration == nil ? "not-measured-after-failure" : "measured",specificationSHA256:try nativeTraceFingerprint(modelArtifacts:hashes,producer:nativeTraceProducer,prompt:prompt,inputTokenIDs:ids,paths:sitePaths,limits:limits))
                diagnostic.wrapperParity = measuredWrapper; diagnostic.restorationParity = measuredRestoration
                try diagnostic.validate(); throw NativeTraceFailure(diagnostic:diagnostic)
            }
        }
        do {
            try require(localArtifactHashes(directory) == hashes,"Model artifacts changed during tracing")
            try Task.checkCancellation(); return report
        } catch {
            var diagnostic = NativeTraceDiagnostic(schemaVersion:1,outcome:error is CancellationError ? .cancelled : .failed,trace:report.0.trace,modelArtifacts:hashes,producer:nativeTraceProducer,prompt:prompt,inputTokenIDs:report.0.inputTokenIDs,requestedPaths:sitePaths.sorted(),limits:limits,reason:String(String(describing:error).prefix(1800)),moduleRestoration:"verified",numericalRestoration:"measured",specificationSHA256:report.0.specificationSHA256)
            diagnostic.wrapperParity = report.0.wrapperParity; diagnostic.restorationParity = report.0.restorationParity
            try diagnostic.validate(); throw NativeTraceFailure(diagnostic:diagnostic)
        }
    }
}
