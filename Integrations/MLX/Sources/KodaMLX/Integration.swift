import Foundation
import Darwin
import Koda
import MLX
import MLXNN
import MLXLLM
import MLXLMCommon
import Tokenizers

private struct LocalTokenizer: MLXLMCommon.Tokenizer {
    let base: any Tokenizers.Tokenizer
    var bosToken: String? { base.bosToken }
    var eosToken: String? { base.eosToken }
    var unknownToken: String? { base.unknownToken }
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { base.encode(text:text,addSpecialTokens:addSpecialTokens) }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { base.decode(tokens:tokenIds,skipSpecialTokens:skipSpecialTokens) }
    func convertTokenToId(_ token: String) -> Int? { base.convertTokenToId(token) }
    func convertIdToToken(_ id: Int) -> String? { base.convertIdToToken(id) }
    func applyChatTemplate(messages: [[String:any Sendable]], tools: [[String:any Sendable]]?, additionalContext: [String:any Sendable]?) throws -> [Int] {
        try base.applyChatTemplate(messages:messages,chatTemplate:nil,addGenerationPrompt:true,truncation:false,maxLength:nil,tools:tools,additionalContext:additionalContext)
    }
}
struct LocalTokenizerLoader: TokenizerLoader {
    func load(from directory: URL) async throws -> any MLXLMCommon.Tokenizer {
        LocalTokenizer(base:try await AutoTokenizer.from(modelFolder:directory))
    }
}

final class Intervention {
    var capture: [Float]?
    var capturePositions: [Int]?
    var capturedRows: [Float]?
    var observedWidth: Int?
    var observedDType: ActivationDType?
    var invocations = 0
    var patchPlan: ActivationPatchPlan?
    var direction: MLXArray?
    var strength: Float = 0
    var error: String?
    func resetObservation() {
        capture = nil; capturedRows = nil; observedWidth = nil; observedDType = nil
        error = nil; invocations = 0
    }
    func checkObservation() throws {
        if let error { throw KodaError.invalid(error) }
        try require(capture != nil,"Selected module did not execute")
        if capturePositions != nil || patchPlan != nil {
            try require(invocations == 1,"Activation capture/patch requires exactly one site invocation per forward")
        }
    }
    func apply(_ y: MLXArray) -> MLXArray {
        invocations += 1
        if error != nil { return y }
        guard y.ndim == 3 && y.shape[0] == 1 && y.shape[1] > 0 && y.shape[2] > 0 else {
            error = "Expected unpadded [1,time,width] projection output, got \(y.shape)"
            return y
        }
        do {
            let dtype: ActivationDType?
            switch y.dtype {
            case .float32: dtype = .float32
            case .float16: dtype = .float16
            case .bfloat16: dtype = .bfloat16
            default: dtype = nil
            }
            if capturePositions != nil || patchPlan != nil {
                try require(invocations == 1,"Activation capture/patch requires exactly one site invocation per forward")
                try require(dtype != nil,"Unsupported activation dtype")
                try require(y.shape[2] <= ActivationSnapshot.maximumValueBytes/4,"Activation row exceeds capture budget")
            }
            observedWidth = y.shape[2]; observedDType = dtype
            capture = y[0,y.shape[1]-1].asArray(Float.self)
            if let positions = capturePositions {
                try require(!positions.isEmpty && positions == positions.sorted() && Set(positions).count == positions.count && positions.allSatisfy { $0 >= 0 && $0 < y.shape[1] },"Invalid activation capture positions")
                let (count,overflow) = positions.count.multipliedReportingOverflow(by:y.shape[2])
                try require(!overflow && count <= ActivationSnapshot.maximumValueBytes/4,"Activation capture exceeds 8 MiB")
                let rows = positions.flatMap { y[0,$0].asArray(Float.self) }
                try require(rows.allSatisfy(\.isFinite),"Nonfinite activation capture")
                capturedRows = rows
            }
            if let plan = patchPlan {
                try require(direction == nil || strength == 0,"Cannot mix activation patching and direction projection")
                let replacement = try plan.replacement(contextTokenCount:y.shape[1],featureWidth:y.shape[2],outputDType:dtype!)
                let mask = MLXArray(replacement.mask.map { $0 != 0 },[1,y.shape[1],1])
                let values = MLXArray(replacement.values,y.shape).asType(y.dtype)
                return which(mask,values,y)
            }
        } catch { self.error = String(describing:error); return y }
        guard let direction, strength != 0 else { return y }
        guard direction.shape == [y.shape[2]] else { error = "Projection direction width mismatch"; return y }
        // This modifies the selected projection contribution at ALL prefix positions.
        let u = direction.asType(y.dtype)
        return y - strength * sum(y*u,axis:-1,keepDims:true)*u
    }
}
private final class ObservedLinear: Linear {
    let intervention: Intervention
    init(_ original: Linear, _ intervention: Intervention) {
        self.intervention = intervention
        super.init(weight:original.weight,bias:original.bias)
    }
    override func callAsFunction(_ x: MLXArray) -> MLXArray { intervention.apply(super.callAsFunction(x)) }
}
private final class ObservedQuantizedLinear: QuantizedLinear {
    let intervention: Intervention
    init(_ original: QuantizedLinear, _ intervention: Intervention) {
        self.intervention = intervention
        super.init(weight:original.weight,bias:original.bias,scales:original.scales,biases:original.biases,groupSize:original.groupSize,bits:original.bits,mode:original.mode,globalScale:original.globalScale)
    }
    override func callAsFunction(_ x: MLXArray) -> MLXArray { intervention.apply(super.callAsFunction(x)) }
}
func withProjection<T>(_ model: Module, path: String, intervention: Intervention, body: () throws -> T) throws -> T {
    guard let original = model.namedModules().first(where: { $0.0 == path })?.1 else { throw KodaError.invalid("Unknown module path: \(path)") }
    let replacement: Module
    if let layer = original as? QuantizedLinear {
        try require(type(of:layer) == QuantizedLinear.self,"Unsupported specialized quantized projection")
        replacement = ObservedQuantizedLinear(layer,intervention)
    }
    else if let layer = original as? Linear {
        try require(type(of:layer) == Linear.self,"Unsupported specialized dense projection")
        replacement = ObservedLinear(layer,intervention)
    }
    else { throw KodaError.invalid("Selected module is not a supported linear projection") }
    return try withReplacement(model,path:path,replacement:replacement,body:body)
}
func withReplacement<T>(_ model: Module, path: String, replacement: Module, body: () throws -> T) throws -> T {
    guard let original = model.namedModules().first(where: { $0.0 == path })?.1 else { throw KodaError.invalid("Unknown replacement path") }
    func restore() throws {
        try replaceRegisteredModules(model,replacements:[path:original],checkCancellation:false)
        try (model as? any LanguageModel)?.prepare()
        try require(model.namedModules().contains { $0.0 == path && $0.1 === original }, "Original module identity not restored")
    }
    do {
        try replaceRegisteredModules(model,replacements:[path:replacement])
        try (model as? any LanguageModel)?.prepare()
        let result = try body()
        try restore()
        return result
    } catch {
        let failure = error
        do { try restore() } catch { throw KodaError.invalid("Restoration failed: \(error); original failure: \(failure)") }
        throw failure
    }
}

public typealias NativeSample = EvaluationCase
public struct NativeRecord: Codable, Sendable {
    public let id: String
    public let prefixTokens: [Int]
    /// First target ID, retained for compatibility. Full targets are in continuation.tokens.
    public let expectedNextToken: Int
    /// Token-mean NLL over the scored continuation; one token in legacy mode.
    public let baselineNLL: Double
    public let candidateNLL: Double
    public let forwardKL: Double
    public let baselineTopToken: Int
    public let candidateTopToken: Int
    public let continuation: ContinuationScores?
    public var scoredTokenCount: Int { continuation?.tokenCount ?? 1 }
    public var baselineGreedyMatch: Bool { continuation?.baselineGreedyMatch ?? (baselineTopToken == expectedNextToken) }
    public var candidateGreedyMatch: Bool { continuation?.candidateGreedyMatch ?? (candidateTopToken == expectedNextToken) }
    public init(id: String, prefixTokens: [Int], expectedNextToken: Int, baselineNLL: Double, candidateNLL: Double, forwardKL: Double, baselineTopToken: Int, candidateTopToken: Int, continuation: ContinuationScores? = nil) {
        self.id = id; self.prefixTokens = prefixTokens; self.expectedNextToken = expectedNextToken
        self.baselineNLL = baselineNLL; self.candidateNLL = candidateNLL; self.forwardKL = forwardKL
        self.baselineTopToken = baselineTopToken; self.candidateTopToken = candidateTopToken; self.continuation = continuation
    }
}
public struct NativePatch: Codable, Sendable {
    public let file: String
    public let acceptance: AcceptanceDecision
    public let sha256: String
    public let parameterNames: [String]
    public let weightShape: [Int]
    public let runtimeVersusBakedMaxLogitError: Double
    public let runtimeEquivalenceAbsoluteTolerance: Double
    public let runtimeEquivalentWithinTolerance: Bool
    public let bakedValidation: [NativeRecord]
    public let bakedAudit: [NativeRecord]
}
public struct NativeCandidateTrial: Codable, Sendable {
    public let id: Int
    public let strength: Double
    public let objective: Double
    public let validationEligible: Bool
    public let validationChecks: [AcceptanceCheck]
}
public struct NativeReport: Codable, Sendable {
    public let schemaVersion: Int
    public let configuration: ExperimentConfiguration
    public let configurationSHA256: String
    public let modelDirectory: String
    public let artifactSHA256: [String:String]
    public let mlxRevision: String
    public let mlxLMRevision: String
    public let tokenizerRevision: String
    public let projection: String
    public let interventionScope: String
    public let direction: [Double]
    public let extractionPositiveTokens: [[Int]]
    public let extractionNegativeTokens: [[Int]]
    public let validationSamples: [NativeSample]
    public let auditSamples: [NativeSample]
    public let strength: Double
    public let seed: UInt64
    public let sampler: Sampler
    public let objectiveDefinition: String
    public let baselineObjective: Double
    public let selectedObjective: Double
    public let searchExecution: CandidateExecution?
    public let candidateTrials: [NativeCandidateTrial]?
    public let runtimeValidation: [NativeRecord]?
    public let runtimeAudit: [NativeRecord]?
    public let selectedExportMetricError: Double?
    public let validationCorpus: ContinuationCorpus?
    public let auditCorpus: ContinuationCorpus?
    public let validation: [NativeRecord]
    public let audit: [NativeRecord]
    public let unmodifiedWrapperMaxLogitError: Double
    public let restorationMaxLogitError: Double
    public let elapsedSeconds: Double
    public let peakMLXBytes: Int
    public let peakProcessResidentBytes: UInt64
    public let implementationVersion: String
    public let environment: String
    public let patch: NativePatch?
}
public enum NativeExperiment {
    public static func artifactHashes(directory: URL) throws -> [String:String] { try localArtifactHashes(directory) }
    public static func inspect(directory: URL) async throws -> [String] {
        let directory = try localModelDirectory(directory)
        let model = try await LLMModelFactory.shared.loadContainer(from:directory,using:LocalTokenizerLoader())
        return await model.perform { context in
            context.model.namedModules().compactMap { name,module in
                guard let linear = module as? Linear else { return nil }
                return "\(name)  \(linear is QuantizedLinear ? "quantized" : "dense")  stored weight \(linear.weight.shape)"
            }
        }
    }
    public static func run(directory: URL, projection: String, trials: Int = 12, seed: UInt64 = 42, configuration: ExperimentConfiguration = .smoke, exportPatchTo: URL? = nil, onTrial: (@Sendable (NativeCandidateTrial) throws -> Void)? = nil) async throws -> NativeReport {
        let directory = try localModelDirectory(directory)
        try configuration.validate()
        try require((1...100).contains(trials), "Native trial budget must be 1...100")
        if let exportPatchTo { try require(!FileManager.default.fileExists(atPath:exportPatchTo.path),"Patch already exists") }
        let started = Date()
        let artifactHashes = try localArtifactHashes(directory)
        let container = try await LLMModelFactory.shared.loadContainer(from:directory,using:LocalTokenizerLoader())
        return try await container.perform { context in
            let execution = configuration.resolvedCandidateExecution
            guard let original = context.model.namedModules().first(where: { $0.0 == projection })?.1 as? Linear else {
                throw KodaError.invalid("Selected module is not a linear projection")
            }
            if execution == .bakedWeights || exportPatchTo != nil {
                try require(type(of:original) == Linear.self,"Baked search/export requires an ordinary dense Linear")
            }
            let scoring = try NativeScoring(context:context,configuration:configuration)
            let positive = scoring.positive, negative = scoring.negative
            let validation = configuration.dataset.validation, audit = configuration.dataset.audit
            let baseline = scoring.baseline
            let control = Intervention()
            var wrapperError = 0.0, direction = [Double]()
            try withProjection(context.model,path:projection,intervention:control) {
                wrapperError = try maximumLogitError(scoring.allLogits(control:control),baseline)
                try require(wrapperError < 1e-4,"Disabled wrapper changed baseline logits")
                func captures(_ prompts: [[Int]]) throws -> [[Double]] {
                    try prompts.map { ids in
                        _ = try scoring.logits(ids,control:control)
                        return control.capture!.map(Double.init)
                    }
                }
                direction = try Numerics.direction(positive:captures(positive),negative:captures(negative))
            }
            control.direction = MLXArray(direction.map(Float.init))
            let editor: DenseEditor? = type(of:original) == Linear.self ? try DenseEditor(layer:original,direction:direction) : nil
            func objective(_ rows: [NativeRecord]) -> Double { nativeObjective(rows,weight:configuration.divergenceWeight) }
            let baselineRows = try scoring.records(scoring.validationIndices,useBaseline:true)
            let baselineObjective = objective(baselineRows)
            var best = baselineObjective, selected = 0.0, bestRows = baselineRows
            var selectedDense = try editor?.candidate(strength:0)
            var sampler = try Sampler(domain:.continuous(lower:0,upper:configuration.maximumStrength),seed:seed)
            var candidateTrials = [NativeCandidateTrial]()
            for _ in 0..<trials {
                try Task.checkCancellation()
                let trial = try sampler.ask()
                guard case .number(let alpha) = trial.value else { throw KodaError.invalid("Unexpected sampler domain") }
                var completion: NativeCandidateTrial?
                do {
                    let rows: [NativeRecord]
                    let candidate: Linear?
                    switch execution {
                    case .bakedWeights:
                        guard let editor else { throw KodaError.invalid("Dense editor unavailable") }
                        let dense = try editor.candidate(strength:alpha)
                        candidate = dense
                        rows = try withReplacement(context.model,path:projection,replacement:dense) {
                            try scoring.records(scoring.validationIndices)
                        }
                    case .runtimeProjection:
                        candidate = nil; control.strength = Float(alpha)
                        rows = try withProjection(context.model,path:projection,intervention:control) {
                            try scoring.records(scoring.validationIndices,control:control)
                        }
                    }
                    let score = objective(rows)
                    let checks = try AcceptanceDecision.splitChecks(qualityRows(rows),name:"validation",policy:configuration.acceptance)
                    let eligible = checks.allSatisfy(\.passed)
                    try sampler.finish(trial.id,objective:score)
                    let completed = NativeCandidateTrial(id:trial.id,strength:alpha,objective:score,validationEligible:eligible,validationChecks:checks)
                    candidateTrials.append(completed)
                    completion = completed
                    if eligible && score < best {
                        best = score; selected = alpha; bestRows = rows
                        if let candidate { selectedDense = candidate }
                    }
                } catch {
                    try sampler.fail(trial.id,reason:String(describing:error),cancelled:error is CancellationError)
                    throw error
                }
                // Numerical work has finished and scoped model edits are restored.
                // A journal callback failure must not re-fail a completed trial.
                if let completion { try onTrial?(completion) }
            }
            // Only after selection is fixed are any candidate audit scores collected.
            control.strength = Float(selected)
            var runtimeValidation = [NativeRecord](), runtimeAudit = [NativeRecord](), runtimeLogits = [[Double]]()
            try withProjection(context.model,path:projection,intervention:control) {
                runtimeValidation = try scoring.records(scoring.validationIndices,control:control)
                runtimeAudit = try scoring.records(scoring.auditIndices,control:control)
                runtimeLogits = try scoring.allLogits(control:control)
            }
            var finalValidation = runtimeValidation, finalAudit = runtimeAudit
            if execution == .bakedWeights {
                guard let dense = selectedDense else { throw KodaError.invalid("Selected dense candidate missing") }
                try withReplacement(context.model,path:projection,replacement:dense) {
                    finalValidation = try scoring.records(scoring.validationIndices)
                    finalAudit = try scoring.records(scoring.auditIndices)
                }
            }
            try require(recordedMetricError(actual:finalValidation,recorded:bestRows) <= 1e-4,"Selected candidate changed since search")
            var restorationError = try maximumLogitError(scoring.allLogits(),baseline)
            try require(restorationError < 1e-4,"Restored model differs from baseline")
            var patch: NativePatch?, selectedExportMetricError: Double?
            if let destination = exportPatchTo {
                guard let editor else { throw KodaError.invalid("Dense patch export unavailable") }
                // Baked search exports the very arrays evaluated for the winning trial.
                let dense = execution == .bakedWeights ? selectedDense! : try editor.candidate(strength:selected)
                var tensors = [projection+".weight":dense.weight]
                if let bias = dense.bias { tensors[projection+".bias"] = bias }
                try save(arrays:tensors,metadata:["koda.schema":"dense-output-projection-patch-1","koda.projection":projection],url:destination)
                let reopened = try loadArrays(url:destination)
                try require(Set(reopened.keys) == Set(tensors.keys),"Patch tensor names changed on round-trip")
                for (name,tensor) in tensors {
                    try require(reopened[name]?.shape == tensor.shape && reopened[name]?.dtype == tensor.dtype,"Patch tensor descriptor changed")
                    try require(reopened[name]!.asArray(Float.self) == tensor.asArray(Float.self),"Patch tensor values changed")
                }
                let baked = Linear(weight:reopened[projection+".weight"]!,bias:reopened[projection+".bias"])
                var bakedValidation = [NativeRecord](), bakedAudit = [NativeRecord](), bakedLogits = [[Double]]()
                try withReplacement(context.model,path:projection,replacement:baked) {
                    bakedValidation = try scoring.records(scoring.validationIndices)
                    bakedAudit = try scoring.records(scoring.auditIndices)
                    bakedLogits = try scoring.allLogits()
                }
                if execution == .bakedWeights {
                    let error = try max(recordedMetricError(actual:bakedValidation,recorded:finalValidation),recordedMetricError(actual:bakedAudit,recorded:finalAudit))
                    try require(error <= 1e-4,"Exported artifact differs from the selected candidate")
                    selectedExportMetricError = error
                }
                let drift = try maximumLogitError(runtimeLogits,bakedLogits)
                restorationError = try max(restorationError,maximumLogitError(scoring.allLogits(),baseline))
                try require(restorationError < 1e-4,"Baseline changed after export validation")
                patch = NativePatch(file:destination.lastPathComponent,acceptance:try AcceptanceDecision.evaluate(validation:qualityRows(bakedValidation),audit:qualityRows(bakedAudit),runtimeDrift:drift,policy:configuration.acceptance),sha256:sha256(try Data(contentsOf:destination)),parameterNames:tensors.keys.sorted(),weightShape:dense.weight.shape,runtimeVersusBakedMaxLogitError:drift,runtimeEquivalenceAbsoluteTolerance:configuration.acceptance.runtimeAbsoluteTolerance,runtimeEquivalentWithinTolerance:drift <= configuration.acceptance.runtimeAbsoluteTolerance,bakedValidation:bakedValidation,bakedAudit:bakedAudit)
            }
            var usage = rusage(); getrusage(RUSAGE_SELF, &usage)
            return NativeReport(schemaVersion:4,configuration:configuration,configurationSHA256:sha256(try JSONArtifact.encode(configuration)),modelDirectory:directory.path,artifactSHA256:artifactHashes,mlxRevision:"7ede4fd6d05f63305c1c0ebf4f8c1909a637c574",mlxLMRevision:"4ab267996c83a1ae60789850cddfe646043cc36d",tokenizerRevision:"bd29696aa427a913812c7ef5cb03874633b04bfa",projection:projection,interventionScope:"Selected linear projection OUTPUT CONTRIBUTION, all evaluated context tokens; extraction captures the final unpadded prompt token. Not full residual-stream ablation.",direction:direction,extractionPositiveTokens:positive,extractionNegativeTokens:negative,validationSamples:validation,auditSamples:audit,strength:selected,seed:seed,sampler:sampler,objectiveDefinition:"\(execution.rawValue): validation \(configuration.resolvedScoringMode.rawValue) equal-case token-mean NLL + \(configuration.divergenceWeight) * mean KL(original || candidate), nats; raw text, fresh nil cache",baselineObjective:baselineObjective,selectedObjective:objective(finalValidation),searchExecution:execution,candidateTrials:candidateTrials,runtimeValidation:runtimeValidation,runtimeAudit:runtimeAudit,selectedExportMetricError:selectedExportMetricError,validationCorpus:try continuationCorpus(finalValidation),auditCorpus:try continuationCorpus(finalAudit),validation:finalValidation,audit:finalAudit,unmodifiedWrapperMaxLogitError:wrapperError,restorationMaxLogitError:restorationError,elapsedSeconds:Date().timeIntervalSince(started),peakMLXBytes:Memory.peakMemory,peakProcessResidentBytes:UInt64(max(0,usage.ru_maxrss)),implementationVersion:"koda-prototype-4",environment:ProcessInfo.processInfo.operatingSystemVersionString,patch:patch)
        }
    }
}
