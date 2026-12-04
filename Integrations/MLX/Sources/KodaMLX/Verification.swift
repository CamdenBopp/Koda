import Foundation
import Koda
import MLX
import MLXNN
import MLXLLM

public struct PatchVerification: Codable, Sendable {
    public let schemaVersion: Int
    public let baseIdentityMatches: Bool
    public let patchSHA256: String
    public let configurationSHA256: String
    public let scoresMatchRecorded: Bool
    public let maximumRecordedMetricError: Double
    public let restorationMaxLogitError: Double
    public let acceptance: AcceptanceDecision
    public let validation: [NativeRecord]
    public let audit: [NativeRecord]
}

func validatePatchIdentity(report: NativeReport, currentArtifacts: [String:String], patchBytes: Data) throws {
    try require([2,3,4].contains(report.schemaVersion), "Patch verification requires report schema 2, 3 or 4; rerun legacy experiments")
    try report.configuration.validate()
    try require(report.configurationSHA256 == sha256(JSONArtifact.encode(report.configuration)), "Configuration fingerprint mismatch")
    try require(!report.artifactSHA256.isEmpty && report.artifactSHA256.filter { $0.key != "pinned-tree.json" } == currentArtifacts.filter { $0.key != "pinned-tree.json" }, "Base model/tokenizer artifacts differ from recorded hashes")
    try require(report.mlxRevision == "7ede4fd6d05f63305c1c0ebf4f8c1909a637c574" && report.mlxLMRevision == "4ab267996c83a1ae60789850cddfe646043cc36d" && report.tokenizerRevision == "bd29696aa427a913812c7ef5cb03874633b04bfa", "Dependency versions differ; cross-version verification is unsupported")
    guard let patch = report.patch else { throw KodaError.invalid("Run has no persistent patch") }
    try require(patch.file == "parameter-edits.safetensors", "Unsupported patch filename")
    try require(sha256(patchBytes) == patch.sha256, "Patch SHA-256 mismatch")
    try require(report.strength.isFinite && report.strength >= 0 && report.strength < report.configuration.maximumStrength, "Invalid recorded strength")
    try require(!report.direction.isEmpty && report.direction.allSatisfy(\.isFinite), "Invalid recorded direction")
    try require(abs(Numerics.dot(report.direction,report.direction)-1) < 1e-6, "Recorded direction is not a unit vector")
    try require(report.validationSamples == report.configuration.dataset.validation && report.auditSamples == report.configuration.dataset.audit, "Report dataset metadata disagrees with configuration")
    _ = try Numerics.unit(report.direction)
    if report.schemaVersion >= 3 { try validateSearchJournal(report) }
    if report.schemaVersion < 4 {
        try require(report.configuration.resolvedScoringMode == .firstToken,"Legacy reports cannot declare full-continuation scoring")
    } else {
        let records = report.validation + report.audit + (report.runtimeValidation ?? []) + (report.runtimeAudit ?? []) + patch.bakedValidation + patch.bakedAudit
        for row in records { try validateScoringRecord(row,mode:report.configuration.resolvedScoringMode) }
        try require(report.validationCorpus == continuationCorpus(report.validation) && report.auditCorpus == continuationCorpus(report.audit),"Corpus summary disagrees with token-level evidence")
    }
}

/// Validate a published search without loading a model. Audit measurements play no role.
func validateSearchJournal(_ report: NativeReport) throws {
    guard report.searchExecution == report.configuration.resolvedCandidateExecution,
          let candidates = report.candidateTrials, !candidates.isEmpty else {
        throw KodaError.invalid("Missing/inconsistent candidate execution journal")
    }
    let saved = try Sampler.restore(from:JSONArtifact.encode(report.sampler))
    try require(saved.domain == .continuous(lower:0,upper:report.configuration.maximumStrength) && candidates.count == saved.trials.count,"Search domain/trial count mismatch")
    var replay = try Sampler(domain:saved.domain,seed:report.seed,startup:saved.startup,candidates:saved.candidates,goodFraction:saved.goodFraction)
    var best = report.baselineObjective, strength = 0.0
    try require(best.isFinite,"Invalid baseline objective")
    let limits: [String:Double] = ["validation.sampleDeficit":0,"validation.meanKL":report.configuration.acceptance.maximumMeanKL,"validation.meanNLLRegression":report.configuration.acceptance.maximumMeanNLLRegression,"validation.accuracyDrop":report.configuration.acceptance.maximumAccuracyDrop]
    for (record, trial) in zip(candidates,saved.trials) {
        let asked = try replay.ask()
        try require(asked.id == trial.id && asked.value == trial.value && trial.status == .complete,"Sampler suggestions cannot be replayed")
        guard case .number(let alpha) = trial.value, let objective = trial.objective else { throw KodaError.invalid("Invalid completed candidate") }
        try require(record.id == trial.id && record.strength == alpha && record.objective == objective,"Candidate journal disagrees with sampler")
        try require(Set(record.validationChecks.map(\.name)) == Set(limits.keys) && record.validationChecks.count == limits.count,"Candidate validation checks incomplete")
        for check in record.validationChecks {
            try require(check.observed.isFinite && check.maximumAllowed == limits[check.name],"Candidate validation thresholds changed")
        }
        try require(record.validationEligible == record.validationChecks.allSatisfy(\.passed),"Candidate eligibility inconsistent")
        try replay.finish(trial.id,objective:objective)
        if record.validationEligible && objective < best { best = objective; strength = alpha }
    }
    try require(JSONArtifact.encode(replay) == JSONArtifact.encode(saved),"Final sampler state cannot be reproduced")
    try require(strength == report.strength && abs(best-report.selectedObjective) <= 1e-4,"Selected strength/objective disagrees with search journal")
}

func recordedMetricError(actual: [NativeRecord], recorded: [NativeRecord]) throws -> Double {
    try require(actual.count == recorded.count && !actual.isEmpty, "Recorded sample count mismatch")
    var maximum = 0.0
    for (a,b) in zip(actual,recorded) {
        try validateScoringRecord(a); try validateScoringRecord(b)
        try require(a.id == b.id && a.prefixTokens == b.prefixTokens && a.expectedNextToken == b.expectedNextToken, "Recorded sample/token identity mismatch")
        let left = [a.baselineNLL,a.candidateNLL,a.forwardKL]
        let right = [b.baselineNLL,b.candidateNLL,b.forwardKL]
        try require((left+right).allSatisfy { $0.isFinite && $0 >= 0 }, "Invalid recorded metric")
        maximum = max(maximum,zip(left,right).map { abs($0-$1) }.max()!)
        if a.baselineTopToken != b.baselineTopToken || a.candidateTopToken != b.candidateTopToken { return .infinity }
        try require((a.continuation == nil) == (b.continuation == nil),"Recorded scoring modes differ")
        if let x = a.continuation, let y = b.continuation {
            try require(x.tokens.map(\.targetID) == y.tokens.map(\.targetID),"Recorded continuation tokens differ")
            for (x,y) in zip(x.tokens,y.tokens) {
                maximum = max(maximum,abs(x.baselineNLL-y.baselineNLL),abs(x.candidateNLL-y.candidateNLL),abs(x.forwardKL-y.forwardKL))
                if x.baselineTopToken != y.baselineTopToken || x.candidateTopToken != y.candidateTopToken { return .infinity }
            }
        }
    }
    return maximum
}

extension NativeExperiment {
    /// Applies a trusted local saved patch only inside exclusive model access; leaves base files untouched.
    public static func verify(directory: URL, runDirectory: URL) async throws -> PatchVerification {
        let directory = try localModelDirectory(directory)
        let reportURL = runDirectory.appendingPathComponent("report.json")
        let data = try Data(contentsOf:reportURL)
        try require(data.count <= 32 * 1024 * 1024, "Report exceeds 32 MiB")
        let report = try JSONDecoder().decode(NativeReport.self,from:data)
        // Use a fixed contained filename, never an unchecked path from a manifest.
        let patchBytes = try Data(contentsOf:runDirectory.appendingPathComponent("parameter-edits.safetensors"),options:.mappedIfSafe)
        let hashes = try localArtifactHashes(directory)
        try validatePatchIdentity(report:report,currentArtifacts:hashes,patchBytes:patchBytes)
        let patch = report.patch!
        let container = try await LLMModelFactory.shared.loadContainer(from:directory,using:LocalTokenizerLoader())
        return try await container.perform { context in
            let tensors = try loadArrays(data:patchBytes)
            guard let layer = context.model.namedModules().first(where: { $0.0 == report.projection })?.1 as? Linear,
                  !(layer is QuantizedLinear) else { throw KodaError.invalid("Patch requires a dense Linear at the recorded path") }
            let weightName = report.projection+".weight", biasName = report.projection+".bias"
            var expectedNames: Set<String> = [weightName]
            if layer.bias != nil { expectedNames.insert(biasName) }
            try require(Set(tensors.keys) == expectedNames && Set(patch.parameterNames) == expectedNames, "Unexpected/missing patch tensors")
            guard let weight = tensors[weightName] else { throw KodaError.invalid("Patch weight missing") }
            try require(weight.shape == layer.weight.shape && weight.shape == patch.weightShape && weight.dtype == layer.weight.dtype, "Patch weight descriptor mismatch")
            if let bias = layer.bias {
                try require(tensors[biasName]?.shape == bias.shape && tensors[biasName]?.dtype == bias.dtype, "Patch bias descriptor mismatch")
            }
            for tensor in tensors.values { try require(tensor.asArray(Float.self).allSatisfy(\.isFinite), "Nonfinite patch tensor") }
            let scoring = try NativeScoring(context:context,configuration:report.configuration)
            try require(scoring.positive == report.extractionPositiveTokens && scoring.negative == report.extractionNegativeTokens, "Extraction token identity mismatch")
            let replacement = Linear(weight:weight,bias:tensors[biasName])
            var validation = [NativeRecord](), audit = [NativeRecord](), bakedLogits = [[Double]]()
            try withReplacement(context.model,path:report.projection,replacement:replacement) {
                validation = try scoring.records(scoring.validationIndices)
                audit = try scoring.records(scoring.auditIndices)
                bakedLogits = try scoring.allLogits()
            }
            let control = Intervention()
            control.direction = MLXArray(report.direction.map(Float.init)); control.strength = Float(report.strength)
            var runtimeLogits = [[Double]]()
            try withProjection(context.model,path:report.projection,intervention:control) { runtimeLogits = try scoring.allLogits(control:control) }
            let drift = try maximumLogitError(bakedLogits,runtimeLogits)
            let restored = try maximumLogitError(scoring.allLogits(),scoring.baseline)
            try require(restored <= 1e-4, "Baseline changed during verification")
            let error = try max(recordedMetricError(actual:validation,recorded:patch.bakedValidation),recordedMetricError(actual:audit,recorded:patch.bakedAudit))
            if report.schemaVersion >= 3 && report.searchExecution == .bakedWeights {
                try require(recordedMetricError(actual:validation,recorded:report.validation) <= 1e-4 && recordedMetricError(actual:audit,recorded:report.audit) <= 1e-4,"Saved patch differs from selected baked candidate")
                try require(abs(nativeObjective(validation,weight:report.configuration.divergenceWeight)-report.selectedObjective) <= 1e-4,"Saved patch objective differs from selected search objective")
            }
            // Infinity signals changed categorical predictions; serialize a finite diagnostic instead.
            let decision = try AcceptanceDecision.evaluate(validation:qualityRows(validation),audit:qualityRows(audit),runtimeDrift:drift,policy:report.configuration.acceptance)
            return PatchVerification(schemaVersion:1,baseIdentityMatches:true,patchSHA256:patch.sha256,configurationSHA256:report.configurationSHA256,scoresMatchRecorded:error <= 1e-4,maximumRecordedMetricError:error.isFinite ? error : Double.greatestFiniteMagnitude,restorationMaxLogitError:restored,acceptance:decision,validation:validation,audit:audit)
        }
    }
}
