import Foundation
import Koda
import MLX
import MLXLMCommon

func localModelDirectory(_ directory: URL) throws -> URL {
    try require(directory.isFileURL,"Model directory must be a file URL")
    let resolved = directory.standardizedFileURL.resolvingSymlinksInPath()
    var isDirectory: ObjCBool = false
    try require(FileManager.default.fileExists(atPath:resolved.path,isDirectory:&isDirectory) && isDirectory.boolValue,"Model directory does not exist or is not a directory")
    return resolved
}
func localArtifactHashes(_ directory: URL) throws -> [String:String] {
    let directory = try localModelDirectory(directory)
    let files = try FileManager.default.contentsOfDirectory(at:directory,includingPropertiesForKeys:nil)
        .filter { ["json","safetensors"].contains($0.pathExtension) && $0.lastPathComponent != "pinned-tree.json" }
    try require(files.contains { $0.lastPathComponent == "config.json" } && files.contains { $0.pathExtension == "safetensors" }, "Missing model config or weights")
    var hashes = [String:String]()
    for file in files { hashes[file.lastPathComponent] = try ArtifactHash.file(file) }
    return hashes
}

func maximumLogitError(_ a: [[Double]], _ b: [[Double]]) throws -> Double {
    try require(a.count == b.count && zip(a,b).allSatisfy { $0.count == $1.count }, "Logit comparison shape mismatch")
    try require((a+b).allSatisfy { $0.allSatisfy(\.isFinite) }, "Nonfinite logits")
    return zip(a,b).flatMap { zip($0,$1).map { abs($0-$1) } }.max() ?? 0
}

func selectedLogitRows(_ output: MLXArray, inputLength: Int, positions: [Int]) throws -> [[Double]] {
    try require(output.ndim == 3 && output.shape[0] == 1 && output.shape[1] == inputLength && output.shape[2] > 0,"Unexpected teacher-forcing logit shape")
    try require(!positions.isEmpty && positions.allSatisfy { $0 >= 0 && $0 < inputLength },"Invalid teacher-forcing output position")
    try require(output.nbytes <= 256 * 1024 * 1024,"Single forward logit tensor exceeds 256 MiB")
    return try positions.map { position in
        try Task.checkCancellation()
        let values = output[0,position].asArray(Float.self).map(Double.init)
        try require(values.allSatisfy(\.isFinite),"Nonfinite model logits")
        return values
    }
}

func validateScoringRecord(_ row: NativeRecord, mode: ContinuationScoring? = nil) throws {
    try require(!row.prefixTokens.isEmpty && row.prefixTokens.allSatisfy { $0 >= 0 } && row.expectedNextToken >= 0 && row.baselineTopToken >= 0 && row.candidateTopToken >= 0,"Invalid sample token identity")
    try require([row.baselineNLL,row.candidateNLL,row.forwardKL].allSatisfy { $0.isFinite && $0 >= 0 },"Invalid sample metric")
    if let sequence = row.continuation {
        try require(mode != .firstToken,"Unexpected full-continuation record")
        try sequence.validate()
        let first = sequence.tokens[0]
        try require(first.targetID == row.expectedNextToken && first.baselineTopToken == row.baselineTopToken && first.candidateTopToken == row.candidateTopToken,"First-token identity disagrees with continuation")
        try require(row.baselineNLL == sequence.baselineMeanNLL && row.candidateNLL == sequence.candidateMeanNLL && row.forwardKL == sequence.meanForwardKL,"Case metrics disagree with continuation summary")
    } else { try require(mode != .fullContinuation,"Missing full-continuation evidence") }
}

func qualityRows(_ rows: [NativeRecord]) -> [QualityObservation] {
    rows.map { QualityObservation(baselineNLL:$0.baselineNLL,candidateNLL:$0.candidateNLL,forwardKL:$0.forwardKL,baselineCorrect:$0.baselineGreedyMatch,candidateCorrect:$0.candidateGreedyMatch) }
}
func nativeObjective(_ rows: [NativeRecord], weight: Double) -> Double {
    rows.reduce(0) { $0 + $1.candidateNLL + weight * $1.forwardKL } / Double(rows.count)
}

func baselineCacheBytes(cases: Int, vocabulary: Int, limit: Int = 256 * 1024 * 1024) throws -> Int {
    try require(cases > 0 && vocabulary > 0 && limit > 0,"Invalid baseline cache dimensions")
    let (elements, overflow) = vocabulary.multipliedReportingOverflow(by:cases)
    let (bytes, byteOverflow) = elements.multipliedReportingOverflow(by:3 * MemoryLayout<Double>.stride)
    try require(!overflow && !byteOverflow && bytes <= limit,"Baseline probability cache exceeds budget; reduce dataset size")
    return bytes
}

func continuationCorpus(_ records: [NativeRecord]) throws -> ContinuationCorpus? {
    let cases = records.compactMap(\.continuation)
    if cases.isEmpty { return nil }
    try require(cases.count == records.count,"Mixed continuation scoring modes")
    return try ContinuationCorpus(cases)
}

/// Owned only inside a ModelContainer.perform closure. No MLX objects cross actors.
final class NativeScoring {
    let context: ModelContext
    let settings: ScoringSettings
    let validationCount: Int
    let samples: [EvaluationCase]
    let prefixTokens: [[Int]]
    let plans: [TeacherForcingPlan]
    let positive: [[Int]]
    let negative: [[Int]]
    private(set) var baseline = [[Double]]()
    private var baselineDistributions = [[CategoricalDistribution]]()
    var validationIndices: [Int] { Array(0..<validationCount) }
    var auditIndices: [Int] { Array(validationCount..<samples.count) }

    convenience init(context: ModelContext, configuration: ExperimentConfiguration) throws {
        try configuration.validate()
        try self.init(context:context,samples:configuration.dataset.validation+configuration.dataset.audit,validationCount:configuration.dataset.validation.count,settings:configuration.scoringSettings,extractionPositive:configuration.dataset.extractionPositive,extractionNegative:configuration.dataset.extractionNegative,requireDisjointPrefixes:true)
    }
    init(context: ModelContext, samples: [EvaluationCase], validationCount: Int? = nil, settings: ScoringSettings, extractionPositive: [String] = [], extractionNegative: [String] = [], requireDisjointPrefixes: Bool = false, vocabularySize: Int? = nil) throws {
        try settings.validate()
        try require((1...512).contains(samples.count),"Scorer requires 1...512 cases")
        for sample in samples { try sample.validate() }
        try require(Set(samples.map(\.id)).count == samples.count,"Duplicate evaluation ID")
        let count = validationCount ?? samples.count
        try require((1...samples.count).contains(count),"Invalid validation case count")
        self.context = context; self.settings = settings; self.validationCount = count; self.samples = samples
        func tokenize(_ text: String) throws -> [Int] {
            let ids = context.tokenizer.encode(text:text,addSpecialTokens:true)
            try require(!ids.isEmpty && ids.count <= settings.maximumPrefixTokens && ids.allSatisfy { $0 >= 0 },"Prefix outside configured token bound")
            return ids
        }
        prefixTokens = try samples.map { try tokenize($0.prefix) }
        positive = try extractionPositive.map(tokenize)
        negative = try extractionNegative.map(tokenize)
        let contexts = positive + negative + prefixTokens
        if requireDisjointPrefixes { try require(Set(contexts).count == contexts.count,"Duplicate tokenized prefixes across dataset splits") }
        plans = try zip(samples,prefixTokens).map { sample,prefix in
            try Task.checkCancellation()
            let full = context.tokenizer.encode(text:sample.prefix+sample.continuation,addSpecialTokens:true)
            do {
                return try TeacherForcingPlan(prefix:prefix,full:full,mode:settings.mode,maximumPrefix:settings.maximumPrefixTokens,maximumContinuation:settings.maximumContinuationTokens)
            } catch { throw KodaError.invalid("Case \(sample.id): \(error)") }
        }
        if let vocabularySize {
            try require(vocabularySize > 0 && (contexts + plans.map(\.inputIDs) + plans.map(\.targetIDs)).allSatisfy { $0.allSatisfy { $0 < vocabularySize } },"Token ID exceeds model vocabulary before inference")
        }
        // Discover vocabulary with one bounded prefix. Full-continuation baselines then
        // use the full teacher-forced input shape, never a shorter-context approximation.
        let first = try logits(prefixTokens[0])
        let totalRows = plans.reduce(0) { $0+$1.targetIDs.count }
        _ = try baselineCacheBytes(cases:totalRows,vocabulary:first.count)
        try require((contexts + plans.map(\.inputIDs) + plans.map(\.targetIDs)).allSatisfy { $0.allSatisfy { $0 < first.count } },"Token ID exceeds model vocabulary")
        for (i,plan) in plans.enumerated() {
            let rows: [[Double]]
            if i == 0 && settings.mode == .firstToken { rows = [first] }
            else { rows = try scoreLogits(plan) }
            baseline += rows
            baselineDistributions.append(try rows.map { try CategoricalDistribution(logits:$0) })
        }
    }
    private func positionLogits(_ ids: [Int], positions: [Int], control: Intervention?) throws -> [[Double]] {
        try Task.checkCancellation()
        try require(!ids.isEmpty && !positions.isEmpty && positions.allSatisfy { ids.indices.contains($0) },"Invalid scoring positions")
        control?.resetObservation()
        let input = MLXArray(ids).expandedDimensions(axis:0)
        let output = context.model(LMInput.Text(tokens:input),cache:nil,state:nil).logits
        try control?.checkObservation()
        return try selectedLogitRows(output,inputLength:ids.count,positions:positions)
    }
    func logits(_ ids: [Int], control: Intervention? = nil) throws -> [Double] {
        try positionLogits(ids,positions:[ids.count-1],control:control)[0]
    }
    private func scoreLogits(_ plan: TeacherForcingPlan, control: Intervention? = nil) throws -> [[Double]] {
        try positionLogits(plan.inputIDs,positions:plan.positions,control:control)
    }
    func allLogits(control: Intervention? = nil) throws -> [[Double]] {
        try plans.flatMap { try scoreLogits($0,control:control) }
    }
    func baselineLikelihoods() throws -> [ConditionalLikelihood] {
        try plans.indices.map { i in
            let tokens = try plans[i].targetIDs.indices.map { j in
                try TokenComparison(targetID:plans[i].targetIDs[j],baseline:baselineDistributions[i][j],candidate:baselineDistributions[i][j])
            }
            return try ConditionalLikelihood(prefixTokenIDs:prefixTokens[i],scores:ContinuationScores(tokens:tokens))
        }
    }
    func records(_ indices: [Int], control: Intervention? = nil, useBaseline: Bool = false) throws -> [NativeRecord] {
        try indices.map { i in
            try Task.checkCancellation()
            let base = baselineDistributions[i]
            let candidate = useBaseline ? base : try scoreLogits(plans[i],control:control).map { try CategoricalDistribution(logits:$0) }
            let tokens = try plans[i].targetIDs.indices.map { j in
                try Task.checkCancellation()
                return try TokenComparison(targetID:plans[i].targetIDs[j],baseline:base[j],candidate:candidate[j])
            }
            let scores = try ContinuationScores(tokens:tokens)
            let full = settings.mode == .fullContinuation
            return NativeRecord(id:samples[i].id,prefixTokens:prefixTokens[i],expectedNextToken:tokens[0].targetID,baselineNLL:scores.baselineMeanNLL,candidateNLL:scores.candidateMeanNLL,forwardKL:scores.meanForwardKL,baselineTopToken:tokens[0].baselineTopToken,candidateTopToken:tokens[0].candidateTopToken,continuation:full ? scores : nil)
        }
    }
    func record(index: Int, candidateRows: [[Double]]) throws -> NativeRecord {
        let plan = plans[index], base = baselineDistributions[index]
        try require(candidateRows.count == plan.targetIDs.count,"Invocation candidate score count mismatch")
        let tokens = try plan.targetIDs.indices.map { j in
            try TokenComparison(targetID:plan.targetIDs[j],baseline:base[j],candidate:CategoricalDistribution(logits:candidateRows[j]))
        }
        let scores = try ContinuationScores(tokens:tokens), first = tokens[0]
        return NativeRecord(id:samples[index].id,prefixTokens:prefixTokens[index],expectedNextToken:first.targetID,baselineNLL:scores.baselineMeanNLL,candidateNLL:scores.candidateMeanNLL,forwardKL:scores.meanForwardKL,baselineTopToken:first.baselineTopToken,candidateTopToken:first.candidateTopToken,continuation:settings.mode == .fullContinuation ? scores : nil)
    }
}
