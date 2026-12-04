import Foundation
import Koda
import MLX
import MLXLLM
import MLXLMCommon

public struct NativeChoiceScore: Codable, Sendable {
    public let label: String
    public let scores: ContinuationScores
}
public struct NativeQuestionResult: Codable, Sendable {
    public let id: String
    public let sourceIndex: Int
    public let split: String
    public let prefixTokenIDs: [Int]
    public let choices: [NativeChoiceScore]
    public let selectedLabel: String
    public let expectedLabel: String
    public var correct: Bool { selectedLabel == expectedLabel }
}
public struct NativeBenchmarkSplit: Codable, Sendable {
    public let split: String
    public let count: Int
    public let correct: Int
    public let accuracy: Double
    public let accuracyInterval: ConfidenceInterval
}
public struct NativeMultipleChoiceEvaluation: Codable, Sendable {
    public let schemaVersion: Int
    public let benchmark: MultipleChoiceBenchmark
    public let benchmarkSHA256: String
    public let modelArtifacts: [String:String]
    public let producer: String
    public let maximumPrefixTokens: Int
    public let results: [NativeQuestionResult]
    public let summaries: [NativeBenchmarkSplit]
    public let elapsedSeconds: Double
    public let semantics: String
    public func writeNew(to url: URL) throws {
        try validate(); try require(JSONArtifact.encode(self).count <= 80*1024*1024,"Multiple-choice report exceeds 80 MiB"); try JSONArtifact.writeNew(self,to:url)
    }
    public static func load(from url: URL) throws -> Self {
        let report = try JSONDecoder().decode(Self.self,from:JSONArtifact.readData(from:url,maximumBytes:80*1024*1024)); try report.validate(); return report
    }
    public func validate() throws {
        try benchmark.validate()
        try require(schemaVersion == 1 && benchmarkSHA256 == sha256(JSONArtifact.encode(benchmark)) && results.map(\.id) == benchmark.questions.map { $0.question.id },"Multiple-choice benchmark identity/order mismatch")
        try require((1...512).contains(maximumPrefixTokens) && ["koda-arc-label-completion-1;mlx-centered-float32-1;\(activationProducer)","koda-arc-label-completion-2;mlx-centered-float32-batched-1;\(activationProducer)"].contains(producer) && !modelArtifacts.isEmpty && modelArtifacts.values.allSatisfy { $0.utf8.count == 64 } && elapsedSeconds.isFinite && elapsedSeconds >= 0 && summaries.map(\.split) == ["validation","test"],"Invalid multiple-choice execution metadata")
        for (result,row) in zip(results,benchmark.questions) {
            try require(result.sourceIndex == row.sourceIndex && result.split == row.split && result.choices.map(\.label) == row.question.choices.label && result.expectedLabel == row.question.answerKey,"Multiple-choice source/labels mismatch")
            try require(!result.prefixTokenIDs.isEmpty && result.prefixTokenIDs.count <= maximumPrefixTokens && result.prefixTokenIDs.allSatisfy { $0 >= 0 },"Invalid benchmark prefix tokens")
            for choice in result.choices { try choice.scores.validate(); try require(choice.scores.tokenCount <= 8 && choice.scores.tokens.allSatisfy { $0.baselineNLL == $0.candidateNLL && $0.forwardKL == 0 },"Read-only benchmark contains edits") }
            let selected = result.choices.enumerated().min { a,b in a.element.scores.candidateTotalNLL == b.element.scores.candidateTotalNLL ? a.offset < b.offset : a.element.scores.candidateTotalNLL < b.element.scores.candidateTotalNLL }!.element.label
            try require(result.selectedLabel == selected,"Incorrect restricted-choice selection")
        }
        for summary in summaries {
            let rows = results.filter { $0.split == summary.split }, correct = rows.filter(\.correct).count
            try require(summary.count == rows.count && summary.correct == correct && summary.accuracy == Double(correct)/Double(rows.count) && summary.accuracyInterval == Uncertainty.wilson95(successes:correct,total:rows.count),"Multiple-choice summary mismatch")
        }
    }
}
extension NativeExperiment {
    public static func evaluateMultipleChoice(directory: URL, benchmark: MultipleChoiceBenchmark, maximumPrefixTokens: Int = 512) async throws -> NativeMultipleChoiceEvaluation {
        try benchmark.validate(); try require((1...512).contains(maximumPrefixTokens),"Multiple-choice prefix bound outside 1...512")
        let directory = try localModelDirectory(directory), hashes = try localArtifactHashes(directory), started = Date()
        let container = try await LLMModelFactory.shared.loadContainer(from:directory,using:LocalTokenizerLoader())
        let results = try await container.perform { context in
            let vocabulary = try activationVocabulary(context)
            return try benchmark.questions.map { row in
                try Task.checkCancellation()
                let question = row.question, prefix = context.tokenizer.encode(text:question.prompt,addSpecialTokens:true)
                try validateActivationTokens(prefix,vocabulary:vocabulary)
                let plans = try question.choices.label.map { label in
                    let full = context.tokenizer.encode(text:question.prompt+" "+label,addSpecialTokens:true)
                    try validateActivationTokens(full,vocabulary:vocabulary)
                    return try TeacherForcingPlan(prefix:prefix,full:full,mode:.fullContinuation,maximumPrefix:maximumPrefixTokens,maximumContinuation:8)
                }
                var firstLogits: MLXArray?
                let choices = try zip(question.choices.label,plans).map { label,plan -> NativeChoiceScore in
                    let logits: MLXArray
                    if plan.inputIDs == prefix, let firstLogits { logits = firstLogits }
                    else {
                        logits = context.model(LMInput.Text(tokens:MLXArray(plan.inputIDs).expandedDimensions(axis:0)),cache:nil,state:nil).logits
                        try require(logits.nbytes <= 256*1024*1024,"Multiple-choice forward exceeds 256 MiB"); eval(logits)
                        if plan.inputIDs == prefix { firstLogits = logits }
                    }
                    return NativeChoiceScore(label:label,scores:try scoreLikelihoodRows(logits,plan:plan))
                }
                let selected = choices.enumerated().min { a,b in a.element.scores.candidateTotalNLL == b.element.scores.candidateTotalNLL ? a.offset < b.offset : a.element.scores.candidateTotalNLL < b.element.scores.candidateTotalNLL }!.element.label
                return NativeQuestionResult(id:question.id,sourceIndex:row.sourceIndex,split:row.split,prefixTokenIDs:prefix,choices:choices,selectedLabel:selected,expectedLabel:question.answerKey)
            }
        }
        let summaries = try ["validation","test"].map { split in
            let rows = results.filter { $0.split == split }, correct = rows.filter(\.correct).count
            return NativeBenchmarkSplit(split:split,count:rows.count,correct:correct,accuracy:Double(correct)/Double(rows.count),accuracyInterval:try Uncertainty.wilson95(successes:correct,total:rows.count))
        }
        let report = NativeMultipleChoiceEvaluation(schemaVersion:1,benchmark:benchmark,benchmarkSHA256:sha256(try JSONArtifact.encode(benchmark)),modelArtifacts:hashes,producer:"koda-arc-label-completion-2;mlx-centered-float32-batched-1;\(activationProducer)",maximumPrefixTokens:maximumPrefixTokens,results:results,summaries:summaries,elapsedSeconds:Date().timeIntervalSince(started),semantics:"Raw zero-shot Question/Options/Answer prompt, supplied labels preserved. Choose lowest TOTAL continuation NLL among supplied labels; declared choice order breaks ties. Full label teacher forcing, no length normalization, calibration or truncation. Single-token label choices share the same prompt logits; multi-token labels execute their complete own plan. Float32 MLX likelihood reduction. Wilson 95% intervals over questions. Validation/test scored separately with frozen prompt/selection; no tuning in this command. Fixed subset, not full ARC accuracy; training contamination unassessed.")
        try report.validate(); try require(localArtifactHashes(directory) == hashes,"Model changed during benchmark")
        return report
    }
}
