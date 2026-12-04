import Foundation
import KodaCore

public struct MultipleChoiceQuestion: Codable, Equatable, Sendable {
    public struct Choices: Codable, Equatable, Sendable {
        public let text: [String]
        public let label: [String]
        public init(text: [String], label: [String]) { self.text = text; self.label = label }
    }
    public let id: String
    public let question: String
    public let choices: Choices
    public let answerKey: String
    public init(id: String, question: String, choices: Choices, answerKey: String) { self.id = id; self.question = question; self.choices = choices; self.answerKey = answerKey }
    public func validate() throws {
        try require(!id.isEmpty && id.utf8.count <= 128 && !question.isEmpty && question.utf8.count <= 8192 && (2...8).contains(choices.label.count) && choices.text.count == choices.label.count && Set(choices.label).count == choices.label.count && choices.label.contains(answerKey),"Invalid multiple-choice question")
        try require(choices.label.allSatisfy { !$0.isEmpty && $0.utf8.count <= 16 && !$0.contains("\n") } && choices.text.allSatisfy { !$0.isEmpty && $0.utf8.count <= 8192 },"Invalid multiple-choice labels/text")
    }
    public var prompt: String {
        "Question: "+question+"\nOptions:\n"+zip(choices.label,choices.text).map { $0+". "+$1 }.joined(separator:"\n")+"\nAnswer:"
    }
}
public struct BenchmarkQuestion: Codable, Equatable, Sendable {
    public let sourceIndex: Int
    public let split: String
    public let question: MultipleChoiceQuestion
    public init(sourceIndex: Int, split: String, question: MultipleChoiceQuestion) { self.sourceIndex = sourceIndex; self.split = split; self.question = question }
}
public struct MultipleChoiceBenchmark: Codable, Equatable, Sendable {
    public let schemaVersion: Int
    public let id: String
    public let version: String
    public let sourceRepository: String
    public let sourceRevision: String
    public let sourceSHA256: [String:String]
    public let license: String
    public let selectionRule: String
    public let promptVersion: String
    public let questions: [BenchmarkQuestion]
    public func validate() throws {
        try require(schemaVersion == 1 && !id.isEmpty && !version.isEmpty && sourceRevision.utf8.count == 40 && !sourceSHA256.isEmpty && sourceSHA256.values.allSatisfy { $0.utf8.count == 64 } && !license.isEmpty && !selectionRule.isEmpty && promptVersion == "koda-arc-label-completion-1","Invalid multiple-choice benchmark provenance")
        try require((2...2048).contains(questions.count) && Set(questions.map { $0.question.id }).count == questions.count && questions.contains { $0.split == "validation" } && questions.contains { $0.split == "test" },"Benchmark requires unique declared validation/test records")
        var indices = Set<String>(), text = Set<String>()
        for row in questions {
            try row.question.validate()
            try require(["validation","test"].contains(row.split) && row.sourceIndex >= 0 && indices.insert(row.split+"/"+String(row.sourceIndex)).inserted && text.insert(row.question.question).inserted,"Duplicate benchmark index or question text")
        }
    }
    public static func load(from url: URL) throws -> Self {
        let result = try JSONDecoder().decode(Self.self,from:JSONArtifact.readData(from:url,maximumBytes:8*1024*1024)); try result.validate(); return result
    }
}
