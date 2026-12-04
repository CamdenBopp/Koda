import Foundation
import KodaCore

public struct EvaluationCase: Codable, Equatable, Sendable {
    public let id: String
    public let prefix: String
    public let continuation: String
    public init(id: String, prefix: String, continuation: String) {
        self.id = id; self.prefix = prefix; self.continuation = continuation
    }
    public func validate() throws {
        try require(!id.isEmpty && id.utf8.count <= 256,"Invalid evaluation ID")
        try require(!prefix.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty && prefix.utf8.count <= 16384,"Invalid evaluation prefix")
        try require(!continuation.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty && continuation.utf8.count <= 16384,"Invalid evaluation continuation")
    }
}
