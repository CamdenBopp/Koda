import Foundation
import Testing
import Koda

@Test func newJSONArtifactsPublishCompletelyAndNeverOverwrite() throws {
    let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? FileManager.default.removeItem(at:dir) }
    let file = dir.appendingPathComponent("report.json")
    try JSONArtifact.writeNew(["answer":42],to:file)
    #expect(try Data(contentsOf:file) == JSONArtifact.encode(["answer":42]))
    #expect(throws: KodaError.self) { try JSONArtifact.writeNew(["changed":1],to:file) }
    #expect(try Data(contentsOf:file) == JSONArtifact.encode(["answer":42]))
    #expect(try FileManager.default.contentsOfDirectory(atPath:dir.path) == ["report.json"])
}
@Test func cancelledJSONPublicationHasNoFinalArtifact() async throws {
    let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString).appendingPathComponent("report.json")
    let task = Task {
        withUnsafeCurrentTask { $0?.cancel() }
        try JSONArtifact.writeNew(["answer":42],to:file)
    }
    do { try await task.value; Issue.record("Cancelled JSON was published") }
    catch is CancellationError { }
    #expect(!FileManager.default.fileExists(atPath:file.path))
}
