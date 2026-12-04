import Foundation
import Testing
import Koda

private func stagingRoot() throws -> URL {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent("koda-staging-tests-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at:url,withIntermediateDirectories:false); return url
}
@Test func stagingOwnerIsProtectedAndPublicationContainsNoLease() throws {
    let root = try stagingRoot(); defer { try? FileManager.default.removeItem(at:root) }
    let output = root.appendingPathComponent("finished")
    let stage = try StagingDirectory(destination:output,kind:"fixture"); defer { stage.cleanup() }
    try Data([1,2,3]).write(to:stage.url.appendingPathComponent("payload"))
    let entries = try StagingRecovery.list(in:root)
    #expect(entries.count == 1 && entries[0].status == .active && entries[0].lease?.kind == "fixture")
    #expect(throws: KodaError.self) { try StagingRecovery.recover(in:root,identifier:stage.identifier,to:root.appendingPathComponent("stolen")) }
    #expect(try Data(contentsOf:stage.url.appendingPathComponent("payload")) == Data([1,2,3]))
    try stage.publish()
    #expect(try FileManager.default.contentsOfDirectory(atPath:output.path) == ["payload"])
    #expect(try StagingRecovery.list(in:root).isEmpty)
    #expect(throws: KodaError.self) { try stage.publish() }
}
private func abandonedStage(_ root: URL, symlink: Bool = false) throws -> String {
    let id = ".koda-stage-\(UUID().uuidString)"
    let lease: [String:Any] = ["schemaVersion":1,"identifier":id,"kind":"fixture-crash","destination":root.appendingPathComponent("intended").path,"processID":12345,"createdAtUnix":Date().timeIntervalSince1970]
    try JSONSerialization.data(withJSONObject:lease).write(to:root.appendingPathComponent(id+".lease"))
    if symlink {
        try FileManager.default.createSymbolicLink(at:root.appendingPathComponent(id),withDestinationURL:root.appendingPathComponent("unrelated"))
    } else {
        try FileManager.default.createDirectory(at:root.appendingPathComponent(id),withIntermediateDirectories:false)
        try Data([42]).write(to:root.appendingPathComponent(id).appendingPathComponent("partial"))
    }
    return id
}
@Test func abandonedRecoveryPreservesBytesAndRefusesUnsafeTargets() throws {
    let root = try stagingRoot(); defer { try? FileManager.default.removeItem(at:root) }
    let id = try abandonedStage(root)
    #expect(try StagingRecovery.list(in:root)[0].status == .abandoned)
    let outside = root.deletingLastPathComponent().appendingPathComponent("outside-\(UUID().uuidString)")
    #expect(throws: KodaError.self) { try StagingRecovery.recover(in:root,identifier:id,to:outside) }
    let existing = root.appendingPathComponent("existing")
    try FileManager.default.createDirectory(at:existing,withIntermediateDirectories:false)
    try Data([88]).write(to:existing.appendingPathComponent("keep"))
    #expect(throws: KodaError.self) { try StagingRecovery.recover(in:root,identifier:id,to:existing) }
    #expect(try Data(contentsOf:existing.appendingPathComponent("keep")) == Data([88]))
    #expect(throws: KodaError.self) { try StagingRecovery.recover(in:root,identifier:"../bad",to:root.appendingPathComponent("recovered")) }
    let output = root.appendingPathComponent("recovered")
    let receipt = try StagingRecovery.recover(in:root,identifier:id,to:output)
    #expect(receipt.identifier == id)
    #expect(try Data(contentsOf:output.appendingPathComponent("partial")) == Data([42]))
    #expect(try FileManager.default.contentsOfDirectory(atPath:output.path).contains { $0.hasPrefix(".koda-recovery-") })
    #expect(try StagingRecovery.list(in:root).isEmpty)
}
@Test func recoveryNeverFollowsStageOrLeaseSymlinksAndIgnoresOtherFiles() throws {
    let root = try stagingRoot(); defer { try? FileManager.default.removeItem(at:root) }
    let unrelated = root.appendingPathComponent("unrelated")
    try FileManager.default.createDirectory(at:unrelated,withIntermediateDirectories:false)
    try Data([99]).write(to:unrelated.appendingPathComponent("keep"))
    let id = try abandonedStage(root,symlink:true)
    #expect(try StagingRecovery.list(in:root)[0].status == .invalid)
    #expect(throws: KodaError.self) { try StagingRecovery.recover(in:root,identifier:id,to:root.appendingPathComponent("recovered")) }
    let linked = ".koda-stage-\(UUID().uuidString)"
    try FileManager.default.createSymbolicLink(at:root.appendingPathComponent(linked+".lease"),withDestinationURL:unrelated.appendingPathComponent("keep"))
    try Data([1]).write(to:root.appendingPathComponent(".koda-stage-not-a-uuid.lease"))
    #expect(try StagingRecovery.list(in:root).count == 2)
    #expect(try Data(contentsOf:unrelated.appendingPathComponent("keep")) == Data([99]))
}
@Test func cancelledStagePublicationCleansPrivateWork() async throws {
    let root = try stagingRoot(); defer { try? FileManager.default.removeItem(at:root) }
    let task = Task {
        let stage = try StagingDirectory(destination:root.appendingPathComponent("out"),kind:"cancel")
        defer { stage.cleanup() }
        withUnsafeCurrentTask { $0?.cancel() }
        try stage.publish()
    }
    do { try await task.value; Issue.record("Cancelled stage published") } catch is CancellationError { }
    #expect(try FileManager.default.contentsOfDirectory(atPath:root.path).isEmpty)
}
