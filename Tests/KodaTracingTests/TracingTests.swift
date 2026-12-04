import Foundation
import Testing
import KodaCore
import KodaTracing

private let traceInput = TraceTensorMetadata(shape:[1,2,4],dtype:"float32")
private func recorder(_ limits: TraceLimits = TraceLimits()) throws -> TraceRecorder {
    try TraceRecorder(requestedPaths:["left"],modules:[TraceModule(id:0,registeredPaths:["left","right"],kind:.denseLinear,training:false)],limits:limits)
}
@Test func metadataTraceSeparatesModuleCallsAndLogicalOutputs() throws {
    let recording = try recorder()
    try recording.record(moduleID:0,input:traceInput,output:traceInput)
    try recording.record(moduleID:0,input:traceInput,output:TraceTensorMetadata(shape:[1,2,6],dtype:"bfloat16"))
    let trace = try recording.complete(); try trace.validate()
    #expect(trace.events.map(\.occurrence) == [0,1])
    #expect(trace.events.map(\.invocation) == [1,2])
    #expect(trace.invocationCounts == [2] && trace.modules[0].registeredPaths == ["left","right"])
    #expect(trace.events[0].outputValueID != trace.events[1].outputValueID)
    #expect(trace.coverage.values == "not-retained" && trace.coverage.dependencies == "unobserved")
    #expect(throws: KodaError.self) { try recording.record(moduleID:0,input:traceInput,output:traceInput) }
    let empty = try recorder().complete()
    #expect(empty.unreachedModuleIDs == [0] && empty.events.isEmpty && empty.runID != trace.runID)
}
@Test func traceBudgetsFailBeforeAppendingAndCannotComplete() throws {
    let recording = try recorder(TraceLimits(maximumEvents:1))
    try recording.record(moduleID:0,input:traceInput,output:traceInput)
    #expect(throws: KodaError.self) { try recording.record(moduleID:0,input:traceInput,output:traceInput) }
    #expect(throws: KodaError.self) { try recording.complete() }
    let partial = try recording.abort(KodaError.invalid("budget"))
    #expect(partial.outcome == .failed && partial.events.count == 1)
    try partial.validate()
    let bytes = try recorder(TraceLimits(maximumEvents:100,maximumEventBytes:1024))
    var exhausted = false
    for _ in 0..<100 {
        do { try bytes.record(moduleID:0,input:traceInput,output:traceInput) }
        catch { exhausted = true; break }
    }
    #expect(exhausted)
    let limited = try bytes.abort(KodaError.invalid("bytes"))
    #expect(limited.eventBytes <= 1024 && limited.outcome == .failed)
}
@Test func traceArtifactsRejectChangedCoverageIdentitiesAndCounts() throws {
    let recording = try recorder(); try recording.record(moduleID:0,input:traceInput,output:traceInput)
    let trace = try recording.complete()
    let file = FileManager.default.temporaryDirectory.appendingPathComponent("koda-trace-\(UUID().uuidString).json")
    defer { try? FileManager.default.removeItem(at:file) }
    try trace.writeNew(to:file)
    #expect(try MetadataTrace.load(from:file) == trace)
    #expect(throws: KodaError.self) { try trace.writeNew(to:file) }
    for field in ["coverage","invocation","bytes","valueID"] {
        var raw = try JSONSerialization.jsonObject(with:JSONArtifact.encode(trace)) as! [String:Any]
        if field == "coverage" {
            var coverage = raw["coverage"] as! [String:Any]; coverage["dependencies"] = "complete"; raw["coverage"] = coverage
        } else if field == "bytes" { raw["eventBytes"] = 0 }
        else {
            var events = raw["events"] as! [[String:Any]]
            if field == "invocation" { events[0][field] = 2 } else { events[0]["outputValueID"] = "other" }
            raw["events"] = events
        }
        let corrupt = try JSONDecoder().decode(MetadataTrace.self,from:JSONSerialization.data(withJSONObject:raw))
        #expect(throws: KodaError.self) { try corrupt.validate() }
    }
}
@Test func tracingRejectsAmbiguousScopeAndInvalidTensorMetadata() throws {
    #expect(throws: KodaError.self) { try TraceRecorder(requestedPaths:["missing"],modules:[TraceModule(id:0,registeredPaths:["left"],kind:.denseLinear,training:false)]) }
    #expect(throws: KodaError.self) { try TraceRecorder(requestedPaths:["left"],modules:[TraceModule(id:0,registeredPaths:["left"],kind:.denseLinear,training:false),TraceModule(id:1,registeredPaths:["left"],kind:.denseLinear,training:false)]) }
    for invalid in [TraceTensorMetadata(shape:[1,2,Int.max],dtype:"float32"),TraceTensorMetadata(shape:[1,2],dtype:"float32"),TraceTensorMetadata(shape:[2,2,4],dtype:"float32"),TraceTensorMetadata(shape:[1,2,4],dtype:"int32")] {
        let recording = try recorder()
        #expect(throws: KodaError.self) { try recording.record(moduleID:0,input:traceInput,output:invalid) }
        #expect(try recording.abort(KodaError.invalid("bad tensor")).events.isEmpty)
    }
}
@Test func cancelledTraceIsTerminalAndCanBeHandedToAnIndependentDiagnosticOwner() async throws {
    let task = Task {
        let recording = try recorder()
        try recording.record(moduleID:0,input:traceInput,output:traceInput)
        withUnsafeCurrentTask { $0?.cancel() }
        do { try recording.record(moduleID:0,input:traceInput,output:traceInput); throw KodaError.invalid("Cancellation missed") }
        catch is CancellationError { return try recording.abort(CancellationError()) }
    }
    let partial = try await task.value
    #expect(partial.outcome == .cancelled && partial.events.count == 1)
    try partial.validate()
    let file = FileManager.default.temporaryDirectory.appendingPathComponent("koda-partial-trace-\(UUID().uuidString).json")
    defer { try? FileManager.default.removeItem(at:file) }
    try partial.writeNew(to:file)
    #expect(try MetadataTrace.load(from:file).outcome == .cancelled)
}
