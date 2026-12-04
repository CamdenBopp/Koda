import Foundation
import KodaCore

public struct TraceLimits: Codable, Equatable, Sendable {
    public let maximumEvents: Int
    public let maximumEventBytes: Int
    public init(maximumEvents: Int = 4096, maximumEventBytes: Int = 4*1024*1024) {
        self.maximumEvents = maximumEvents; self.maximumEventBytes = maximumEventBytes
    }
    public func validate() throws {
        try require((1...16384).contains(maximumEvents) && (1024...16*1024*1024).contains(maximumEventBytes),"Invalid trace record/byte limits")
    }
}
public enum TraceOutcome: String, Codable, Sendable { case completed, failed, cancelled }
public enum TraceModuleKind: String, Codable, Sendable { case denseLinear, quantizedLinear }
/// These qualifiers deliberately cannot certify operation/dependency graph completeness.
public struct TraceCoverage: Codable, Equatable, Sendable {
    public let boundary: String
    public let ordering: String
    public let values: String
    public let storageAliasing: String
    public let dependencies: String
    public let compiledInteriors: String
    public let propertyRoute: String
    public let tokenAlignment: String
    public let device: String
    public init() {
        boundary = "registered-linear-module-outputs"; ordering = "synchronous-host-return-order"
        values = "not-retained"; storageAliasing = "unobserved"; dependencies = "unobserved"
        compiledInteriors = "unobserved"; propertyRoute = "unobserved"
        tokenAlignment = "unobserved-module-local-axis"
        device = "unobserved"
    }
}
public struct TraceModule: Codable, Equatable, Sendable {
    public let id: Int
    public let registeredPaths: [String]
    public let kind: TraceModuleKind
    public let training: Bool
    public init(id: Int, registeredPaths: [String], kind: TraceModuleKind, training: Bool) {
        self.id = id; self.registeredPaths = registeredPaths; self.kind = kind; self.training = training
    }
    public func validate() throws {
        try require(id >= 0 && (1...64).contains(registeredPaths.count) && registeredPaths == registeredPaths.sorted() && Set(registeredPaths).count == registeredPaths.count && registeredPaths.allSatisfy { !$0.isEmpty && $0.utf8.count <= 1024 },"Invalid trace module registration")
    }
}
public struct TraceTensorMetadata: Codable, Equatable, Sendable {
    public let shape: [Int]
    public let dtype: String
    public init(shape: [Int], dtype: String) { self.shape = shape; self.dtype = dtype }
    public func validate() throws {
        try require(shape.count == 3 && shape[0] == 1 && (1...383).contains(shape[1]) && shape[2] > 0 && ["float32","float16","bfloat16"].contains(dtype),"Trace requires supported unpadded [1,position,feature] metadata")
        var count = 1
        for axis in shape {
            let (next,overflow) = count.multipliedReportingOverflow(by:axis)
            try require(!overflow,"Trace tensor shape overflow"); count = next
        }
        try require(count <= Int.max/4,"Trace tensor logical byte count overflow")
    }
}
public struct TraceEvent: Codable, Equatable, Sendable {
    public let occurrence: Int
    public let moduleID: Int
    public let invocation: Int
    /// Logical emitted-output occurrence only; not a buffer identity or alias version.
    public let outputValueID: String
    public let outputSlot: Int
    public let input: TraceTensorMetadata
    public let output: TraceTensorMetadata
    public init(occurrence: Int, moduleID: Int, invocation: Int, input: TraceTensorMetadata, output: TraceTensorMetadata) {
        self.occurrence = occurrence; self.moduleID = moduleID; self.invocation = invocation
        outputValueID = "event-\(occurrence)-output-0"; outputSlot = 0; self.input = input; self.output = output
    }
    public func validate() throws {
        try input.validate(); try output.validate()
        try require(occurrence >= 0 && moduleID >= 0 && invocation > 0 && outputSlot == 0 && outputValueID == "event-\(occurrence)-output-0" && input.shape[1] == output.shape[1],"Invalid trace event identity/axes")
    }
}
public struct MetadataTrace: Codable, Equatable, Sendable {
    public static let maximumJSONBytes = 20*1024*1024
    public let schemaVersion: Int
    public let runID: String
    public let coverage: TraceCoverage
    public let requestedPaths: [String]
    public let modules: [TraceModule]
    public let limits: TraceLimits
    public let events: [TraceEvent]
    public let eventBytes: Int
    public let outcome: TraceOutcome
    public let diagnostic: String?
    public let invocationCounts: [Int]
    public let unreachedModuleIDs: [Int]
    fileprivate init(runID: String, requestedPaths: [String], modules: [TraceModule], limits: TraceLimits, events: [TraceEvent], eventBytes: Int, outcome: TraceOutcome, diagnostic: String?) {
        schemaVersion = 1; self.runID = runID; coverage = TraceCoverage(); self.requestedPaths = requestedPaths
        self.modules = modules; self.limits = limits; self.events = events; self.eventBytes = eventBytes
        self.outcome = outcome; self.diagnostic = diagnostic
        invocationCounts = modules.map { module in events.filter { $0.moduleID == module.id }.count }
        unreachedModuleIDs = modules.filter { module in !events.contains { $0.moduleID == module.id } }.map(\.id)
    }
    public func validate() throws {
        try limits.validate()
        try require(schemaVersion == 1 && UUID(uuidString:runID) != nil && coverage == TraceCoverage(),"Invalid trace schema/run/coverage")
        try require((1...64).contains(modules.count) && modules.map(\.id) == Array(modules.indices),"Invalid trace module identities")
        for module in modules { try module.validate() }
        let paths = modules.flatMap(\.registeredPaths)
        try require(paths.count <= 512 && Set(paths).count == paths.count,"Ambiguous trace module addresses")
        try require((1...64).contains(requestedPaths.count) && requestedPaths == requestedPaths.sorted() && Set(requestedPaths).count == requestedPaths.count && requestedPaths.allSatisfy { paths.contains($0) } && modules.allSatisfy { !$0.registeredPaths.filter { requestedPaths.contains($0) }.isEmpty },"Invalid requested trace scope")
        try require(events.count <= limits.maximumEvents,"Trace exceeds record limit")
        var counts = [Int](repeating:0,count:modules.count), bytes = 0
        for (index,event) in events.enumerated() {
            try event.validate()
            try require(event.occurrence == index && modules.indices.contains(event.moduleID),"Trace occurrence/module mismatch")
            counts[event.moduleID] += 1
            try require(event.invocation == counts[event.moduleID],"Trace invocation sequence mismatch")
            bytes += try JSONArtifact.encode(event).count
        }
        try require(bytes == eventBytes && bytes <= limits.maximumEventBytes,"Trace byte accounting mismatch")
        try require(counts == invocationCounts && modules.indices.filter { counts[$0] == 0 } == unreachedModuleIDs,"Trace reached/unreached summary mismatch")
        if outcome == .completed { try require(diagnostic == nil,"Completed trace has failure diagnostic") }
        else { try require(diagnostic?.isEmpty == false && diagnostic!.utf8.count <= 4096,"Partial trace requires bounded diagnostic") }
    }
    public func writeNew(to url: URL) throws {
        try validate()
        try require(JSONArtifact.encode(self).count <= Self.maximumJSONBytes,"Trace JSON exceeds 20 MiB")
        try JSONArtifact.writeNew(self,to:url)
    }
    public static func load(from url: URL) throws -> Self {
        let result = try JSONDecoder().decode(Self.self,from:JSONArtifact.readData(from:url,maximumBytes:maximumJSONBytes))
        try result.validate(); return result
    }
}

/// One synchronous owner; no tensors, callbacks, models or backend objects retained.
public final class TraceRecorder {
    private let runID: String
    private let requestedPaths: [String]
    private let modules: [TraceModule]
    private let limits: TraceLimits
    private var counts: [Int]
    private var events = [TraceEvent]()
    private var bytes = 0
    private var sealed = false
    private var failure: (TraceOutcome,String)?
    public init(requestedPaths: [String], modules: [TraceModule], limits: TraceLimits = TraceLimits(), runID: String = UUID().uuidString) throws {
        self.runID = runID; self.requestedPaths = requestedPaths.sorted(); self.modules = modules; self.limits = limits
        counts = [Int](repeating:0,count:modules.count)
        try trace(outcome:.completed,diagnostic:nil).validate()
    }
    private func trace(outcome: TraceOutcome, diagnostic: String?) -> MetadataTrace {
        MetadataTrace(runID:runID,requestedPaths:requestedPaths,modules:modules,limits:limits,events:events,eventBytes:bytes,outcome:outcome,diagnostic:diagnostic)
    }
    @discardableResult public func record(moduleID: Int, input: TraceTensorMetadata, output: TraceTensorMetadata) throws -> TraceEvent {
        try require(!sealed && failure == nil,"Trace recorder is terminal")
        do {
            try Task.checkCancellation()
            try require(modules.indices.contains(moduleID),"Unknown trace module")
            try require(events.count < limits.maximumEvents,"Trace event budget exceeded")
            let event = TraceEvent(occurrence:events.count,moduleID:moduleID,invocation:counts[moduleID]+1,input:input,output:output)
            try event.validate()
            let size = try JSONArtifact.encode(event).count
            try require(size <= limits.maximumEventBytes-bytes,"Trace metadata byte budget exceeded")
            events.append(event); bytes += size; counts[moduleID] += 1
            return event
        } catch {
            failure = (error is CancellationError ? .cancelled : .failed,Self.message(error))
            throw error
        }
    }
    public func complete() throws -> MetadataTrace {
        try require(!sealed && failure == nil,"Failed or terminal recorder cannot complete")
        try Task.checkCancellation()
        let result = trace(outcome:.completed,diagnostic:nil); try result.validate(); sealed = true; return result
    }
    public func abort(_ error: any Error) throws -> MetadataTrace {
        try require(!sealed,"Trace recorder is terminal")
        let reason = failure ?? (error is CancellationError ? .cancelled : .failed,Self.message(error))
        let result = trace(outcome:reason.0,diagnostic:reason.1); try result.validate(); sealed = true; return result
    }
    private static func message(_ error: any Error) -> String {
        let text = String(decoding:String(describing:error).utf8.prefix(3000),as:UTF8.self)
        return text.isEmpty ? "Unspecified trace failure" : text
    }
}
