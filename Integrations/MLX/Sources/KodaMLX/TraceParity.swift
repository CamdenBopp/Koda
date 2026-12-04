import Foundation
import Koda
import MLX

public struct TraceParityEvidence: Codable, Equatable, Sendable {
    public let positions: Int
    public let vocabulary: Int
    public let comparedValues: Int
    public let perPositionMaximumError: [Double]
    public var maximumError: Double { perPositionMaximumError.max() ?? 0 }
    public func validate() throws {
        let (count,overflow) = positions.multipliedReportingOverflow(by:vocabulary)
        try require((1...383).contains(positions) && vocabulary > 0 && !overflow && comparedValues == count && perPositionMaximumError.count == positions && perPositionMaximumError.allSatisfy { $0.isFinite && $0 >= 0 },"Invalid all-position trace parity evidence")
    }
}
/// Reads one vocabulary row from each tensor at a time; never builds T*V host arrays.
func allPositionTraceParity(_ actual: MLXArray, _ reference: MLXArray) throws -> TraceParityEvidence {
    try require(actual.shape == reference.shape && actual.ndim == 3 && actual.shape[0] == 1 && (1...383).contains(actual.shape[1]) && actual.shape[2] > 0,"Trace parity tensor shape mismatch")
    try require(actual.nbytes <= 256*1024*1024 && reference.nbytes <= 256*1024*1024,"Trace parity logits exceed tensor budget")
    var errors = [Double]()
    for position in 0..<actual.shape[1] {
        try Task.checkCancellation()
        let a = actual[0,position].asArray(Float.self), b = reference[0,position].asArray(Float.self)
        try require(a.allSatisfy(\.isFinite) && b.allSatisfy(\.isFinite),"Nonfinite trace parity logits")
        var maximum = 0.0
        for i in a.indices { maximum = max(maximum,abs(Double(a[i])-Double(b[i]))) }
        errors.append(maximum)
    }
    let result = TraceParityEvidence(positions:actual.shape[1],vocabulary:actual.shape[2],comparedValues:actual.shape[1]*actual.shape[2],perPositionMaximumError:errors)
    try result.validate(); return result
}

public struct NativeTraceDiagnostic: Codable, Sendable {
    public let schemaVersion: Int
    public let outcome: TraceOutcome
    public let trace: MetadataTrace?
    public let modelArtifacts: [String:String]
    public let producer: String
    public let prompt: String
    public let inputTokenIDs: [Int]
    public let requestedPaths: [String]
    public let limits: TraceLimits
    public let reason: String
    public let moduleRestoration: String
    public let numericalRestoration: String
    public let specificationSHA256: String
    public var wrapperParity: TraceParityEvidence? = nil
    public var restorationParity: TraceParityEvidence? = nil
    public func validate() throws {
        try limits.validate(); try trace?.validate()
        try require(schemaVersion == 1 && outcome != .completed && (trace == nil || trace?.outcome == outcome || trace?.outcome == .completed),"Invalid partial trace outcome")
        try require(!modelArtifacts.isEmpty && modelArtifacts.allSatisfy { !$0.key.isEmpty && $0.value.utf8.count == 64 && $0.value.utf8.allSatisfy { (48...57).contains($0) || (97...102).contains($0) } },"Invalid diagnostic model identity")
        try require(!producer.isEmpty && prompt.utf8.count <= 16384 && (1...256).contains(inputTokenIDs.count) && inputTokenIDs.allSatisfy { $0 >= 0 } && !reason.isEmpty && reason.utf8.count <= 8192,"Invalid trace diagnostic provenance")
        try require(["verified","not-installed","failed"].contains(moduleRestoration) && ["not-measured-after-failure","measured"].contains(numericalRestoration),"Invalid restoration evidence")
        try wrapperParity?.validate(); try restorationParity?.validate()
        try require((numericalRestoration == "measured") == (restorationParity != nil),"Diagnostic restoration measurement mismatch")
        for parity in [wrapperParity,restorationParity].compactMap({ $0 }) { try require(parity.positions == inputTokenIDs.count,"Diagnostic parity position mismatch") }
        try require(specificationSHA256 == nativeTraceFingerprint(modelArtifacts:modelArtifacts,producer:producer,prompt:prompt,inputTokenIDs:inputTokenIDs,paths:requestedPaths,limits:limits),"Diagnostic input fingerprint mismatch")
        if let trace { try require(trace.requestedPaths == requestedPaths && trace.limits == limits,"Partial trace scope mismatch") }
    }
    public func writeNew(to url: URL) throws {
        try validate(); try require(JSONArtifact.encode(self).count <= MetadataTrace.maximumJSONBytes,"Trace diagnostic exceeds JSON budget")
        try JSONArtifact.writeNew(self,to:url)
    }
    public static func load(from url: URL) throws -> Self {
        let diagnostic = try JSONDecoder().decode(Self.self,from:JSONArtifact.readData(from:url,maximumBytes:MetadataTrace.maximumJSONBytes))
        try diagnostic.validate(); return diagnostic
    }
}
public struct NativeTraceFailure: Error, Sendable, CustomStringConvertible {
    public let diagnostic: NativeTraceDiagnostic
    public var description: String { "\(diagnostic.outcome.rawValue) trace; module restoration: \(diagnostic.moduleRestoration); \(diagnostic.reason)" }
}
