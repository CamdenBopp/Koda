import Foundation
import KodaCore

public struct InvocationSelection: Codable, Equatable, Sendable {
    public let path: String
    public let invocation: Int
    public init(path: String, invocation: Int) { self.path = path; self.invocation = invocation }
    public func validate() throws {
        try require(!path.isEmpty && path.utf8.count <= 1024 && (1...16384).contains(invocation),"Invalid module invocation selection")
    }
}
public struct InvocationTokenAlignment: Codable, Equatable, Sendable {
    public let sourcePosition: Int
    public let targetPosition: Int
    public init(sourcePosition: Int, targetPosition: Int) { self.sourcePosition = sourcePosition; self.targetPosition = targetPosition }
}
public struct InvocationSnapshot: Codable, Equatable, Sendable {
    public static let maximumValueBytes = 8*1024*1024
    public let schemaVersion: Int
    public let modelArtifacts: [String:String]
    public let producer: String
    public let sourcePrompt: String
    public let inputTokenIDs: [Int]
    public let traceRunID: String
    public let module: TraceModule
    public let event: TraceEvent
    public let sourceInvocationCount: Int
    public let positions: [Int]
    public let values: [Float]
    public let storageDType: String
    private enum CodingKeys: String, CodingKey {
        case schemaVersion,modelArtifacts,producer,sourcePrompt,inputTokenIDs,traceRunID,module,event,sourceInvocationCount,positions,values,storageDType
    }
    public init(modelArtifacts: [String:String], producer: String, sourcePrompt: String, inputTokenIDs: [Int], traceRunID: String, module: TraceModule, event: TraceEvent, sourceInvocationCount: Int, positions: [Int], values: [Float]) throws {
        schemaVersion = 1; self.modelArtifacts = modelArtifacts; self.producer = producer; self.sourcePrompt = sourcePrompt
        self.inputTokenIDs = inputTokenIDs; self.traceRunID = traceRunID; self.module = module; self.event = event
        self.sourceInvocationCount = sourceInvocationCount; self.positions = positions; self.values = values; storageDType = "float32"
        try validate()
    }
    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy:CodingKeys.self)
        schemaVersion = try c.decode(Int.self,forKey:.schemaVersion); modelArtifacts = try c.decode([String:String].self,forKey:.modelArtifacts)
        producer = try c.decode(String.self,forKey:.producer); sourcePrompt = try c.decode(String.self,forKey:.sourcePrompt)
        traceRunID = try c.decode(String.self,forKey:.traceRunID); module = try c.decode(TraceModule.self,forKey:.module)
        event = try c.decode(TraceEvent.self,forKey:.event); try event.validate()
        sourceInvocationCount = try c.decode(Int.self,forKey:.sourceInvocationCount); storageDType = try c.decode(String.self,forKey:.storageDType)
        func bounded<T: Decodable>(_ type: T.Type, _ key: CodingKeys, _ maximum: Int) throws -> [T] {
            var list = try c.nestedUnkeyedContainer(forKey:key)
            if let count = list.count { try require(count <= maximum,"Invocation snapshot element budget exceeded") }
            var result = [T]()
            while !list.isAtEnd {
                try Task.checkCancellation(); try require(result.count < maximum,"Invocation snapshot element budget exceeded")
                result.append(try list.decode(T.self))
            }
            return result
        }
        inputTokenIDs = try bounded(Int.self,.inputTokenIDs,256); positions = try bounded(Int.self,.positions,256)
        let (count,overflow) = positions.count.multipliedReportingOverflow(by:event.output.shape[2])
        try require(!overflow && count <= Self.maximumValueBytes/4,"Invocation snapshot exceeds 8 MiB")
        values = try bounded(Float.self,.values,count); try validate()
    }
    public func validate() throws {
        try module.validate(); try event.validate()
        try require(schemaVersion == 1 && storageDType == "float32" && UUID(uuidString:traceRunID) != nil,"Invalid invocation snapshot schema/run")
        try require(!modelArtifacts.isEmpty && modelArtifacts.count <= 4096 && modelArtifacts.allSatisfy { !$0.key.isEmpty && $0.key.utf8.count <= 1024 && $0.value.utf8.count == 64 && $0.value.utf8.allSatisfy { (48...57).contains($0) || (97...102).contains($0) } },"Invalid invocation model fingerprints")
        try require(!producer.isEmpty && producer.utf8.count <= 1024 && sourcePrompt.utf8.count <= 16384 && (1...256).contains(inputTokenIDs.count) && inputTokenIDs.allSatisfy { $0 >= 0 },"Invalid invocation source identity")
        try require(event.moduleID == module.id && sourceInvocationCount >= event.invocation && sourceInvocationCount <= 16384 && event.input.shape[1] == inputTokenIDs.count && event.output.shape[1] == inputTokenIDs.count,"Invocation event/source mapping mismatch")
        try require(!positions.isEmpty && positions == positions.sorted() && Set(positions).count == positions.count && positions.allSatisfy { inputTokenIDs.indices.contains($0) },"Invalid invocation capture positions")
        let (count,overflow) = positions.count.multipliedReportingOverflow(by:event.output.shape[2])
        try require(!overflow && count <= Self.maximumValueBytes/4 && count == values.count && values.allSatisfy(\.isFinite),"Invocation payload shape/budget/value mismatch")
    }
    public func fingerprint() throws -> String { try validate(); return sha256(try JSONArtifact.encode(self)) }
    public func writeNew(to url: URL) throws {
        try validate(); try require(JSONArtifact.encode(self).count <= 64*1024*1024,"Invocation snapshot exceeds JSON budget")
        try JSONArtifact.writeNew(self,to:url)
    }
    public static func load(from url: URL) throws -> Self {
        let snapshot = try JSONDecoder().decode(Self.self,from:JSONArtifact.readData(from:url,maximumBytes:64*1024*1024))
        try snapshot.validate(); return snapshot
    }
}
public struct InvocationPatchPlan: Sendable {
    public let snapshot: InvocationSnapshot
    public let selection: InvocationSelection
    public let targetTokenIDs: [Int]
    public let alignment: [InvocationTokenAlignment]
    public init(snapshot: InvocationSnapshot, target: InvocationSelection, targetTokenIDs: [Int], alignment: [InvocationTokenAlignment], modelArtifacts: [String:String], producer: String) throws {
        try snapshot.validate(); try target.validate()
        try require(snapshot.modelArtifacts == modelArtifacts && snapshot.producer == producer,"Invocation checkpoint/tokenizer/producer mismatch")
        try require(snapshot.module.registeredPaths.contains(target.path) && (1...256).contains(targetTokenIDs.count) && targetTokenIDs.allSatisfy { $0 >= 0 },"Invocation target module/tokens mismatch")
        try require(!alignment.isEmpty && alignment.count <= 256 && Set(alignment.map(\.targetPosition)).count == alignment.count && alignment.allSatisfy { snapshot.positions.contains($0.sourcePosition) && targetTokenIDs.indices.contains($0.targetPosition) },"Invalid or ambiguous invocation token alignment")
        self.snapshot = snapshot; selection = target; self.targetTokenIDs = targetTokenIDs; self.alignment = alignment.sorted { $0.targetPosition < $1.targetPosition }
    }
    public func replacement(module: TraceModule, input: TraceTensorMetadata, output: TraceTensorMetadata) throws -> (mask: [Bool], values: [Float]) {
        try input.validate(); try output.validate()
        try require(module.registeredPaths == snapshot.module.registeredPaths && module.kind == snapshot.module.kind && module.training == snapshot.module.training && input.shape[2] == snapshot.event.input.shape[2] && output.shape[2] == snapshot.event.output.shape[2] && input.dtype == snapshot.event.input.dtype && output.dtype == snapshot.event.output.dtype && output.shape[1] >= targetTokenIDs.count,"Invocation target site/shape/dtype mismatch")
        let (count,overflow) = output.shape[1].multipliedReportingOverflow(by:output.shape[2])
        try require(!overflow && count <= 32*1024*1024/4,"Invocation replacement exceeds 32 MiB")
        var mask = [Bool](repeating:false,count:output.shape[1]), values = [Float](repeating:0,count:count)
        for mapping in alignment {
            mask[mapping.targetPosition] = true
            let source = snapshot.positions.firstIndex(of:mapping.sourcePosition)!*output.shape[2], target = mapping.targetPosition*output.shape[2]
            values.replaceSubrange(target..<(target+output.shape[2]),with:snapshot.values[source..<(source+output.shape[2])])
        }
        return (mask,values)
    }
}
