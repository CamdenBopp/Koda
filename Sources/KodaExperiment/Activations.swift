import Foundation
import KodaCore

public enum ActivationDType: String, Codable, Sendable { case float32, float16, bfloat16 }

public struct ActivationSite: Codable, Equatable, Sendable {
    public let path: String
    public let role: String
    public let axes: [String]
    public let featureWidth: Int
    public let outputDType: ActivationDType
    public init(path: String, featureWidth: Int, outputDType: ActivationDType) {
        self.path = path; self.featureWidth = featureWidth; self.outputDType = outputDType
        role = "linear-output"; axes = ["batch","position","feature"]
    }
    public func validate() throws {
        try require(!path.isEmpty && path.utf8.count <= 1024 && featureWidth > 0 && role == "linear-output" && axes == ["batch","position","feature"],"Invalid/unsupported activation site")
    }
}

/// CPU Float32 values in [selectedPosition,feature] order. The singleton batch is explicit.
public struct ActivationSnapshot: Codable, Equatable, Sendable {
    public static let maximumValueBytes = 8 * 1024 * 1024
    public static let maximumJSONBytes = 64 * 1024 * 1024
    public let schemaVersion: Int
    public let modelArtifacts: [String:String]
    public let producer: String
    public let site: ActivationSite
    public let inputTokenIDs: [Int]
    public let sourcePrompt: String?
    public let positions: [Int]
    public let values: [Float]
    public let storageDType: String
    public let batchSize: Int
    private enum CodingKeys: String, CodingKey {
        case schemaVersion, modelArtifacts, producer, site, inputTokenIDs, sourcePrompt, positions, values, storageDType, batchSize
    }
    public var valueBytes: Int { values.count * MemoryLayout<Float>.stride }
    public init(modelArtifacts: [String:String], producer: String, site: ActivationSite, inputTokenIDs: [Int], sourcePrompt: String? = nil, positions: [Int], values: [Float]) throws {
        schemaVersion = 1; self.modelArtifacts = modelArtifacts; self.producer = producer; self.site = site
        self.inputTokenIDs = inputTokenIDs; self.sourcePrompt = sourcePrompt; self.positions = positions; self.values = values
        storageDType = "float32"; batchSize = 1
        try validate()
    }
    public init(from decoder: any Decoder) throws {
        let fields = try decoder.container(keyedBy:CodingKeys.self)
        schemaVersion = try fields.decode(Int.self,forKey:.schemaVersion)
        modelArtifacts = try fields.decode([String:String].self,forKey:.modelArtifacts)
        producer = try fields.decode(String.self,forKey:.producer)
        site = try fields.decode(ActivationSite.self,forKey:.site)
        try site.validate()
        sourcePrompt = try fields.decodeIfPresent(String.self,forKey:.sourcePrompt)
        storageDType = try fields.decode(String.self,forKey:.storageDType)
        batchSize = try fields.decode(Int.self,forKey:.batchSize)
        func bounded<T: Decodable>(_ type: T.Type, key: CodingKeys, maximum: Int) throws -> [T] {
            var list = try fields.nestedUnkeyedContainer(forKey:key)
            if let count = list.count { try require(count <= maximum,"Snapshot \(key.rawValue) exceeds element budget") }
            var result = [T]()
            while !list.isAtEnd {
                try Task.checkCancellation()
                try require(result.count < maximum,"Snapshot \(key.rawValue) exceeds element budget")
                result.append(try list.decode(T.self))
            }
            return result
        }
        inputTokenIDs = try bounded(Int.self,key:.inputTokenIDs,maximum:256)
        positions = try bounded(Int.self,key:.positions,maximum:256)
        let (count,overflow) = positions.count.multipliedReportingOverflow(by:site.featureWidth)
        try require(!overflow && count <= Self.maximumValueBytes/4,"Snapshot values exceed 8 MiB budget")
        values = try bounded(Float.self,key:.values,maximum:count)
        try validate()
    }
    public func validate() throws {
        try site.validate()
        try require(schemaVersion == 1 && storageDType == "float32" && batchSize == 1,"Unsupported activation snapshot format")
        try require(!modelArtifacts.isEmpty && modelArtifacts.count <= 4096 && modelArtifacts.allSatisfy { !$0.key.isEmpty && $0.key.utf8.count <= 1024 && $0.value.utf8.count == 64 && $0.value.utf8.allSatisfy { (48...57).contains($0) || (97...102).contains($0) } },"Invalid model artifact fingerprints")
        try require(!producer.isEmpty && producer.utf8.count <= 1024,"Invalid snapshot producer")
        try require((1...256).contains(inputTokenIDs.count) && inputTokenIDs.allSatisfy { $0 >= 0 },"Invalid snapshot token IDs")
        if let sourcePrompt { try require(sourcePrompt.utf8.count <= 16384,"Snapshot prompt exceeds text bound") }
        try require(!positions.isEmpty && positions == positions.sorted() && Set(positions).count == positions.count && positions.allSatisfy { inputTokenIDs.indices.contains($0) },"Invalid snapshot positions")
        let (count,overflow) = positions.count.multipliedReportingOverflow(by:site.featureWidth)
        try require(!overflow && count == values.count && count <= Self.maximumValueBytes/MemoryLayout<Float>.stride && values.allSatisfy(\.isFinite),"Snapshot values exceed budget or disagree with site/positions")
    }
    public func row(at position: Int) throws -> [Float] {
        try validate()
        guard let index = positions.firstIndex(of:position) else { throw KodaError.invalid("Source position was not captured: \(position)") }
        let begin = index*site.featureWidth
        return Array(values[begin..<(begin+site.featureWidth)])
    }
    public func fingerprint() throws -> String { try validate(); return sha256(try JSONArtifact.encode(self)) }
    public static func load(from url: URL) throws -> Self {
        let file = try FileHandle(forReadingFrom:url); defer { try? file.close() }
        let size = try file.seekToEnd()
        try require(size <= UInt64(maximumJSONBytes),"Snapshot JSON exceeds 64 MiB")
        try file.seek(toOffset:0)
        var data = Data()
        while true {
            try Task.checkCancellation()
            guard let chunk = try file.read(upToCount:min(4*1024*1024,maximumJSONBytes+1-data.count)), !chunk.isEmpty else { break }
            data.append(chunk)
            try require(data.count <= maximumJSONBytes,"Snapshot grew beyond JSON budget")
        }
        let snapshot = try JSONDecoder().decode(Self.self,from:data)
        try snapshot.validate()
        return snapshot
    }
}

public struct TokenAlignment: Codable, Equatable, Sendable {
    public let sourcePosition: Int
    public let targetPosition: Int
    public init(sourcePosition: Int, targetPosition: Int) { self.sourcePosition = sourcePosition; self.targetPosition = targetPosition }
}

public struct ActivationPatchPlan: Sendable {
    public static let maximumWorkspaceBytes = 32 * 1024 * 1024
    public let snapshot: ActivationSnapshot
    public let targetTokenIDs: [Int]
    public let alignment: [TokenAlignment]
    public init(snapshot: ActivationSnapshot, targetTokenIDs: [Int], alignment: [TokenAlignment], modelArtifacts: [String:String], producer: String, sitePath: String) throws {
        try snapshot.validate()
        try require(snapshot.modelArtifacts == modelArtifacts && snapshot.producer == producer,"Activation snapshot model/tokenizer/backend identity mismatch")
        try require(snapshot.site.path == sitePath,"Activation snapshot site mismatch")
        try require((1...256).contains(targetTokenIDs.count) && targetTokenIDs.allSatisfy { $0 >= 0 },"Invalid target token IDs")
        try require(!alignment.isEmpty && alignment.count <= 256 && Set(alignment.map(\.targetPosition)).count == alignment.count,"Empty or ambiguous token alignment")
        for item in alignment {
            try require(snapshot.positions.contains(item.sourcePosition) && targetTokenIDs.indices.contains(item.targetPosition),"Token alignment refers to an uncaptured or invalid position")
        }
        self.snapshot = snapshot; self.targetTokenIDs = targetTokenIDs
        self.alignment = alignment.sorted { $0.targetPosition < $1.targetPosition }
    }
    public func replacement(contextTokenCount: Int, featureWidth: Int, outputDType: ActivationDType) throws -> (mask: [Float], values: [Float]) {
        try require(contextTokenCount >= targetTokenIDs.count && contextTokenCount <= 383 && featureWidth == snapshot.site.featureWidth && outputDType == snapshot.site.outputDType,"Activation target shape/dtype differs from snapshot or context exceeds 383 tokens")
        let (count,overflow) = contextTokenCount.multipliedReportingOverflow(by:featureWidth)
        try require(!overflow && count > 0 && count <= Self.maximumWorkspaceBytes/MemoryLayout<Float>.stride,"Activation replacement exceeds 32 MiB workspace")
        var mask = [Float](repeating:0,count:contextTokenCount)
        var values = [Float](repeating:0,count:count)
        for item in alignment {
            mask[item.targetPosition] = 1
            // The immutable snapshot and every source index were validated in init.
            let start = snapshot.positions.firstIndex(of:item.sourcePosition)! * featureWidth
            let row = snapshot.values[start..<(start+featureWidth)]
            values.replaceSubrange((item.targetPosition*featureWidth)..<((item.targetPosition+1)*featureWidth),with:row)
        }
        return (mask,values)
    }
}
