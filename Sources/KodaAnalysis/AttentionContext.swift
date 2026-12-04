import Foundation
import KodaCore
import KodaTracing

/// A distinct intervention contract; generic semantic observations remain read-only.
public struct AttentionContextSnapshot: Codable, Sendable {
    public let schemaVersion: Int
    public let observation: SemanticSnapshot
    public let capability: String
    public init(observation: SemanticSnapshot) throws {
        schemaVersion = 1; self.observation = observation; capability = "selected-prefix-attention-context-replacement"
        try validate()
    }
    public func validate() throws {
        try observation.validate()
        try require(schemaVersion == 1 && observation.quantity == .attentionContext && capability == "selected-prefix-attention-context-replacement","Snapshot does not support attention-context replacement")
    }
}
public struct AttentionContextPatchPlan: Sendable {
    public let snapshot: AttentionContextSnapshot
    public let targetTokenIDs: [Int]
    public let alignment: [InvocationTokenAlignment]
    public init(snapshot: AttentionContextSnapshot, targetTokenIDs: [Int], alignment: [InvocationTokenAlignment], modelArtifacts: [String:String], producer: String, layer: Int) throws {
        try snapshot.validate(); let source = snapshot.observation
        try require(source.modelArtifacts == modelArtifacts && source.producer == producer && source.layer == layer,"Attention context artifact/producer/layer mismatch")
        try require((1...256).contains(targetTokenIDs.count) && targetTokenIDs.allSatisfy { $0 >= 0 } && !alignment.isEmpty && alignment.count <= 256 && Set(alignment.map(\.targetPosition)).count == alignment.count && alignment.allSatisfy { source.positions.contains($0.sourcePosition) && targetTokenIDs.indices.contains($0.targetPosition) },"Invalid attention-context token alignment")
        self.snapshot = snapshot; self.targetTokenIDs = targetTokenIDs; self.alignment = alignment.sorted { $0.targetPosition < $1.targetPosition }
    }
    public func replacement(shape: [Int], dtype: String) throws -> (mask: [Bool], values: [Float]) {
        let source = snapshot.observation
        try require(shape.count == 4 && shape[0] == 1 && shape[1] == source.originalShape[1] && shape[3] == source.originalShape[3] && shape[2] >= targetTokenIDs.count && shape[2] <= 383 && dtype == source.dtype,"Attention context target axes/dtype mismatch")
        let (rows,o1) = shape[1].multipliedReportingOverflow(by:shape[2]), (count,o2) = rows.multipliedReportingOverflow(by:shape[3])
        try require(!o1 && !o2 && count <= 32*1024*1024/4,"Attention replacement exceeds 32 MiB")
        var mask = [Bool](repeating:false,count:rows), values = [Float](repeating:0,count:count)
        for head in 0..<shape[1] {
            for mapping in alignment {
                let row = head*shape[2]+mapping.targetPosition
                let sourceRow = head*source.positions.count+source.positions.firstIndex(of:mapping.sourcePosition)!
                mask[row] = true
                values.replaceSubrange(row*shape[3]..<(row+1)*shape[3],with:source.values[sourceRow*shape[3]..<(sourceRow+1)*shape[3]])
            }
        }
        return (mask,values)
    }
}
