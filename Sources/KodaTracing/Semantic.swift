import Foundation
import KodaCore

public enum SemanticQuantity: String, Codable, Sendable {
    case residualPreAttention = "residual.pre-attention"
    case residualPostAttention = "residual.post-attention"
    case residualPostMLP = "residual.post-mlp"
    case rotatedQueries = "attention.rotated-queries"
    case rotatedKeys = "attention.rotated-keys"
    case attentionValues = "attention.values"
    case attentionContext = "attention.context"
    public var isResidual: Bool { [.residualPreAttention,.residualPostAttention,.residualPostMLP].contains(self) }
}
public struct SemanticSnapshot: Codable, Sendable {
    public let schemaVersion: Int
    public let runID: String
    public let modelArtifacts: [String:String]
    public let producer: String
    public let modelType: String
    public let layer: Int
    public let quantity: SemanticQuantity
    public let source: String
    public let prompt: String
    public let inputTokenIDs: [Int]
    public let originalShape: [Int]
    public let dtype: String
    public let axes: [String]
    public let positions: [Int]
    /// Float32 [selectedPosition,feature] or [head,selectedPosition,feature].
    public let values: [Float]
    public let interventionSupport: String
    public init(modelArtifacts: [String:String], producer: String, modelType: String, layer: Int, quantity: SemanticQuantity, source: String, prompt: String, inputTokenIDs: [Int], originalShape: [Int], dtype: String, positions: [Int], values: [Float]) throws {
        schemaVersion = 1; runID = UUID().uuidString; self.modelArtifacts = modelArtifacts; self.producer = producer; self.modelType = modelType
        self.layer = layer; self.quantity = quantity; self.source = source; self.prompt = prompt; self.inputTokenIDs = inputTokenIDs
        self.originalShape = originalShape; self.dtype = dtype; self.positions = positions; self.values = values
        axes = quantity.isResidual ? ["batch","position","feature"] : ["batch","head","position","feature"]
        interventionSupport = "observation-only"; try validate()
    }
    private enum CodingKeys: String, CodingKey {
        case schemaVersion,runID,modelArtifacts,producer,modelType,layer,quantity,source,prompt,inputTokenIDs,originalShape,dtype,axes,positions,values,interventionSupport
    }
    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy:CodingKeys.self)
        schemaVersion = try c.decode(Int.self,forKey:.schemaVersion); runID = try c.decode(String.self,forKey:.runID)
        modelArtifacts = try c.decode([String:String].self,forKey:.modelArtifacts); producer = try c.decode(String.self,forKey:.producer)
        modelType = try c.decode(String.self,forKey:.modelType); layer = try c.decode(Int.self,forKey:.layer)
        quantity = try c.decode(SemanticQuantity.self,forKey:.quantity); source = try c.decode(String.self,forKey:.source)
        prompt = try c.decode(String.self,forKey:.prompt); dtype = try c.decode(String.self,forKey:.dtype)
        interventionSupport = try c.decode(String.self,forKey:.interventionSupport)
        func bounded<T: Decodable>(_ type: T.Type, _ key: CodingKeys, _ maximum: Int) throws -> [T] {
            var list = try c.nestedUnkeyedContainer(forKey:key)
            if let count = list.count { try require(count <= maximum,"Semantic snapshot element budget exceeded") }
            var result = [T]()
            while !list.isAtEnd {
                try Task.checkCancellation(); try require(result.count < maximum,"Semantic snapshot element budget exceeded")
                result.append(try list.decode(T.self))
            }
            return result
        }
        inputTokenIDs = try bounded(Int.self,.inputTokenIDs,256); originalShape = try bounded(Int.self,.originalShape,4)
        axes = try bounded(String.self,.axes,4); positions = try bounded(Int.self,.positions,256)
        let rank = quantity.isResidual ? 3:4
        try require(originalShape.count == rank && originalShape.allSatisfy { $0 > 0 },"Invalid semantic shape")
        let (rows,o1) = (quantity.isResidual ? 1:originalShape[1]).multipliedReportingOverflow(by:positions.count)
        let (count,o2) = rows.multipliedReportingOverflow(by:originalShape[rank-1])
        try require(!o1 && !o2 && count <= 8*1024*1024/4,"Semantic value budget exceeded")
        values = try bounded(Float.self,.values,count); try validate()
    }
    public func validate() throws {
        let rank = quantity.isResidual ? 3:4
        try require(schemaVersion == 1 && UUID(uuidString:runID) != nil && ["llama","qwen2"].contains(modelType) && (0..<1024).contains(layer) && interventionSupport == "observation-only","Invalid semantic snapshot identity/capability")
        try require(source == (quantity.isResidual ? "runtime-norm-input" : "runtime-cache-attention") && axes == (quantity.isResidual ? ["batch","position","feature"] : ["batch","head","position","feature"]),"Semantic source/axis mismatch")
        try require(originalShape.count == rank && originalShape[0] == 1 && originalShape.allSatisfy { $0 > 0 } && ["float32","float16","bfloat16"].contains(dtype),"Invalid semantic tensor shape/dtype")
        try require((1...256).contains(inputTokenIDs.count) && inputTokenIDs.allSatisfy { $0 >= 0 } && originalShape[rank-2] == inputTokenIDs.count && prompt.utf8.count <= 16384,"Semantic token mapping mismatch")
        try require(!positions.isEmpty && positions == positions.sorted() && Set(positions).count == positions.count && positions.allSatisfy { inputTokenIDs.indices.contains($0) },"Invalid semantic positions")
        let heads = quantity.isResidual ? 1:originalShape[1]
        let (rows,overflow1) = heads.multipliedReportingOverflow(by:positions.count)
        let (count,overflow2) = rows.multipliedReportingOverflow(by:originalShape[rank-1])
        try require(!overflow1 && !overflow2 && count <= 8*1024*1024/4 && values.count == count && values.allSatisfy(\.isFinite),"Semantic capture exceeds value budget or shape")
        try require(!producer.isEmpty && !modelArtifacts.isEmpty && modelArtifacts.allSatisfy { !$0.key.isEmpty && $0.value.utf8.count == 64 && $0.value.utf8.allSatisfy { (48...57).contains($0) || (97...102).contains($0) } },"Invalid semantic model fingerprints")
    }
}
