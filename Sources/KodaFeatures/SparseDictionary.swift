import Foundation
import KodaCore
import KodaNumerics
import KodaTracing

/// Independent small reference SAE. Encoder[latent,input], decoder[input,latent].
/// This implements one explicit ReLU family, not an arbitrary upstream SAE format.
public struct SparseDictionary: Codable, Equatable, Sendable {
    public let schemaVersion: Int
    public let space: FeatureSpace
    public let encoder: Matrix
    public let decoder: Matrix
    public let encoderBias: [Double]
    public let decoderBias: [Double]
    public let attribution: String
    public init(space: FeatureSpace, encoder: Matrix, decoder: Matrix, encoderBias: [Double], decoderBias: [Double], attribution: String) throws {
        schemaVersion = 1; self.space = space; self.encoder = encoder; self.decoder = decoder; self.encoderBias = encoderBias; self.decoderBias = decoderBias; self.attribution = attribution; try validate()
    }
    public func validate() throws {
        try space.validate(); try featureText(attribution,maximum:8192)
        // The space binds the *parameter* digest, excluding the containing space.
        try require(schemaVersion == 1 && space.representation == .saeLatent && encoder.rows == space.width && encoder.columns <= 131072 && encoder.values.count <= 1_048_576 && decoder.values.count <= 1_048_576 && decoder.rows == encoder.columns && decoder.columns == encoder.rows,"Invalid bounded ReLU SAE axes")
        _ = try encoder.validated(); _ = try decoder.validated()
        try require(encoderBias.count == encoder.rows && decoderBias.count == encoder.columns && (encoderBias+decoderBias).allSatisfy(\.isFinite),"SAE bias shape/value mismatch")
        try require(space.dictionarySHA256 == Self.parameterDigest(encoder:encoder,decoder:decoder,encoderBias:encoderBias,decoderBias:decoderBias),"SAE parameter fingerprint differs from feature space")
    }
    public static func parameterDigest(encoder: Matrix, decoder: Matrix, encoderBias: [Double], decoderBias: [Double]) throws -> String {
        struct Parameters: Encodable { let version: String; let encoder: Matrix; let decoder: Matrix; let encoderBias: [Double]; let decoderBias: [Double] }
        return sha256(try JSONArtifact.encode(Parameters(version:"koda-centered-relu-sae-1",encoder:encoder,decoder:decoder,encoderBias:encoderBias,decoderBias:decoderBias)))
    }
    public func encode(_ input: [Double]) throws -> [Double] {
        try validate(); return try encodeSelected(input,indices:Array(0..<encoder.rows))
    }
    private func encodeSelected(_ input: [Double], indices: [Int]) throws -> [Double] {
        try require(input.count == encoder.columns && input.allSatisfy(\.isFinite),"SAE input axes/values mismatch")
        let centered = zip(input,decoderBias).map(-)
        return try indices.map { index in
            try Task.checkCancellation()
            let preactivation = (0..<encoder.columns).reduce(encoderBias[index]) { $0+encoder[index,$1]*centered[$1] }
            try require(preactivation.isFinite,"SAE encoding overflow"); return max(0,preactivation)
        }
    }
    public func encodeRows(_ inputs: [[Double]], indices: [Int]) throws -> [[Double]] {
        try validate()
        try require((1...256).contains(inputs.count) && (1...128).contains(indices.count) && Set(indices).count == indices.count && indices.allSatisfy { (0..<encoder.rows).contains($0) } && inputs.count*indices.count*encoder.columns <= 67_108_864,"Reference SAE selected-row work budget exceeded")
        return try inputs.map { try encodeSelected($0,indices:indices) }
    }
    public func decode(_ latents: [Double]) throws -> [Double] {
        try validate(); try require(latents.allSatisfy { $0.isFinite && $0 >= 0 },"Invalid ReLU SAE latents")
        let decoded = try decoder.applied(to:latents), result = zip(decoded,decoderBias).map(+)
        try require(result.allSatisfy(\.isFinite),"SAE decoding overflow"); return result
    }
    /// Preserve the original reconstruction residual: x' = x + D(z' - z).
    /// Offline vector math only; this does not install a model intervention.
    public func replacingLatent(in input: [Double], index: Int, value: Double) throws -> [Double] {
        let current = try encode(input); try require(current.indices.contains(index) && value.isFinite && value >= 0,"Invalid SAE latent replacement")
        let delta = value-current[index]
        let result = input.indices.map { input[$0]+decoder[$0,index]*delta }
        try require(result.allSatisfy(\.isFinite),"SAE latent replacement overflow"); return result
    }
    public func writeNew(to url: URL) throws { try validate(); try require(JSONArtifact.encode(self).count <= 48*1024*1024,"SAE JSON exceeds 48 MiB"); try JSONArtifact.writeNew(self,to:url) }
    public static func load(from url: URL) throws -> Self { let result = try JSONDecoder().decode(Self.self,from:JSONArtifact.readData(from:url,maximumBytes:48*1024*1024)); try result.validate(); return result }
}

public enum FeatureCatalogBuilder {
    /// Converts captured residual coordinates or one explicit SAE, retaining signed
    /// channels and missing rows. Labels are display annotations, never offsets.
    public static func build(snapshot: SemanticSnapshot, space: FeatureSpace, indices: [Int], tokenLabels: [String]? = nil, dictionary: SparseDictionary? = nil, title: String = "Activation features") throws -> FeatureCatalog {
        try snapshot.validate(); try space.validate()
        try require(snapshot.quantity.isResidual && space.layer == snapshot.layer && space.quantity == snapshot.quantity && space.modelArtifacts == snapshot.modelArtifacts,"Feature space differs from residual capture")
        try require((1...128).contains(indices.count) && indices == indices.sorted() && Set(indices).count == indices.count && indices.allSatisfy { (0..<space.width).contains($0) },"Invalid selected feature indices")
        if let tokenLabels { try require(tokenLabels.count == snapshot.inputTokenIDs.count,"Feature token label census mismatch") }
        let width = snapshot.originalShape[2], rows: [[Double]]
        if let dictionary {
            try dictionary.validate(); try require(dictionary.space.key == space.key && dictionary.space == space && dictionary.encoder.columns == width,"SAE does not match capture/feature space")
            rows = try dictionary.encodeRows(snapshot.positions.indices.map { row in Array(snapshot.values[row*width..<(row+1)*width]).map(Double.init) },indices:indices)
        } else {
            try require(space.representation == .residualChannel && space.width == width,"Latent feature capture needs its exact SAE")
            rows = snapshot.positions.indices.map { row in indices.map { Double(snapshot.values[row*width+$0]) } }
        }
        let digest = sha256(try JSONArtifact.encode(snapshot))
        let tokens = snapshot.inputTokenIDs.enumerated().map { FeatureToken(tokenID:$0.element,display:tokenLabels?[$0.offset] ?? "#\($0.element)") }
        let records = indices.enumerated().map { column,index in FeatureRecord(id:FeatureID(modelID:space.modelID,sourceID:space.sourceID,index:index),coordinate:index,examples:[FeatureActivationExample(id:snapshot.runID,prompt:snapshot.prompt,tokens:tokens,positions:snapshot.positions,values:rows.map { $0[column] },snapshotSHA256:digest,snapshotRunID:snapshot.runID,producer:snapshot.producer,tokenDisplay:tokenLabels == nil ? "numericID":(space.origin == .synthetic ? "synthetic":"individualDecode"))],tags:[space.representation.rawValue]) }
        return try FeatureCatalog(title:title,spaces:[space],features:records,producer:"koda-residual-feature-builder-1;"+snapshot.producer)
    }
}
