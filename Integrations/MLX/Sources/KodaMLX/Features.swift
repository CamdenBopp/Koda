import Foundation
import Koda

extension NativeExperiment {
    /// Observe real residual coordinates and export an offline replayable catalog.
    /// An optional dictionary must bind exactly this model/site and its own bytes.
    public static func captureFeatures(directory: URL, modelID: String, sourceID: String, quantity: SemanticQuantity, layer: Int, prompt: String, indices: [Int], dictionary: SparseDictionary? = nil, output: URL) async throws -> FeatureCatalog {
        try require(quantity.isResidual && (1...128).contains(indices.count) && indices == indices.sorted() && Set(indices).count == indices.count,"Feature capture needs sorted unique residual coordinates")
        try FeatureID(modelID:modelID,sourceID:sourceID,index:0).validate()
        let stage = try StagingDirectory(destination:output,kind:"native-feature-capture"); defer { stage.cleanup() }
        let capture = try await captureSemantic(directory:directory,quantity:quantity,layer:layer,prompt:prompt,includeTokenDisplays:true)
        let space: FeatureSpace
        if let dictionary {
            try dictionary.validate(); space = dictionary.space
            try require(FeatureID.exact(space.modelID,modelID) && FeatureID.exact(space.sourceID,sourceID) && space.origin == .modelCapture,"SAE space differs from native feature request")
        } else {
            space = FeatureSpace(modelID:modelID,sourceID:sourceID,modelArtifacts:capture.snapshot.modelArtifacts,layer:layer,quantity:quantity,width:capture.snapshot.originalShape[2],representation:.residualChannel,origin:.modelCapture,attribution:"Local model \(modelID). Activation observations by Koda; model and input-data licenses remain separate. Coordinates are not trained SAE features or semantic concepts.")
        }
        let catalog = try FeatureCatalogBuilder.build(snapshot:capture.snapshot,space:space,indices:indices,tokenLabels:capture.tokenDisplays,dictionary:dictionary,title:"\(modelID) · observed features")
        try FeatureBundle.writeNew(catalog:catalog,snapshots:[capture.snapshot],dictionaries:dictionary.map { [$0] } ?? [],to:stage.url.appendingPathComponent("bundle"))
        try capture.writeNew(to:stage.url.appendingPathComponent("capture.json"))
        struct Manifest: Encodable { let schemaVersion = 1; let captureSHA256: String; let bundleManifestSHA256: String }
        try JSONArtifact.writeNew(Manifest(captureSHA256:ArtifactHash.file(stage.url.appendingPathComponent("capture.json")),bundleManifestSHA256:ArtifactHash.file(stage.url.appendingPathComponent("bundle/manifest.json"))),to:stage.url.appendingPathComponent("manifest.json"))
        try stage.publish(); return catalog
    }
}
