import Foundation
import KodaCore
import KodaTracing

public enum FeatureFixtures {
    public struct Demo: Sendable {
        public let catalog: FeatureCatalog
        public let snapshot: SemanticSnapshot
        public let dictionary: SparseDictionary
    }
    /// Independently authored untrained values, labels and SAE. No external data.
    public static func demo() throws -> Demo {
        let hashes = ["untrained-fixture":sha256(Data("Koda independent four-coordinate feature fixture 1".utf8))]
        let labels = ["Copper"," kettle"," beside"," a"," blue"," cup","."]
        let values: [Float] = [2,0,-1,0, 1,2,0,-1, 0,-1,1,0, 0,0,0,0, -2,0,1,2, -1,2,0,1, 0,0,-1,0]
        let snapshot = try SemanticSnapshot(modelArtifacts:hashes,producer:"koda-synthetic-feature-fixture-1",modelType:"llama",layer:0,quantity:.residualPostAttention,source:"runtime-norm-input",prompt:labels.joined(),inputTokenIDs:Array(101...107),originalShape:[1,7,4],dtype:"float32",positions:Array(0..<7),values:values)
        let channelSpace = FeatureSpace(modelID:"koda/untrained-demo",sourceID:"layer-0-post-attention-channels",modelArtifacts:hashes,layer:0,quantity:.residualPostAttention,width:4,representation:.residualChannel,origin:.synthetic,attribution:"Independently authored Koda synthetic fixture; untrained values, not model evidence.")
        let channels = try FeatureCatalogBuilder.build(snapshot:snapshot,space:channelSpace,indices:[0,1,2,3],tokenLabels:labels)
        let encoder = try Matrix(rows:4,columns:4,values:[1,0,0,0, -1,0,0,0, 0,1,0,0, 0,0,1,1])
        let decoder = try Matrix(rows:4,columns:4,values:[1,-1,0,0, 0,0,1,0, 0,0,0,0.5, 0,0,0,0.5])
        let bias = [Double](repeating:0,count:4)
        let hash = try SparseDictionary.parameterDigest(encoder:encoder,decoder:decoder,encoderBias:bias,decoderBias:bias)
        let latentSpace = FeatureSpace(modelID:channelSpace.modelID,sourceID:"layer-0-demo-relu-sae",modelArtifacts:hashes,layer:0,quantity:.residualPostAttention,width:4,representation:.saeLatent,dictionarySHA256:hash,origin:.synthetic,attribution:"Koda hand-authored ReLU dictionary; not a trained SAE or external model asset.")
        let dictionary = try SparseDictionary(space:latentSpace,encoder:encoder,decoder:decoder,encoderBias:bias,decoderBias:bias,attribution:latentSpace.attribution)
        let latents = try FeatureCatalogBuilder.build(snapshot:snapshot,space:latentSpace,indices:[0,1,2,3],tokenLabels:labels,dictionary:dictionary)
        let features = (channels.features+latents.features).map { record in
            FeatureRecord(id:record.id,coordinate:record.coordinate,explanations:[FeatureExplanation(text:"Synthetic \(record.id.sourceID.contains("sae") ? "latent":"coordinate") \(record.id.index): inspect the hand-authored token values.",author:"Koda fixture",method:"synthetic",evidenceExampleIDs:[snapshot.runID])],examples:record.examples,tags:record.tags+["demo"])
        }
        let collection = FeatureCollection(name:"Signed channels",notes:"Demonstrates negative values and source-bound identities.",features:channels.features.map(\.id))
        let catalog = try FeatureCatalog(title:"Koda feature laboratory · synthetic",spaces:[channelSpace,latentSpace],features:features,collections:[collection])
        return Demo(catalog:catalog,snapshot:snapshot,dictionary:dictionary)
    }
}
