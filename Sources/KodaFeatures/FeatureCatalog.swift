import Foundation
import KodaCore
import KodaTracing

func featureText(_ value: String, maximum: Int = 4096, empty: Bool = false) throws {
    try require(value.utf8.count <= maximum && (empty || !value.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty),"Invalid bounded feature text")
}
func featureDigest(_ value: String) -> Bool { value.utf8.count == 64 && value.utf8.allSatisfy { (48...57).contains($0) || (97...102).contains($0) } }

public struct FeatureID: Codable, Hashable, Sendable, Identifiable {
    public let modelID: String
    public let sourceID: String
    public let index: String
    public var id: Self { self }
    public var spaceKey: String { Data(modelID.utf8).base64EncodedString()+"."+Data(sourceID.utf8).base64EncodedString() }
    public var stableKey: String { spaceKey+"."+Data(index.utf8).base64EncodedString() }
    public init(modelID: String, sourceID: String, index: String) { self.modelID = modelID; self.sourceID = sourceID; self.index = index }
    public init(modelID: String, sourceID: String, index: Int) { self.init(modelID:modelID,sourceID:sourceID,index:String(index)) }
    public func validate() throws { try featureText(modelID,maximum:256); try featureText(sourceID,maximum:256); try featureText(index,maximum:256) }
    public static func orderedBefore(_ a: Self, _ b: Self) -> Bool {
        for (left,right) in zip([a.modelID,a.sourceID,a.index],[b.modelID,b.sourceID,b.index]) { if !exact(left,right) { return left.utf8.lexicographicallyPrecedes(right.utf8) } }; return false
    }
    public static func exact(_ a: String, _ b: String) -> Bool { a.utf8.elementsEqual(b.utf8) }
    public static func == (a: Self, b: Self) -> Bool { exact(a.modelID,b.modelID) && exact(a.sourceID,b.sourceID) && exact(a.index,b.index) }
    public func hash(into hasher: inout Hasher) { hasher.combine(stableKey) }
}
public enum FeatureRepresentation: String, Codable, Sendable { case residualChannel, saeLatent }
public enum FeatureOrigin: String, Codable, Sendable { case synthetic, modelCapture, supplied }
public struct FeatureSpace: Codable, Equatable, Sendable {
    public let modelID: String
    public let sourceID: String
    public let modelArtifacts: [String:String]
    public let layer: Int
    public let quantity: SemanticQuantity
    public let width: Int
    public let representation: FeatureRepresentation
    public let dictionarySHA256: String?
    public let origin: FeatureOrigin
    public let attribution: String
    public var key: String { FeatureID(modelID:modelID,sourceID:sourceID,index:0).spaceKey }
    public init(modelID: String, sourceID: String, modelArtifacts: [String:String], layer: Int, quantity: SemanticQuantity, width: Int, representation: FeatureRepresentation, dictionarySHA256: String? = nil, origin: FeatureOrigin, attribution: String) {
        self.modelID = modelID; self.sourceID = sourceID; self.modelArtifacts = modelArtifacts; self.layer = layer; self.quantity = quantity; self.width = width; self.representation = representation; self.dictionarySHA256 = dictionarySHA256; self.origin = origin; self.attribution = attribution
    }
    public func validate() throws {
        try FeatureID(modelID:modelID,sourceID:sourceID,index:0).validate(); try featureText(attribution,maximum:8192)
        try require((0..<1024).contains(layer) && quantity.isResidual && (1...1_048_576).contains(width),"Feature space requires explicit residual coordinates and bounded width")
        try require(!modelArtifacts.isEmpty && modelArtifacts.count <= 4096 && modelArtifacts.allSatisfy { !$0.key.isEmpty && $0.key.utf8.count <= 1024 && featureDigest($0.value) },"Invalid feature model identity")
        try require(representation == .saeLatent ? dictionarySHA256.map(featureDigest) == true:dictionarySHA256 == nil,"Feature dictionary identity mismatch")
    }
}

/// A hypothesis/label with explicit authorship. It is never a causal conclusion.
public struct FeatureExplanation: Codable, Equatable, Sendable, Identifiable {
    public let id: String
    public let text: String
    public let author: String
    public let method: String // human, modelGenerated, or synthetic
    public let reference: String?
    public let licenseID: String?
    public let citation: String?
    public let evidenceExampleIDs: [String]
    public init(id: String = UUID().uuidString, text: String, author: String, method: String, reference: String? = nil, licenseID: String? = nil, citation: String? = nil, evidenceExampleIDs: [String] = []) { self.id = id; self.text = text; self.author = author; self.method = method; self.reference = reference; self.licenseID = licenseID; self.citation = citation; self.evidenceExampleIDs = evidenceExampleIDs }
    func validate(exampleIDs: Set<String>) throws {
        try featureText(id,maximum:128); try featureText(text); try featureText(author,maximum:256)
        try require(["human","modelGenerated","synthetic","external","unknown"].contains(method) && evidenceExampleIDs.count <= 64 && Set(evidenceExampleIDs).count == evidenceExampleIDs.count && Set(evidenceExampleIDs).isSubset(of:exampleIDs),"Invalid explanation method/evidence")
        if let reference { try featureText(reference,maximum:2048) }
        if let licenseID { try featureText(licenseID,maximum:256) }; if let citation { try featureText(citation) }
    }
}
public struct FeatureToken: Codable, Equatable, Sendable {
    public let tokenID: Int
    public let display: String
    public init(tokenID: Int, display: String) { self.tokenID = tokenID; self.display = display }
}
public struct FeatureActivationExample: Codable, Equatable, Sendable, Identifiable {
    public let id: String
    public let prompt: String
    public let tokens: [FeatureToken]
    public let positions: [Int]
    public let values: [Double]
    public let snapshotSHA256: String
    public let snapshotRunID: String
    public let producer: String
    public let tokenDisplay: String // individualDecode, numericID, or synthetic
    public init(id: String, prompt: String, tokens: [FeatureToken], positions: [Int], values: [Double], snapshotSHA256: String, snapshotRunID: String, producer: String, tokenDisplay: String) {
        self.id = id; self.prompt = prompt; self.tokens = tokens; self.positions = positions; self.values = values; self.snapshotSHA256 = snapshotSHA256; self.snapshotRunID = snapshotRunID; self.producer = producer; self.tokenDisplay = tokenDisplay
    }
    public var peakMagnitude: Double { values.map(abs).max() ?? 0 }
    public func value(at position: Int) -> Double? { positions.firstIndex(of:position).map { values[$0] } }
    func validate() throws {
        try featureText(id,maximum:128); try featureText(prompt,maximum:16384); try featureText(producer,maximum:4096)
        try require(featureDigest(snapshotSHA256) && UUID(uuidString:snapshotRunID) != nil && ["individualDecode","numericID","synthetic"].contains(tokenDisplay),"Invalid activation example provenance")
        try require((1...256).contains(tokens.count) && tokens.allSatisfy { $0.tokenID >= 0 && $0.display.utf8.count <= 4096 } && !positions.isEmpty && positions.count <= tokens.count && positions == positions.sorted() && Set(positions).count == positions.count && positions.allSatisfy { tokens.indices.contains($0) } && values.count == positions.count && values.allSatisfy(\.isFinite),"Invalid token/activation alignment")
    }
}
public struct FeatureRecord: Codable, Equatable, Sendable, Identifiable {
    public let id: FeatureID
    public let coordinate: Int? // explicit numerical binding; opaque ID is never parsed
    public let explanations: [FeatureExplanation]
    public let examples: [FeatureActivationExample]
    public let tags: [String]
    public init(id: FeatureID, coordinate: Int? = nil, explanations: [FeatureExplanation] = [], examples: [FeatureActivationExample] = [], tags: [String] = []) { self.id = id; self.coordinate = coordinate; self.explanations = explanations; self.examples = examples; self.tags = tags }
    public var peakMagnitude: Double { examples.map(\.peakMagnitude).max() ?? 0 }
    func validate(space: FeatureSpace) throws {
        try id.validate(); try require(id.spaceKey == space.key && explanations.count <= 32 && examples.count <= 64 && tags.count <= 32 && Set(tags).count == tags.count,"Invalid feature bounds/space")
        if let coordinate { try require((0..<space.width).contains(coordinate),"Feature coordinate outside space") }
        try require(Set(examples.map(\.id)).count == examples.count && Set(explanations.map(\.id)).count == explanations.count,"Duplicate feature evidence/label identity")
        for tag in tags { try featureText(tag,maximum:128) }
        for example in examples { try example.validate(); if space.representation == .saeLatent { try require(example.values.allSatisfy { $0 >= 0 },"ReLU SAE latents must be nonnegative") } }
        for explanation in explanations { try explanation.validate(exampleIDs:Set(examples.map(\.id))) }
    }
}
public struct FeatureCollection: Codable, Equatable, Sendable, Identifiable {
    public let id: String
    public let name: String
    public let notes: String
    public let features: [FeatureID]
    public let notesByFeature: [String:String]
    public init(id: String = UUID().uuidString, name: String, notes: String = "", features: [FeatureID], notesByFeature: [String:String] = [:]) { self.id = id; self.name = name; self.notes = notes; self.features = features; self.notesByFeature = notesByFeature }
    public func adding(_ feature: FeatureID, note: String? = nil) -> Self {
        var annotations = notesByFeature; if let note { annotations[feature.stableKey] = note }
        return Self(id:id,name:name,notes:notes,features:features.contains(feature) ? features:features+[feature],notesByFeature:annotations)
    }
    public func removing(_ feature: FeatureID) -> Self {
        var annotations = notesByFeature; annotations.removeValue(forKey:feature.stableKey)
        return Self(id:id,name:name,notes:notes,features:features.filter { $0 != feature },notesByFeature:annotations)
    }
}
public struct FeatureCatalog: Codable, Equatable, Sendable {
    public static let maximumJSONBytes = 16*1024*1024
    public let schemaVersion: Int
    public let catalogID: String
    public let title: String
    public let spaces: [FeatureSpace]
    public let features: [FeatureRecord]
    public let collections: [FeatureCollection]
    public let producer: String
    public init(catalogID: String = UUID().uuidString, title: String, spaces: [FeatureSpace], features: [FeatureRecord], collections: [FeatureCollection] = [], producer: String = "koda-feature-catalog-1") throws {
        schemaVersion = 1; self.catalogID = catalogID; self.title = title; self.spaces = spaces; self.features = features; self.collections = collections; self.producer = producer; try validate()
    }
    public func validate() throws {
        try featureText(title,maximum:256); try featureText(producer,maximum:4096)
        try require(schemaVersion == 1 && UUID(uuidString:catalogID) != nil && (1...32).contains(spaces.count) && (1...4096).contains(features.count) && collections.count <= 256,"Invalid bounded feature catalog")
        try require(Set(spaces.map(\.key)).count == spaces.count && Set(features.map(\.id)).count == features.count && Set(collections.map(\.id)).count == collections.count,"Duplicate catalog identity")
        for space in spaces { try space.validate() }
        let sourceMap = Dictionary(uniqueKeysWithValues:spaces.map { ($0.key,$0) })
        // A reused capture ID must retain exactly the same source/token evidence.
        var examples = [String:FeatureActivationExample]()
        var totalTokens = 0
        for feature in features {
            try Task.checkCancellation()
            guard let space = sourceMap[feature.id.spaceKey] else { throw KodaError.invalid("Feature references missing space") }
            try feature.validate(space:space)
            for example in feature.examples {
                totalTokens += example.tokens.count; try require(totalTokens <= 262144,"Catalog token evidence budget exceeded")
                let key = feature.id.spaceKey+":"+example.id
                if let previous = examples[key] {
                    try require(previous.prompt == example.prompt && previous.tokens == example.tokens && previous.positions == example.positions && previous.snapshotSHA256 == example.snapshotSHA256 && previous.snapshotRunID == example.snapshotRunID && previous.producer == example.producer && previous.tokenDisplay == example.tokenDisplay,"Shared capture identity has conflicting evidence")
                } else { examples[key] = example }
            }
        }
        let ids = Set(features.map(\.id))
        for collection in collections {
            try featureText(collection.id,maximum:128); try featureText(collection.name,maximum:256); try featureText(collection.notes,empty:true)
            try require(collection.features.count <= 4096 && Set(collection.features).count == collection.features.count && Set(collection.features).isSubset(of:ids),"Collection has duplicate/missing features")
            try require(Set(collection.notesByFeature.keys).isSubset(of:Set(collection.features.map(\.stableKey))),"Collection note references nonmember")
            for note in collection.notesByFeature.values { try featureText(note,empty:true) }
        }
    }
    public func search(_ query: String, modelID: String? = nil, sourceID: String? = nil, collectionID: String? = nil, limit: Int = 100) throws -> [FeatureRecord] {
        try validate(); try featureText(query,maximum:512,empty:true); try require((1...4096).contains(limit),"Invalid feature search limit")
        let needle = query.trimmingCharacters(in:.whitespacesAndNewlines)
        let members: Set<FeatureID>?
        if let collectionID { guard let collection = collections.first(where: { $0.id == collectionID }) else { throw KodaError.invalid("Unknown collection") }; members = Set(collection.features) } else { members = nil }
        return Array(features.filter { feature in
            (modelID == nil || FeatureID.exact(feature.id.modelID,modelID!)) && (sourceID == nil || FeatureID.exact(feature.id.sourceID,sourceID!)) && (members == nil || members!.contains(feature.id)) && (needle.isEmpty || ([feature.id.modelID,feature.id.sourceID,feature.id.index]+feature.tags+feature.explanations.map(\.text)).contains { $0.range(of:needle,options:.caseInsensitive,locale:Locale(identifier:"en_US_POSIX")) != nil })
        }.sorted { FeatureID.orderedBefore($0.id,$1.id) }.prefix(limit))
    }
    public func addingCollection(_ collection: FeatureCollection) throws -> Self {
        try require(!collections.contains { $0.id == collection.id },"Collection ID already exists")
        return try Self(catalogID:catalogID,title:title,spaces:spaces,features:features,collections:collections+[collection],producer:producer)
    }
    public func updatingCollection(_ collection: FeatureCollection) throws -> Self {
        try require(collections.contains { $0.id == collection.id },"Unknown collection ID")
        return try Self(catalogID:catalogID,title:title,spaces:spaces,features:features,collections:collections.map { $0.id == collection.id ? collection:$0 },producer:producer)
    }
    public func addingExplanation(_ explanation: FeatureExplanation, to featureID: FeatureID) throws -> Self {
        try require(features.contains { $0.id == featureID },"Unknown feature for explanation")
        let records = features.map { record in record.id == featureID ? FeatureRecord(id:record.id,coordinate:record.coordinate,explanations:record.explanations+[explanation],examples:record.examples,tags:record.tags):record }
        return try Self(catalogID:catalogID,title:title,spaces:spaces,features:records,collections:collections,producer:producer)
    }
    public func encodedData() throws -> Data { try validate(); let data = try JSONArtifact.encode(self); try require(data.count <= Self.maximumJSONBytes,"Catalog exceeds 16 MiB"); return data }
    public func writeNew(to url: URL) throws { _ = try encodedData(); try JSONArtifact.writeNew(self,to:url) }
    public static func load(from url: URL) throws -> Self { let result = try JSONDecoder().decode(Self.self,from:JSONArtifact.readData(from:url,maximumBytes:maximumJSONBytes)); try result.validate(); return result }
}

private func featureArray<T: Decodable, K: CodingKey>(_ type: T.Type, in container: KeyedDecodingContainer<K>, key: K, maximum: Int) throws -> [T] {
    var list = try container.nestedUnkeyedContainer(forKey:key), result = [T]()
    if let count = list.count { try require(count <= maximum,"Feature array exceeds element budget") }
    while !list.isAtEnd { try Task.checkCancellation(); try require(result.count < maximum,"Feature array exceeds element budget"); result.append(try list.decode(T.self)) }; return result
}
extension FeatureCatalog {
    private enum CodingKeys: String, CodingKey { case schemaVersion,catalogID,title,spaces,features,collections,producer }
    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy:CodingKeys.self)
        schemaVersion = try c.decode(Int.self,forKey:.schemaVersion); catalogID = try c.decode(String.self,forKey:.catalogID); title = try c.decode(String.self,forKey:.title); producer = try c.decode(String.self,forKey:.producer)
        spaces = try featureArray(FeatureSpace.self,in:c,key:.spaces,maximum:32)
        features = try featureArray(FeatureRecord.self,in:c,key:.features,maximum:4096)
        collections = try featureArray(FeatureCollection.self,in:c,key:.collections,maximum:256)
    }
}
extension FeatureRecord {
    private enum CodingKeys: String, CodingKey { case id,coordinate,explanations,examples,tags }
    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy:CodingKeys.self)
        id = try c.decode(FeatureID.self,forKey:.id); coordinate = try c.decodeIfPresent(Int.self,forKey:.coordinate)
        explanations = try featureArray(FeatureExplanation.self,in:c,key:.explanations,maximum:32)
        examples = try featureArray(FeatureActivationExample.self,in:c,key:.examples,maximum:64)
        tags = try featureArray(String.self,in:c,key:.tags,maximum:32)
    }
}
extension FeatureActivationExample {
    private enum CodingKeys: String, CodingKey { case id,prompt,tokens,positions,values,snapshotSHA256,snapshotRunID,producer,tokenDisplay }
    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy:CodingKeys.self)
        id = try c.decode(String.self,forKey:.id); prompt = try c.decode(String.self,forKey:.prompt)
        snapshotSHA256 = try c.decode(String.self,forKey:.snapshotSHA256); snapshotRunID = try c.decode(String.self,forKey:.snapshotRunID); producer = try c.decode(String.self,forKey:.producer); tokenDisplay = try c.decode(String.self,forKey:.tokenDisplay)
        tokens = try featureArray(FeatureToken.self,in:c,key:.tokens,maximum:256); positions = try featureArray(Int.self,in:c,key:.positions,maximum:256); values = try featureArray(Double.self,in:c,key:.values,maximum:256)
    }
}
