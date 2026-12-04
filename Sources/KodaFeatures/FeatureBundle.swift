import Foundation
import KodaCore
import KodaTracing

public enum FeatureBundle {
    public struct Manifest: Codable, Sendable {
        public let schemaVersion: Int
        public let catalogSHA256: String
        public let snapshots: [String:String] // canonical snapshot digest -> file digest
        public let dictionaries: [String:String] // parameter digest -> file digest
    }
    public static func writeNew(catalog: FeatureCatalog, snapshots: [SemanticSnapshot], dictionaries: [SparseDictionary] = [], to directory: URL) throws {
        let stage = try StagingDirectory(destination:directory,kind:"feature-bundle"); defer { stage.cleanup() }
        try catalog.writeNew(to:stage.url.appendingPathComponent("catalog.json"))
        try require(snapshots.count <= 64 && dictionaries.count <= 32,"Feature bundle source budget exceeded")
        var snapshotHashes = [String:String](), dictionaryHashes = [String:String](), bytes = try JSONArtifact.encode(catalog).count
        func save<T: Encodable>(_ value: T, name: String) throws -> String {
            let data = try JSONArtifact.encode(value); bytes += data.count
            try require(bytes <= 80*1024*1024,"Feature bundle exceeds 80 MiB")
            let url = stage.url.appendingPathComponent(name); try JSONArtifact.writeNew(value,to:url); return sha256(data)
        }
        for snapshot in snapshots {
            try snapshot.validate(); let hash = sha256(try JSONArtifact.encode(snapshot))
            try require(snapshotHashes[hash] == nil,"Duplicate feature bundle snapshot")
            snapshotHashes[hash] = try save(snapshot,name:"snapshots/\(hash).json")
        }
        for dictionary in dictionaries {
            try dictionary.validate(); let hash = dictionary.space.dictionarySHA256!
            try require(dictionaryHashes[hash] == nil,"Duplicate feature bundle dictionary")
            dictionaryHashes[hash] = try save(dictionary,name:"dictionaries/\(hash).json")
        }
        let manifest = Manifest(schemaVersion:1,catalogSHA256:try sha256(JSONArtifact.encode(catalog)),snapshots:snapshotHashes,dictionaries:dictionaryHashes)
        try JSONArtifact.writeNew(manifest,to:stage.url.appendingPathComponent("manifest.json"))
        _ = try load(from:stage.url); try stage.publish()
    }
    /// Recomputes every saved feature activation from its source snapshot and SAE.
    /// This is offline evidence replay, not model inference or authenticity proof.
    public static func load(from directory: URL) throws -> FeatureCatalog {
        let manifest = try JSONDecoder().decode(Manifest.self,from:JSONArtifact.readData(from:directory.appendingPathComponent("manifest.json"),maximumBytes:1024*1024))
        try require(manifest.schemaVersion == 1 && featureDigest(manifest.catalogSHA256) && manifest.snapshots.count <= 64 && manifest.dictionaries.count <= 32 && (Array(manifest.snapshots)+Array(manifest.dictionaries)).allSatisfy { featureDigest($0.key) && featureDigest($0.value) },"Invalid feature bundle manifest")
        let catalogURL = directory.appendingPathComponent("catalog.json")
        try require(sha256(JSONArtifact.readData(from:catalogURL,maximumBytes:FeatureCatalog.maximumJSONBytes)) == manifest.catalogSHA256,"Feature catalog bytes changed")
        let catalog = try FeatureCatalog.load(from:catalogURL)
        let expectedSnapshots = Set(catalog.features.flatMap(\.examples).map(\.snapshotSHA256))
        let expectedDictionaries = Set(catalog.spaces.compactMap(\.dictionarySHA256))
        try require(Set(manifest.snapshots.keys) == expectedSnapshots && Set(manifest.dictionaries.keys) == expectedDictionaries,"Feature bundle source census mismatch")
        var snapshots = [String:SemanticSnapshot](), dictionaries = [String:SparseDictionary](), bytes = try JSONArtifact.encode(catalog).count
        func read(_ path: String, hash: String) throws -> Data {
            let url = directory.appendingPathComponent(path), data = try JSONArtifact.readData(from:url,maximumBytes:48*1024*1024)
            bytes += data.count; try require(bytes <= 80*1024*1024 && sha256(data) == hash,"Feature source bytes changed or exceed budget"); return data
        }
        for (hash,fileHash) in manifest.snapshots {
            let snapshot = try JSONDecoder().decode(SemanticSnapshot.self,from:read("snapshots/\(hash).json",hash:fileHash))
            try snapshot.validate(); try require(sha256(JSONArtifact.encode(snapshot)) == hash,"Feature snapshot canonical identity mismatch"); snapshots[hash] = snapshot
        }
        for (hash,fileHash) in manifest.dictionaries {
            let dictionary = try JSONDecoder().decode(SparseDictionary.self,from:read("dictionaries/\(hash).json",hash:fileHash))
            try dictionary.validate(); try require(dictionary.space.dictionarySHA256 == hash,"Feature dictionary identity mismatch"); dictionaries[hash] = dictionary
        }
        let spaces = Dictionary(uniqueKeysWithValues:catalog.spaces.map { ($0.key,$0) })
        var groups = [String:[(FeatureRecord,FeatureActivationExample)]]()
        for record in catalog.features {
            for example in record.examples { groups[record.id.spaceKey+":"+example.snapshotSHA256,default:[]].append((record,example)) }
        }
        var work = 0
        for group in groups.values {
            try Task.checkCancellation()
            let first = group[0], space = spaces[first.0.id.spaceKey]!, snapshot = snapshots[first.1.snapshotSHA256]!
            try require(group.allSatisfy { $0.0.coordinate != nil } && Set(group.map { $0.0.coordinate! }).count == group.count,"Bundle needs unique explicit coordinates per capture/space")
            let sorted = group.sorted { $0.0.coordinate! < $1.0.coordinate! }
            let labels = first.1.tokenDisplay == "numericID" ? nil:first.1.tokens.map(\.display)
            let dictionary = space.dictionarySHA256.flatMap { dictionaries[$0] }
            if dictionary != nil { work += snapshot.positions.count*group.count*snapshot.originalShape[2]; try require(work <= 268_435_456,"Feature bundle SAE replay work budget exceeded") }
            let rebuilt = try FeatureCatalogBuilder.build(snapshot:snapshot,space:space,indices:sorted.map { $0.0.coordinate! },tokenLabels:labels,dictionary:dictionary)
            for (record,(_,example)) in zip(rebuilt.features,sorted) {
                let actual = record.examples[0]
                try require(actual.id == example.id && actual.snapshotRunID == example.snapshotRunID && actual.prompt == example.prompt && actual.tokens == example.tokens && actual.positions == example.positions && actual.values == example.values && actual.producer == example.producer && actual.tokenDisplay == example.tokenDisplay,"Feature activation does not replay from source evidence")
            }
        }
        return catalog
    }
}
