import Foundation
import KodaCore

public let jspaceEstimator = "valid-target-sum;valid-source-mean;equal-prompt-mean;inclusive-self;post-block-to-final-pre-norm;v1"
func jrequireText(_ text: String, max: Int = 4096) throws { try require(!text.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty && text.utf8.count <= max,"Invalid J-space text") }
func jdigest(_ text: String) -> Bool { text.utf8.count == 64 && text.utf8.allSatisfy { (48...57).contains($0) || (97...102).contains($0) } }
func jarray<T: Decodable, K: CodingKey>(_ type: T.Type, _ c: KeyedDecodingContainer<K>, _ key: K, maximum: Int) throws -> [T] {
    var a = try c.nestedUnkeyedContainer(forKey:key), values = [T]()
    if let count = a.count { try require(count <= maximum,"J-space array exceeds element budget") }
    while !a.isAtEnd { try Task.checkCancellation(); try require(values.count < maximum,"J-space array exceeds element budget"); values.append(try a.decode(T.self)) }; return values
}

public struct JSpacePrompt: Codable, Equatable, Sendable {
    public let id: String
    public let text: String
    public let positions: [Int]?
    public init(id: String, text: String, positions: [Int]? = nil) { self.id = id; self.text = text; self.positions = positions }
    public func validate() throws {
        try jrequireText(id,max:128); try jrequireText(text,max:16384)
        if let positions { try require((1...16).contains(positions.count) && Set(positions).count == positions.count && positions.allSatisfy { (-64..<64).contains($0) },"Invalid J-space inspection positions") }
    }
}
public struct JSpaceConfiguration: Codable, Equatable, Sendable {
    public let schemaVersion: Int
    public let id: String
    public let sourceLayers: [Int]
    public let skipFirst: Int
    public let maximumTokens: Int
    public let calibration: [JSpacePrompt]
    public let inspection: [JSpacePrompt]
    public let topK: Int
    public let trackedTokenIDs: [Int]
    public init(id: String, sourceLayers: [Int], skipFirst: Int = 16, maximumTokens: Int = 32, calibration: [JSpacePrompt], inspection: [JSpacePrompt], topK: Int = 8, trackedTokenIDs: [Int] = []) throws {
        schemaVersion = 1; self.id = id; self.sourceLayers = sourceLayers; self.skipFirst = skipFirst; self.maximumTokens = maximumTokens; self.calibration = calibration; self.inspection = inspection; self.topK = topK; self.trackedTokenIDs = trackedTokenIDs; try validate()
    }
    public func validate() throws {
        try jrequireText(id,max:128)
        try require(schemaVersion == 1 && (1...4).contains(sourceLayers.count) && sourceLayers == sourceLayers.sorted() && Set(sourceLayers).count == sourceLayers.count && sourceLayers.allSatisfy { (0..<128).contains($0) },"Invalid J-space source layers/schema")
        try require((0..<63).contains(skipFirst) && (3...64).contains(maximumTokens) && maximumTokens > skipFirst+1 && (1...8).contains(calibration.count) && (1...4).contains(inspection.count) && (1...20).contains(topK) && trackedTokenIDs.count <= 16 && Set(trackedTokenIDs).count == trackedTokenIDs.count && trackedTokenIDs.allSatisfy { $0 >= 0 },"Invalid bounded J-space fit/readout settings")
        let all = calibration+inspection
        for prompt in all { try prompt.validate() }
        try require(Set(all.map(\.id)).count == all.count && Set(all.map(\.text)).count == all.count && calibration.allSatisfy { $0.positions == nil },"Calibration/inspection must be disjoint and calibration positions derive from estimator")
    }
    public static func load(from url: URL) throws -> Self {
        let data = try JSONArtifact.readData(from:url,maximumBytes:1024*1024)
        func object(_ raw: Any?, keys: Set<String>) throws -> [String:Any] {
            guard let result = raw as? [String:Any] else { throw KodaError.invalid("Expected J-space configuration object") }
            try require(Set(result.keys).isSubset(of:keys),"Unknown J-space configuration fields"); return result
        }
        let raw = try object(JSONSerialization.jsonObject(with:data),keys:["schemaVersion","id","sourceLayers","skipFirst","maximumTokens","calibration","inspection","topK","trackedTokenIDs"])
        for key in ["calibration","inspection"] { for row in raw[key] as? [Any] ?? [] { _ = try object(row,keys:["id","text","positions"]) } }
        let result = try JSONDecoder().decode(Self.self,from:data); try result.validate(); return result
    }
}
public struct JSpaceBinding: Codable, Equatable, Sendable {
    public let modelID: String
    public let artifacts: [String:String]
    public let architecture: String
    public let width: Int
    public let vocabulary: Int
    public let layerCount: Int
    public let compute: String
    public let decoder: String
    public let producer: String
    public init(modelID: String, artifacts: [String:String], architecture: String, width: Int, vocabulary: Int, layerCount: Int, compute: String, decoder: String, producer: String) {
        self.modelID = modelID; self.artifacts = artifacts; self.architecture = architecture; self.width = width; self.vocabulary = vocabulary; self.layerCount = layerCount; self.compute = compute; self.decoder = decoder; self.producer = producer
    }
    public func validate() throws {
        try jrequireText(modelID,max:256); try jrequireText(producer)
        try require(["llama","qwen2","synthetic"].contains(architecture) && (1...1024).contains(width) && (2...262144).contains(vocabulary) && (2...128).contains(layerCount) && compute == "all-real-parameters-float32;raw-text-special-tokens;nil-cache" && ["rmsnorm+tied-embedding","rmsnorm+dense-head"].contains(decoder),"Invalid J-space model/decoder contract")
        try require(!artifacts.isEmpty && artifacts.count <= 4096 && artifacts.allSatisfy { !$0.key.isEmpty && $0.key.utf8.count <= 1024 && jdigest($0.value) },"Invalid J-space model/tokenizer fingerprints")
    }
}
public struct JSpaceOperator: Codable, Equatable, Sendable {
    public let layer: Int
    public let width: Int
    public let values: [Float] // target coordinate rows, source coordinate columns
    public init(layer: Int, width: Int, values: [Float]) throws { self.layer = layer; self.width = width; self.values = values; try validate() }
    public func validate() throws { try require((0..<128).contains(layer) && (1...1024).contains(width) && values.count == width*width && values.allSatisfy(\.isFinite),"Invalid bounded J-space operator") }
    public func transport(_ input: [Double]) throws -> [Double] {
        try validate(); try require(input.count == width && input.allSatisfy(\.isFinite),"J-space source axis/value mismatch")
        let result = (0..<width).map { row in (0..<width).reduce(0.0) { $0+Double(values[row*width+$1])*input[$1] } }
        try require(result.allSatisfy(\.isFinite),"J-space transport overflow"); return result
    }
    private enum CodingKeys: String, CodingKey { case layer,width,values }
    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy:CodingKeys.self); layer = try c.decode(Int.self,forKey:.layer); width = try c.decode(Int.self,forKey:.width)
        try require((1...1024).contains(width),"J-space operator width exceeds budget")
        var a = try c.nestedUnkeyedContainer(forKey:.values), list = [Float]()
        if let count = a.count { try require(count == width*width,"J-space operator element count mismatch") }
        while !a.isAtEnd { try Task.checkCancellation(); try require(list.count < width*width,"J-space operator exceeds element budget"); list.append(try a.decode(Float.self)) }
        values = list; try validate()
    }
    public static func mean(_ samples: [[Self]]) throws -> [Self] {
        try require((1...8).contains(samples.count) && !(samples.first?.isEmpty ?? true),"Missing J-space prompt matrices")
        let first = samples[0]
        try require(samples.allSatisfy { $0.map(\.layer) == first.map(\.layer) && $0.map(\.width) == first.map(\.width) },"J-space averaging matrix identity mismatch")
        return try first.indices.map { index in
            var sum = [Float](repeating:0,count:first[index].values.count)
            for sample in samples { try sample[index].validate(); for j in sum.indices { sum[j] += sample[index].values[j] } }
            return try Self(layer:first[index].layer,width:first[index].width,values:sum.map { $0/Float(samples.count) })
        }
    }
}
public struct JSpaceLens: Codable, Equatable, Sendable {
    public let schemaVersion: Int
    public let method: String
    public let runID: String
    public let binding: JSpaceBinding
    public let targetLayer: Int
    public let skipFirst: Int
    public let maximumTokens: Int
    public let promptCount: Int
    public let operators: [JSpaceOperator]
    public init(runID: String = UUID().uuidString, binding: JSpaceBinding, skipFirst: Int, maximumTokens: Int, promptCount: Int, operators: [JSpaceOperator]) throws {
        schemaVersion = 1; method = jspaceEstimator; self.runID = runID; self.binding = binding; targetLayer = binding.layerCount-1; self.skipFirst = skipFirst; self.maximumTokens = maximumTokens; self.promptCount = promptCount; self.operators = operators; try validate()
    }
    public func validate() throws {
        try binding.validate()
        try require(schemaVersion == 1 && method == jspaceEstimator && UUID(uuidString:runID) != nil && targetLayer == binding.layerCount-1 && (1...8).contains(promptCount) && (0..<63).contains(skipFirst) && maximumTokens > skipFirst+1 && maximumTokens <= 64 && (1...4).contains(operators.count),"Invalid fitted J-space lens")
        try require(operators.map(\.layer) == operators.map(\.layer).sorted() && Set(operators.map(\.layer)).count == operators.count && operators.allSatisfy { $0.layer < targetLayer && $0.width == binding.width } && operators.count*binding.width*binding.width <= 2_097_152,"J-space source/target/memory mismatch")
        for op in operators { try op.validate() }
    }
    public var fingerprint: String { get throws { sha256(try JSONArtifact.encode(self)) } }
    public func writeNew(to url: URL) throws { try validate(); try require(JSONArtifact.encode(self).count <= 64*1024*1024,"Lens exceeds JSON budget"); try JSONArtifact.writeNew(self,to:url) }
    public static func load(from url: URL) throws -> Self { let value = try JSONDecoder().decode(Self.self,from:JSONArtifact.readData(from:url,maximumBytes:64*1024*1024)); try value.validate(); return value }
    private enum CodingKeys: String, CodingKey { case schemaVersion,method,runID,binding,targetLayer,skipFirst,maximumTokens,promptCount,operators }
    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy:CodingKeys.self)
        schemaVersion = try c.decode(Int.self,forKey:.schemaVersion); method = try c.decode(String.self,forKey:.method); runID = try c.decode(String.self,forKey:.runID); binding = try c.decode(JSpaceBinding.self,forKey:.binding); targetLayer = try c.decode(Int.self,forKey:.targetLayer); skipFirst = try c.decode(Int.self,forKey:.skipFirst); maximumTokens = try c.decode(Int.self,forKey:.maximumTokens); promptCount = try c.decode(Int.self,forKey:.promptCount); operators = try jarray(JSpaceOperator.self,c,.operators,maximum:4)
    }
}
