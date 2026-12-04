import Foundation
import KodaCore
import KodaTracing
import KodaEvaluation

public enum CausalSplit: String, Codable, Sendable { case discovery, audit }
public enum CausalSiteKind: String, Codable, Hashable, Sendable { case linear, attentionContext }
public struct CausalSite: Codable, Hashable, Sendable {
    public let id: String
    public let kind: CausalSiteKind
    public let path: String?
    public let invocation: Int?
    public let layer: Int?
    public init(id: String, path: String, invocation: Int = 1) { self.id = id; kind = .linear; self.path = path; self.invocation = invocation; layer = nil }
    public init(id: String, attentionLayer: Int) { self.id = id; kind = .attentionContext; path = nil; invocation = nil; layer = attentionLayer }
    public func validate() throws {
        try require(!id.isEmpty && id.utf8.count <= 128 && !id.contains("/"),"Invalid causal site ID")
        switch kind {
        case .linear:
            guard let path, let invocation else { throw KodaError.invalid("Missing Linear call selector") }
            try InvocationSelection(path:path,invocation:invocation).validate(); try require(layer == nil,"Ambiguous causal site")
        case .attentionContext: try require(path == nil && invocation == nil && layer.map { (0..<1024).contains($0) } == true,"Invalid attention-context layer")
        }
    }
}
public struct CausalPair: Codable, Equatable, Sendable {
    public let id: String
    public let split: CausalSplit
    public let cleanPrompt: String
    public let corruptedPrompt: String
    public let continuation: String
    public let alignment: [InvocationTokenAlignment]
    public init(id: String, split: CausalSplit, cleanPrompt: String, corruptedPrompt: String, continuation: String, alignment: [InvocationTokenAlignment]) {
        self.id = id; self.split = split; self.cleanPrompt = cleanPrompt; self.corruptedPrompt = corruptedPrompt; self.continuation = continuation; self.alignment = alignment
    }
}
public struct PreservationProbe: Codable, Equatable, Sendable {
    public let sample: EvaluationCase
    public let alignment: [InvocationTokenAlignment]
    public init(sample: EvaluationCase, alignment: [InvocationTokenAlignment]) { self.sample = sample; self.alignment = alignment }
}
public struct CausalSweepConfiguration: Codable, Equatable, Sendable {
    public let schemaVersion: Int
    public let id: String
    public let sites: [CausalSite]
    public let pairs: [CausalPair]
    public let preservation: [PreservationProbe]
    public let scoring: ScoringSettings
    public let seed: UInt64
    public let numerics: CausalNumericPolicy?
    public let selectionPolicy: CausalSelectionPolicy?
    public var resolvedNumerics: CausalNumericPolicy { numerics ?? .rowwiseFloat32 }
    public var usesVersion2: Bool { numerics != nil || selectionPolicy != nil }
    public init(id: String, sites: [CausalSite], pairs: [CausalPair], preservation: [PreservationProbe], scoring: ScoringSettings = ScoringSettings(), seed: UInt64 = 42, numerics: CausalNumericPolicy? = .batchedFloat32, selectionPolicy: CausalSelectionPolicy? = nil) {
        schemaVersion = 1; self.id = id; self.sites = sites; self.pairs = pairs; self.preservation = preservation; self.scoring = scoring; self.seed = seed; self.numerics = numerics; self.selectionPolicy = selectionPolicy
    }
    public func validate() throws {
        try scoring.validate(); try selectionPolicy?.validate()
        try require(schemaVersion == 1 && !id.isEmpty && id.utf8.count <= 128 && scoring.mode == .fullContinuation,"Invalid causal sweep configuration")
        try require((1...32).contains(sites.count) && Set(sites.map(\.id)).count == sites.count && Set(sites).count == sites.count,"Invalid/duplicate sweep sites")
        for site in sites { try site.validate() }
        try require(Set(sites.map { "\($0.kind.rawValue)/\($0.path ?? "")/\($0.invocation ?? 0)/\($0.layer ?? -1)" }).count == sites.count,"Duplicate physical causal site")
        try require(sites.count*pairs.count <= 256,"Causal sweep exceeds 256 site-pair combinations")
        try require((2...32).contains(pairs.count) && Set(pairs.map(\.id)).count == pairs.count && pairs.contains { $0.split == .discovery } && pairs.contains { $0.split == .audit },"Sweep needs unique discovery and audit pairs")
        func alignment(_ entries: [InvocationTokenAlignment]) throws {
            try require((1...256).contains(entries.count) && Set(entries.map(\.targetPosition)).count == entries.count && entries.allSatisfy { (0..<256).contains($0.sourcePosition) && (0..<256).contains($0.targetPosition) },"Invalid explicit causal token alignment")
        }
        var prompts = [String]()
        for pair in pairs {
            try require(!pair.id.contains("/"),"Causal pair ID cannot contain a slash")
            try EvaluationCase(id:pair.id,prefix:pair.cleanPrompt,continuation:pair.continuation).validate()
            try EvaluationCase(id:pair.id,prefix:pair.corruptedPrompt,continuation:pair.continuation).validate()
            try require(pair.cleanPrompt != pair.corruptedPrompt,"Clean/corrupted prompts must differ")
            prompts += [pair.cleanPrompt,pair.corruptedPrompt]; try alignment(pair.alignment)
        }
        try require((1...8).contains(preservation.count) && Set(preservation.map { $0.sample.id }).count == preservation.count,"Sweep needs 1...8 preservation probes")
        for probe in preservation { try probe.sample.validate(); try alignment(probe.alignment); prompts.append(probe.sample.prefix) }
        try require(Set(prompts).count == prompts.count,"Discovery/audit/preservation prompts must be disjoint")
        try require(JSONArtifact.encode(self).count <= 2*1024*1024,"Causal configuration exceeds 2 MiB")
    }
    public static func load(from url: URL) throws -> Self {
        let data = try JSONArtifact.readData(from:url,maximumBytes:2*1024*1024)
        func object(_ value: Any?, keys: Set<String>) throws -> [String:Any] {
            guard let result = value as? [String:Any] else { throw KodaError.invalid("Expected causal configuration object") }
            try require(Set(result.keys).isSubset(of:keys),"Unknown causal configuration fields: \(Set(result.keys).subtracting(keys).sorted())"); return result
        }
        let raw = try object(JSONSerialization.jsonObject(with:data),keys:["schemaVersion","id","sites","pairs","preservation","scoring","seed","numerics","selectionPolicy"])
        if let policy = raw["selectionPolicy"], !(policy is NSNull) { _ = try object(policy,keys:["minimumDiscoveryMeanNLLGain","maximumPreservationNLLIncrease","maximumPreservationForwardKL"]) }
        _ = try object(raw["scoring"],keys:["mode","maximumPrefixTokens","maximumContinuationTokens"])
        for site in raw["sites"] as? [Any] ?? [] { _ = try object(site,keys:["id","kind","path","invocation","layer"]) }
        for pair in raw["pairs"] as? [Any] ?? [] {
            let row = try object(pair,keys:["id","split","cleanPrompt","corruptedPrompt","continuation","alignment"])
            for mapping in row["alignment"] as? [Any] ?? [] { _ = try object(mapping,keys:["sourcePosition","targetPosition"]) }
        }
        for probe in raw["preservation"] as? [Any] ?? [] {
            let row = try object(probe,keys:["sample","alignment"])
            _ = try object(row["sample"],keys:["id","prefix","continuation"])
            for mapping in row["alignment"] as? [Any] ?? [] { _ = try object(mapping,keys:["sourcePosition","targetPosition"]) }
        }
        let result = try JSONDecoder().decode(Self.self,from:data); try result.validate(); return result
    }
}
public struct CausalEffect: Codable, Equatable, Sendable {
    public let cleanNLL: Double
    public let corruptedNLL: Double
    public let patchedNLL: Double
    public let nllGain: Double
    public let cleanCorruptedGap: Double
    public let recoveryFraction: Double?
    public init(cleanNLL: Double, corruptedNLL: Double, patchedNLL: Double) throws {
        try require([cleanNLL,corruptedNLL,patchedNLL].allSatisfy { $0.isFinite && $0 >= 0 },"Invalid causal NLL")
        self.cleanNLL = cleanNLL; self.corruptedNLL = corruptedNLL; self.patchedNLL = patchedNLL
        nllGain = corruptedNLL-patchedNLL; cleanCorruptedGap = corruptedNLL-cleanNLL
        recoveryFraction = cleanCorruptedGap > 1e-6 ? nllGain/cleanCorruptedGap : nil
        try require(recoveryFraction?.isFinite != false,"Causal recovery overflow")
    }
}
