import Foundation
import KodaCore
import KodaSerialization

public struct AdapterHealingConfiguration: Codable, Equatable, Sendable {
    public let schemaVersion: Int
    public let sourceModelSHA256: String
    public let inputWidth: Int
    public let outputWidth: Int
    public let rank: Int
    public let scale: Double
    public let seed: UInt64
    public let settings: HealingSettings
    public init(sourceModelSHA256: String, inputWidth: Int, outputWidth: Int, rank: Int, scale: Double = 2, seed: UInt64 = 42, settings: HealingSettings = HealingSettings()) throws {
        schemaVersion = 1; self.sourceModelSHA256 = sourceModelSHA256; self.inputWidth = inputWidth; self.outputWidth = outputWidth; self.rank = rank; self.scale = scale; self.seed = seed; self.settings = settings; try validate()
    }
    public func validate() throws {
        try require(schemaVersion == 1 && pruningDigest(sourceModelSHA256),"Invalid declared healing source identity")
        try settings.validate(); _ = try LowRankAdapter(inputWidth:inputWidth,outputWidth:outputWidth,rank:rank,scale:scale,seed:seed)
    }
    public static func load(from url: URL) throws -> Self {
        let data = try JSONArtifact.readData(from:url,maximumBytes:1024*1024)
        guard let raw = try JSONSerialization.jsonObject(with:data) as? [String:Any] else { throw KodaError.invalid("Expected adapter-healing configuration object") }
        try require(Set(raw.keys) == Set(["schemaVersion","sourceModelSHA256","inputWidth","outputWidth","rank","scale","seed","settings"]),"Unknown/missing adapter-healing configuration fields")
        guard let settings = raw["settings"] as? [String:Any] else { throw KodaError.invalid("Missing healing settings") }
        try require(Set(settings.keys) == Set(["steps","learningRate","weightDecay","objective"]),"Unknown/missing healing settings")
        let value = try JSONDecoder().decode(Self.self,from:data); try value.validate(); return value
    }
}
public struct AdapterHealingReport: Codable, Sendable {
    public let schemaVersion: Int
    public let producer: String
    public let credit: String
    public let configuration: AdapterHealingConfiguration
    public let fit: HealingFit
    public let sampleCount: Int
    public let files: [String:String]
    public let semantics: String
}
public enum AdapterHealing {
    public static func run(configuration: AdapterHealingConfiguration, samples: [HealingSample], output: URL) throws -> AdapterHealingReport {
        try configuration.validate()
        try require(JSONArtifact.encode(samples).count <= 16*1024*1024,"Healing samples exceed 16 MiB")
        let stage = try StagingDirectory(destination:output,kind:"adapter-healing"); defer { stage.cleanup() }
        try JSONArtifact.writeNew(configuration,to:stage.url.appendingPathComponent("configuration.json"))
        try JSONArtifact.writeNew(samples,to:stage.url.appendingPathComponent("samples.json"))
        let initial = try LowRankAdapter(inputWidth:configuration.inputWidth,outputWidth:configuration.outputWidth,rank:configuration.rank,scale:configuration.scale,seed:configuration.seed)
        let fit = try LowRankHealer.fit(adapter:initial,samples:samples,settings:configuration.settings)
        try require(JSONArtifact.encode(fit.adapter).count <= 32*1024*1024,"Adapter artifact exceeds 32 MiB")
        try JSONArtifact.writeNew(fit.adapter,to:stage.url.appendingPathComponent("adapter.json"))
        var files = [String:String](); for name in ["configuration.json","samples.json","adapter.json"] { files[name] = try ArtifactHash.file(stage.url.appendingPathComponent(name)) }
        let report = AdapterHealingReport(schemaVersion:1,producer:"koda-teacher-adapter-1;float64;uncorrected-adamw;fixed-steps",credit:shearsCredit,configuration:configuration,fit:fit,sampleCount:samples.count,files:files,semantics:"Caller-supplied fixed teacher inputs, base outputs and teacher targets. Declared source identity is not independently inferred or authenticated. Fits a single additive low-rank site, no base-weight updates or gradient across blocks. Pin RMS includes all supplied real rows, even zero-weight rows; no padding trimming is inferred. Training loss and complete fixed-step history, not held-out quality. Vocabulary KL requires actual complete-vocabulary logits supplied by caller; the tool cannot verify vocabulary completeness from raw numbers. Fixed learning rate, no bias correction, no global clipping, no skipped updates, no resume, no QAT or model-specific adapter installation/export. Experimental adapter is not an accepted model edit.")
        try require(JSONArtifact.encode(report).count <= 64*1024*1024,"Healing report exceeds 64 MiB")
        try JSONArtifact.writeNew(report,to:stage.url.appendingPathComponent("report.json")); _ = try verify(run:stage.url)
        try stage.publish(); return report
    }
    @discardableResult public static func verify(run: URL) throws -> AdapterHealingReport {
        let report = try pruningLoad(AdapterHealingReport.self,from:run.appendingPathComponent("report.json"),maximumBytes:64*1024*1024)
        try report.configuration.validate()
        try require(report.schemaVersion == 1 && report.producer == "koda-teacher-adapter-1;float64;uncorrected-adamw;fixed-steps" && report.credit == shearsCredit && Set(report.files.keys) == Set(["configuration.json","samples.json","adapter.json"]),"Invalid adapter-healing report")
        for (name,hash) in report.files { try require(ArtifactHash.file(run.appendingPathComponent(name)) == hash,"Changed healing artifact: \(name)") }
        let config = try AdapterHealingConfiguration.load(from:run.appendingPathComponent("configuration.json")), samples = try pruningLoad([HealingSample].self,from:run.appendingPathComponent("samples.json"))
        try require(config == report.configuration && samples.count == report.sampleCount,"Healing configuration/sample census changed")
        let initial = try LowRankAdapter(inputWidth:config.inputWidth,outputWidth:config.outputWidth,rank:config.rank,scale:config.scale,seed:config.seed)
        let fresh = try LowRankHealer.fit(adapter:initial,samples:samples,settings:config.settings)
        try require(fresh == report.fit && fresh.adapter == pruningLoad(LowRankAdapter.self,from:run.appendingPathComponent("adapter.json"),maximumBytes:32*1024*1024),"Teacher-guided fixed-step replay differs")
        return report
    }
}
