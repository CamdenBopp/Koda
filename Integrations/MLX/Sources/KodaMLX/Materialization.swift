import Foundation
import Darwin
import MLX
import Koda
import MLXLLM

public struct MaterializedCheckpoint: Codable, Sendable {
    public let schemaVersion: Int
    public let sourceArtifacts: [String:String]
    public let sourceReportSHA256: String
    public let patchSHA256: String
    public let replacementNames: [String]
    public let tensorCount: Int
    public let overlayResults: [String:TensorOverlayResult]
    public let copiedArtifactHashes: [String:String]
    public let maximumReloadCandidateNLLError: Double
    public let reloadPredictionsMatch: Bool
    public let verification: PatchVerification
    public let elapsedSeconds: Double
    public let peakProcessResidentBytes: UInt64
    public let peakMLXBytes: Int
}

public struct ArtifactPolicyRejection: Error, CustomStringConvertible, Sendable {
    public var description: String { "Materialization requires an accepted saved patch; current policy rejected it" }
}

func requireMaterializable(_ verification: PatchVerification) throws {
    try require(verification.baseIdentityMatches && verification.scoresMatchRecorded,"Materialization requires a replay-matching patch")
    if verification.acceptance.status != "accepted" { throw ArtifactPolicyRejection() }
}

/// Validate an optional HF shard index against actual local tensor ownership.
func validateShardIndex(_ url: URL, owners: [String:String], directory: URL) throws {
    let data = try Data(contentsOf:url)
    try require(data.count <= 16 * 1024 * 1024,"Shard index exceeds 16 MiB")
    let json = try SafetensorsFile.checkpointJSONObject(data)
    guard let map = json["weight_map"] as? [String:String] else { throw KodaError.invalid("Invalid shard weight map") }
    try require(map == owners,"Shard index disagrees with actual tensor ownership")
    for file in map.values {
        try require(!file.isEmpty && URL(fileURLWithPath:file).lastPathComponent == file && !file.contains("\\") && file != "." && file != "..","Shard index must contain local basenames")
        let resolved = directory.appendingPathComponent(file).resolvingSymlinksInPath()
        try require(resolved.deletingLastPathComponent() == directory.resolvingSymlinksInPath(),"Shard index escapes model directory")
    }
}

func candidateReloadError(actual: [NativeRecord], expected: [NativeRecord]) throws -> (Double,Bool) {
    try require(!actual.isEmpty && actual.count == expected.count,"Reload sample count mismatch")
    var error = 0.0, matches = true
    for (a,b) in zip(actual,expected) {
        try validateScoringRecord(a); try validateScoringRecord(b)
        try require(a.id == b.id && a.prefixTokens == b.prefixTokens && a.expectedNextToken == b.expectedNextToken,"Reload token/sample identity mismatch")
        try require(a.candidateNLL.isFinite && b.candidateNLL.isFinite,"Invalid reload likelihood")
        error = max(error,abs(a.candidateNLL-b.candidateNLL))
        matches = matches && a.candidateTopToken == b.candidateTopToken
        try require((a.continuation == nil) == (b.continuation == nil),"Reload scoring modes differ")
        if let x = a.continuation, let y = b.continuation {
            try require(x.tokens.map(\.targetID) == y.tokens.map(\.targetID),"Reload continuation tokens differ")
            for (x,y) in zip(x.tokens,y.tokens) {
                error = max(error,abs(x.candidateNLL-y.candidateNLL))
                matches = matches && x.candidateTopToken == y.candidateTopToken
            }
        }
    }
    return (error,matches)
}

extension NativeExperiment {
    /// Build a new standard model directory without mutating any base file. Accepted
    /// policy/replay, exact payload preservation and full-checkpoint reload are mandatory.
    public static func materialize(directory: URL, runDirectory: URL, output: URL, licenseFile: URL? = nil) async throws -> MaterializedCheckpoint {
        let directory = try localModelDirectory(directory)
        let started = Date()
        let manager = FileManager.default
        try require(!manager.fileExists(atPath:output.path),"Materialized destination already exists")
        let base = directory.standardizedFileURL.resolvingSymlinksInPath()
        let destination = output.standardizedFileURL.resolvingSymlinksInPath()
        try require(destination != base && !destination.path.hasPrefix(base.path+"/"),"Destination cannot be inside the base model")
        let reportURL = runDirectory.appendingPathComponent("report.json")
        let reportData = try Data(contentsOf:reportURL)
        let report = try JSONDecoder().decode(NativeReport.self,from:reportData)
        let assets = try manager.contentsOfDirectory(at:directory,includingPropertiesForKeys:nil)
        let licenseNames: Set<String> = ["LICENSE","LICENSE.txt","LICENSE.md","LICENCE","LICENCE.txt"]
        func isLicense(_ name: String) -> Bool {
            licenseNames.contains(name) || (name.hasPrefix("KODA-SUPPLIED-LICENSE") && name.hasSuffix(".txt"))
        }
        let baseLicenses = assets.filter { isLicense($0.lastPathComponent) }
        try require(!baseLicenses.isEmpty || licenseFile != nil,"Base has no standalone license text; supply --license FILE using the base model's declared license")
        if let licenseFile {
            let bytes = try Data(contentsOf:licenseFile)
            try require(!bytes.isEmpty && bytes.count <= 1024 * 1024,"License text must contain 1...1048576 bytes")
        }
        let verification = try await verify(directory:directory,runDirectory:runDirectory)
        try requireMaterializable(verification)
        try require(sha256(Data(contentsOf:reportURL)) == sha256(reportData),"Source report changed during verification")
        guard let patch = report.patch else { throw KodaError.invalid("Run has no patch") }
        let patchURL = runDirectory.appendingPathComponent("parameter-edits.safetensors")
        try require(ArtifactHash.file(patchURL) == verification.patchSHA256,"Patch changed during verification")
        let patchIndex = try SafetensorsFile(url:patchURL)
        try require(Set(patchIndex.tensors.keys) == Set(patch.parameterNames),"Patch manifest/tensor names differ")
        let sourceHashes = try localArtifactHashes(directory)
        try validatePatchIdentity(report:report,currentArtifacts:sourceHashes,patchBytes:Data(contentsOf:patchURL))
        let shards = assets.filter { $0.pathExtension == "safetensors" }.sorted { $0.lastPathComponent < $1.lastPathComponent }
        var owners = [String:String]()
        for shard in shards {
            let index = try SafetensorsFile(url:shard)
            for name in index.tensors.keys {
                try require(owners[name] == nil,"Tensor appears in more than one shard: \(name)")
                owners[name] = shard.lastPathComponent
            }
        }
        try require(Set(patchIndex.tensors.keys).isSubset(of:Set(owners.keys)),"Patch tensors are absent from original checkpoint files")
        for index in assets where index.lastPathComponent.hasSuffix(".safetensors.index.json") {
            try validateShardIndex(index,owners:owners,directory:directory)
        }
        try manager.createDirectory(at:output.deletingLastPathComponent(),withIntermediateDirectories:true)
        let stage = try StagingDirectory(destination:output,kind:"model-materialization")
        defer { stage.cleanup() }; let staging = stage.url
        var overlays = [String:TensorOverlayResult](), outputHashes = [String:String]()
        for shard in shards {
            try Task.checkCancellation()
            let names = Set(patchIndex.tensors.keys.filter { owners[$0] == shard.lastPathComponent })
            let target = staging.appendingPathComponent(shard.lastPathComponent)
            if names.isEmpty {
                try manager.copyItem(at:shard,to:target)
                try require(ArtifactHash.file(target) == sourceHashes[shard.lastPathComponent],"Unedited shard copy differs")
            } else {
                overlays[shard.lastPathComponent] = try SafetensorsOverlay.write(base:shard,patch:patchURL,names:names,to:target,metadataAdditions:["koda.modified":"true","koda.provenance":"See KODA-MODIFICATIONS.md and koda-manifest.json"])
            }
            outputHashes[shard.lastPathComponent] = try ArtifactHash.file(target)
        }
        // Copy non-code model configuration, tokenizer assets, attribution and index files.
        let attributionNames: Set<String> = ["README.md","NOTICE","NOTICE.txt","NOTICE.md","COPYING"]
        for asset in assets where asset.pathExtension == "json" || asset.pathExtension == "jinja" || isLicense(asset.lastPathComponent) || attributionNames.contains(asset.lastPathComponent) || (asset.lastPathComponent.hasPrefix("KODA-PARENT-") && asset.pathExtension == "md") || asset.lastPathComponent == "KODA-MODIFICATIONS.md" {
            if asset.lastPathComponent == "pinned-tree.json" { continue }
            let before = try ArtifactHash.file(asset)
            let name: String
            if asset.lastPathComponent == "koda-manifest.json" { name = "koda-parent-\(before.prefix(16)).json" }
            else if asset.lastPathComponent == "KODA-MODIFICATIONS.md" { name = "KODA-PARENT-\(before.prefix(16)).md" }
            else { name = asset.lastPathComponent }
            let target = staging.appendingPathComponent(name)
            if !manager.fileExists(atPath:target.path) { try manager.copyItem(at:asset,to:target) }
            let after = try ArtifactHash.file(target)
            try require(before == after,"Copied model asset differs")
            outputHashes[name] = after
        }
        if let licenseFile {
            let suppliedHash = try ArtifactHash.file(licenseFile)
            let alreadyRetained = try baseLicenses.contains { try ArtifactHash.file($0) == suppliedHash }
            if !alreadyRetained {
                let name = baseLicenses.isEmpty ? "KODA-SUPPLIED-LICENSE.txt" : "KODA-SUPPLIED-LICENSE-\(suppliedHash.prefix(16)).txt"
                let target = staging.appendingPathComponent(name)
                try manager.copyItem(at:licenseFile,to:target)
                outputHashes[name] = try ArtifactHash.file(target)
            }
        }
        let notice = """
        Modified model checkpoint created by Koda.
        The original model card and attribution files are retained without alteration.
        Source report SHA-256: \(sha256(reportData))
        Source configuration SHA-256: \(report.configurationSHA256)
        Applied parameter-patch SHA-256: \(verification.patchSHA256)
        Replaced parameters: \(patch.parameterNames.sorted().joined(separator:", "))
        This is a locally modified candidate. Policy acceptance covers only the recorded
        dataset and thresholds, and does not establish general model quality or endorsement.
        See koda-manifest.json for base artifact hashes, replay evidence and reload checks.
        """
        let noticeURL = staging.appendingPathComponent("KODA-MODIFICATIONS.md")
        try Data(notice.utf8).write(to:noticeURL,options:.atomic)
        outputHashes[noticeURL.lastPathComponent] = try ArtifactHash.file(noticeURL)
        // A full independent load proves this is a usable checkpoint, not merely a
        // collection of syntactically valid tensors. Compare candidate likelihoods,
        // because its own baseline now IS the edited model (KL would necessarily be zero).
        let container = try await LLMModelFactory.shared.loadContainer(from:staging,using:LocalTokenizerLoader())
        let reload = try await container.perform { context in
            let scoring = try NativeScoring(context:context,configuration:report.configuration)
            let actual = try scoring.records(scoring.validationIndices+scoring.auditIndices)
            return try candidateReloadError(actual:actual,expected:patch.bakedValidation+patch.bakedAudit)
        }
        try require(reload.0 <= 1e-4 && reload.1,"Reloaded checkpoint differs from the verified candidate")
        try require(localArtifactHashes(directory) == sourceHashes && ArtifactHash.file(patchURL) == verification.patchSHA256,"Base model or patch changed during materialization")
        var usage = rusage(); getrusage(RUSAGE_SELF, &usage)
        let result = MaterializedCheckpoint(schemaVersion:1,sourceArtifacts:sourceHashes,sourceReportSHA256:sha256(reportData),patchSHA256:verification.patchSHA256,replacementNames:patch.parameterNames.sorted(),tensorCount:owners.count,overlayResults:overlays,copiedArtifactHashes:outputHashes,maximumReloadCandidateNLLError:reload.0,reloadPredictionsMatch:reload.1,verification:verification,elapsedSeconds:Date().timeIntervalSince(started),peakProcessResidentBytes:UInt64(max(0,usage.ru_maxrss)),peakMLXBytes:Memory.peakMemory)
        try JSONArtifact.write(result,to:staging.appendingPathComponent("koda-manifest.json"))
        try Task.checkCancellation()
        try stage.publish()
        return result
    }
}
