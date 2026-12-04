import Foundation
import Koda
import MLX
import MLXNN
import MLXLLM
import MLXLMCommon

public struct NativeJSpaceRun: Codable, Sendable {
    public let schemaVersion: Int
    public let runID: String
    public let configuration: JSpaceConfiguration
    public let binding: JSpaceBinding
    public let originalParameterDTypes: [String:String]
    public let derivativeProbes: [NativeJSpaceProbe]
    public let files: [String:String]
    public let elapsedSeconds: Double
    public let peakMLXBytes: Int
    public let semantics: String
    public static func load(from directory: URL) throws -> Self {
        let report = try JSONDecoder().decode(Self.self,from:JSONArtifact.readData(from:directory.appendingPathComponent("report.json"),maximumBytes:4*1024*1024))
        try report.configuration.validate(); try report.binding.validate()
        try require(report.schemaVersion == 1 && report.binding.producer == jspaceProducer && UUID(uuidString:report.runID) != nil && report.elapsedSeconds.isFinite && report.elapsedSeconds >= 0 && report.peakMLXBytes >= 0 && !report.originalParameterDTypes.isEmpty && report.derivativeProbes.count == 1 && report.derivativeProbes.allSatisfy { $0.passed && $0.binding == report.binding },"Invalid J-space native fit report")
        let expected = Set(["configuration.json","lens.json","fit.json"]+report.configuration.inspection.indices.map { "readout-\($0).json" })
        try require(Set(report.files.keys) == expected,"J-space saved artifact census mismatch")
        for (name,hash) in report.files { try require(ArtifactHash.file(directory.appendingPathComponent(name)) == hash,"J-space artifact bytes changed: \(name)") }
        let archive = try JSpaceFitArchive.load(from:directory.appendingPathComponent("fit.json")), lens = try JSpaceLens.load(from:directory.appendingPathComponent("lens.json"))
        try require(archive.configuration == report.configuration && archive.lens == lens && lens.binding == report.binding && lens.runID == report.runID,"J-space fit/lens provenance mismatch")
        try require(report.derivativeProbes[0].inputTokenIDs == archive.prompts[0].inputTokenIDs && report.derivativeProbes[0].sourceLayers == report.configuration.sourceLayers && report.derivativeProbes[0].skipFirst == report.configuration.skipFirst,"J-space derivative probe belongs to a different calibration")
        let savedConfig = try JSpaceConfiguration.load(from:directory.appendingPathComponent("configuration.json")); try require(savedConfig == report.configuration,"J-space frozen configuration mismatch")
        for index in report.configuration.inspection.indices {
            let readout = try JSpaceReadout.load(from:directory.appendingPathComponent("readout-\(index).json"))
            try require(readout.binding == lens.binding && readout.lensSHA256 == lens.fingerprint && readout.runID == lens.runID && readout.sourceLayers == lens.operators.map(\.layer) && readout.prompt == report.configuration.inspection[index].text && readout.topK == report.configuration.topK,"J-space readout provenance mismatch")
            let expectedPositions = (report.configuration.inspection[index].positions ?? [-1]).map { $0 < 0 ? readout.inputTokenIDs.count+$0:$0 }
            try require(readout.positions == expectedPositions && readout.trackedTokenIDs == Set(report.configuration.trackedTokenIDs+readout.cells.map { $0.top[0].tokenID }).sorted(),"J-space readout position/tracked census changed")
        }
        return report
    }
}
public struct NativeJSpaceVerification: Codable, Sendable {
    public let schemaVersion: Int
    public let runID: String
    public let reportSHA256: String
    public let lensSHA256: String
    public let freshProbe: NativeJSpaceProbe
    public let maximumOperatorProbeError: Double
    public let exactReadoutCount: Int
    public let semantics: String
}

func nativeJSpaceReadout(context: ModelContext, lens: JSpaceLens, prompt: JSpacePrompt, topK: Int, tracked: [Int]) throws -> JSpaceReadout {
    try lens.validate(); try prompt.validate()
    let ids = context.tokenizer.encode(text:prompt.text,addSpecialTokens:true), width = lens.binding.width, vocabulary = lens.binding.vocabulary
    try require((1...64).contains(ids.count),"J-space inspection prefix exceeds 64-token bound"); try validateActivationTokens(ids,vocabulary:vocabulary)
    let positions = (prompt.positions ?? [-1]).map { $0 < 0 ? ids.count+$0:$0 }
    try require((1...16).contains(positions.count) && Set(positions).count == positions.count && positions.allSatisfy { ids.indices.contains($0) } && tracked.allSatisfy { (0..<vocabulary).contains($0) },"J-space inspection positions/tracked IDs invalid")
    try require((2*lens.operators.count+1)*positions.count*vocabulary <= 16_777_216,"J-space readout exceeds 64 MiB saved-score workspace")
    let baseline = context.model(LMInput.Text(tokens:MLXArray(ids).expandedDimensions(axis:0)),cache:nil,state:nil).logits; try checkedEval(baseline)
    let bridge = try NativeJacobianBridge(model:context.model,sources:lens.operators.map(\.layer),target:lens.targetLayer,width:width,tokenIDs:ids,tied:lens.binding.decoder == "rmsnorm+tied-embedding")
    let result = try withRegisteredReplacements(context.model,requested:bridge.replacements) { () -> ([JSpaceResidualRows],[JSpaceCell],Double) in
        let final = bridge.forward(bridge.zeros())[0]; try bridge.capture.check()
        let actual = bridge.logits!, decoded = bridge.decode(final)
        try checkedEval(actual,decoded)
        let wrapper = try allPositionTraceParity(actual,baseline), parity = try allPositionTraceParity(decoded,actual)
        try require(wrapper.maximumError <= 1e-5 && parity.maximumError <= 1e-5,"J-space observation/unembedding changed actual model logits")
        let residuals = (bridge.sources+[bridge.target]).map { layer in JSpaceResidualRows(layer:layer,values:positions.flatMap { bridge.capture.residual(layer)[0,$0].asArray(Float.self) }) }
        var raw = [(layer:Int,position:Int,kind:String,scores:[Float])](), chosen = Set(tracked)
        func remember(_ values: MLXArray, layer: Int, kind: String) throws {
            try checkedEval(values)
            for row in positions.indices {
                let scores = values[row].asArray(Float.self)
                try require(scores.count == vocabulary && scores.allSatisfy(\.isFinite),"Nonfinite J-space readout")
                var best = 0; for index in scores.indices.dropFirst() where scores[index] > scores[best] { best = index }
                chosen.insert(best); raw.append((layer,positions[row],kind,scores))
            }
        }
        for (op,source) in zip(lens.operators,residuals) {
            let input = MLXArray(source.values,[positions.count,width]), matrix = MLXArray(op.values,[width,width])
            try remember(bridge.decode(matmul(input,matrix.T)),layer:op.layer,kind:"jacobian")
            try remember(bridge.decode(input),layer:op.layer,kind:"ordinaryLogitLens")
        }
        let actualSelected = stacked(positions.map { actual[0,$0] },axis:0)
        try remember(actualSelected,layer:bridge.target,kind:"modelOutput")
        let trackedIDs = chosen.sorted(); try require(trackedIDs.count <= 128,"J-space tracked-rank budget exceeded")
        var labels = [Int:String]()
        func label(_ id: Int) -> String { if let value = labels[id] { return value }; let value = context.tokenizer.decode(tokenIds:[id],skipSpecialTokens:false); labels[id] = value; return value }
        let cells = try raw.map { row -> JSpaceCell in
            try Task.checkCancellation()
            let ranked = try JSpaceVocabulary.ranked(row.scores,topK:topK,tracked:trackedIDs,display:label)
            return JSpaceCell(layer:row.layer,position:row.position,kind:row.kind,top:ranked.top,tracked:ranked.tracked)
        }
        return (residuals,cells,parity.maximumError)
    }
    bridge.release()
    let restored = context.model(LMInput.Text(tokens:MLXArray(ids).expandedDimensions(axis:0)),cache:nil,state:nil).logits
    try require(allPositionTraceParity(restored,baseline).maximumError == 0,"J-space inspection did not restore original model")
    let trackedIDs = result.1.first!.tracked.map(\.tokenID)
    return try JSpaceReadout(runID:lens.runID,lensSHA256:lens.fingerprint,binding:lens.binding,prompt:prompt.text,inputTokenIDs:ids,tokenDisplays:ids.map { context.tokenizer.decode(tokenIds:[$0],skipSpecialTokens:false) },positions:positions,sourceLayers:bridge.sources,residuals:result.0,trackedTokenIDs:trackedIDs,cells:result.1,topK:topK,decoderMaximumError:result.2)
}

extension NativeExperiment {
    public static func verifyJSpace(directory: URL, run: URL) async throws -> NativeJSpaceVerification {
        let report = try NativeJSpaceRun.load(from:run), archive = try JSpaceFitArchive.load(from:run.appendingPathComponent("fit.json")), lens = archive.lens
        let probe = try await probeJSpace(directory:directory,modelID:lens.binding.modelID,prompt:report.configuration.calibration[0].text,sources:report.configuration.sourceLayers,skipFirst:report.configuration.skipFirst)
        try require(probe.passed && probe.binding == lens.binding,"Fresh J-space derivative/decoder probe failed or model identity changed")
        var rng = SeededRandom(seed:907)
        let u = try Numerics.unit((0..<lens.binding.width).map { _ in rng.normal() }).map { Double(Float($0)) }, v = try Numerics.unit((0..<lens.binding.width).map { _ in rng.normal() }).map { Double(Float($0)) }
        var maximum = 0.0
        for (op,evidence) in zip(archive.prompts[0].operators,probe.derivativeChecks) {
            let projected = try Numerics.dot(u,op.transport(v)), error = abs(projected-evidence.analytic)
            try require(error <= 0.0001+0.0001*abs(evidence.analytic),"Saved J-space matrix disagrees with a fresh derivative projection")
            maximum = max(maximum,error)
        }
        for index in report.configuration.inspection.indices {
            let fresh = try await readJSpace(directory:directory,lens:lens,prompt:report.configuration.inspection[index],topK:report.configuration.topK,tracked:report.configuration.trackedTokenIDs)
            let saved = try JSpaceReadout.load(from:run.appendingPathComponent("readout-\(index).json"))
            try require(fresh == saved,"Fresh J-space readout differs from saved residuals, scores, tokens or ranks")
        }
        return NativeJSpaceVerification(schemaVersion:1,runID:report.runID,reportSHA256:try ArtifactHash.file(run.appendingPathComponent("report.json")),lensSHA256:try lens.fingerprint,freshProbe:probe,maximumOperatorProbeError:maximum,exactReadoutCount:report.configuration.inspection.count,semantics:"Fresh exact-base Float32 model: repeat VJP/finite-difference/causality/decoder checks, compare independent directional projections against first calibration matrices, replay every inspection residual and saved top/tracked score/rank exactly. Entire matrix fitting was not repeated; no semantic or cognitive claim.")
    }
    public static func fitJSpace(directory: URL, modelID: String, configuration: JSpaceConfiguration, output: URL) async throws -> NativeJSpaceRun {
        try configuration.validate()
        let admission = try JSpaceAdmission(directory:directory), binding = admission.binding(modelID:modelID), started = Date(), runID = UUID().uuidString
        try binding.validate()
        try require(configuration.sourceLayers.allSatisfy { $0 < admission.layers-1 } && configuration.calibration.count*configuration.sourceLayers.count*admission.width*admission.width <= 2_097_152,"J-space fit source/2M-coefficient calibration budget exceeded")
        let stage = try StagingDirectory(destination:output,kind:"jspace-fit"); defer { stage.cleanup() }; let staging = stage.url
        try JSONArtifact.writeNew(configuration,to:staging.appendingPathComponent("configuration.json"))
        let first = configuration.calibration[0]
        let probe = try await probeJSpace(directory:admission.directory,modelID:modelID,prompt:first.text,sources:configuration.sourceLayers,skipFirst:configuration.skipFirst)
        try require(probe.passed,"J-space native derivative/decoder probe failed; use probe-jspace for diagnostic evidence")
        let container = try await LLMModelFactory.shared.loadContainer(from:admission.directory,using:LocalTokenizerLoader())
        let data = try await container.perform { context in
            try admission.admit(context); let dtypes = try promoteJacobianParameters(context.model)
            var tokenized = [[Int]]()
            for prompt in configuration.calibration+configuration.inspection {
                let ids = context.tokenizer.encode(text:prompt.text,addSpecialTokens:true)
                try require(ids.count <= configuration.maximumTokens,"J-space prompt exceeds frozen maximum; no silent truncation"); try validateActivationTokens(ids,vocabulary:admission.vocabulary)
                tokenized.append(ids)
            }
            try require(Set(tokenized).count == tokenized.count,"Token-identical J-space calibration/inspection prompts")
            var promptFits = [JSpacePromptFit]()
            for (caseIndex,prompt) in configuration.calibration.enumerated() {
                let ids = tokenized[caseIndex], width = admission.width
                try require(ids.count > configuration.skipFirst+1,"J-space calibration has no valid positions")
                let baseline = context.model(LMInput.Text(tokens:MLXArray(ids).expandedDimensions(axis:0)),cache:nil,state:nil).logits; try checkedEval(baseline)
                let bridge = try NativeJacobianBridge(model:context.model,sources:configuration.sourceLayers,target:admission.layers-1,width:width,tokenIDs:ids,tied:admission.tied)
                let operators = try withRegisteredReplacements(context.model,requested:bridge.replacements) {
                    _ = bridge.forward(bridge.zeros()); try bridge.capture.check()
                    try require(allPositionTraceParity(bridge.logits!,baseline).maximumError <= 1e-5,"J-space zero-perturbation fit path differs")
                    bridge.release()
                    var matrices = configuration.sourceLayers.map { _ in [Float](repeating:0,count:width*width) }
                    for row in 0..<width {
                        let values = try autoreleasepool { try jacobianRows(bridge:bridge,outputCoordinate:row,skipFirst:configuration.skipFirst) }
                        for site in matrices.indices { matrices[site].replaceSubrange(row*width..<(row+1)*width,with:values[site]) }
                        if row%32 == 0 || row == width-1 {
                            print("J-space fit prompt \(caseIndex+1)/\(configuration.calibration.count), row \(row+1)/\(width), \(configuration.sourceLayers.count) source layers")
                            struct Progress: Encodable { let kind = "diagnostic-not-resume-state"; let runID: String; let prompt: Int; let completedRows: Int; let width: Int }
                            try JSONArtifact.write(Progress(runID:runID,prompt:caseIndex,completedRows:row+1,width:width),to:staging.appendingPathComponent("progress.json"))
                        }
                    }
                    return try configuration.sourceLayers.enumerated().map { try JSpaceOperator(layer:$0.element,width:width,values:matrices[$0.offset]) }
                }
                bridge.release()
                let restored = context.model(LMInput.Text(tokens:MLXArray(ids).expandedDimensions(axis:0)),cache:nil,state:nil).logits
                try require(allPositionTraceParity(restored,baseline).maximumError == 0,"J-space fit did not restore original model")
                promptFits.append(JSpacePromptFit(id:prompt.id,text:prompt.text,inputTokenIDs:ids,validPositions:Array(configuration.skipFirst..<(ids.count-1)),operators:operators))
            }
            let lens = try JSpaceLens(runID:runID,binding:binding,skipFirst:configuration.skipFirst,maximumTokens:configuration.maximumTokens,promptCount:promptFits.count,operators:JSpaceOperator.mean(promptFits.map(\.operators)))
            try lens.writeNew(to:staging.appendingPathComponent("lens.json"))
            let reopened = try JSpaceLens.load(from:staging.appendingPathComponent("lens.json")); try require(reopened == lens,"J-space lens serialization changed coefficients")
            let archive = try JSpaceFitArchive(configuration:configuration,lens:reopened,prompts:promptFits); try archive.writeNew(to:staging.appendingPathComponent("fit.json"))
            for (index,prompt) in configuration.inspection.enumerated() {
                let readout = try nativeJSpaceReadout(context:context,lens:reopened,prompt:prompt,topK:configuration.topK,tracked:configuration.trackedTokenIDs)
                try readout.writeNew(to:staging.appendingPathComponent("readout-\(index).json"))
            }
            return dtypes
        }
        try require(localArtifactHashes(admission.directory) == admission.artifacts,"J-space source model/tokenizer files changed")
        let names = ["configuration.json","lens.json","fit.json"]+configuration.inspection.indices.map { "readout-\($0).json" }
        var hashes = [String:String](); for name in names { hashes[name] = try ArtifactHash.file(staging.appendingPathComponent(name)) }
        let report = NativeJSpaceRun(schemaVersion:1,runID:runID,configuration:configuration,binding:binding,originalParameterDTypes:data,derivativeProbes:[probe],files:hashes,elapsedSeconds:Date().timeIntervalSince(started),peakMLXBytes:Memory.peakMemory,semantics:"Exact MLX VJP at fixed Float32-promoted parameters, nil cache. True post-block additive perturbation and connected final residual sum. Valid target sum, valid source mean, equal-prompt Float32 matrix mean. Final norm/head applied once after transport. No finite-difference fitting, learned intercept, centering, low-rank substitution, or semantic/cognitive validation. Read-only analysis; temporary probes restored and source files unchanged. Native JSON, no pickle import. Calibration matrices retained; readout includes ordinary lens and actual-output controls, one-based full-vocabulary ranks with lowest-ID ties.")
        try JSONArtifact.writeNew(report,to:staging.appendingPathComponent("report.json")); _ = try NativeJSpaceRun.load(from:staging)
        try stage.publish(); return report
    }
    public static func readJSpace(directory: URL, lens: JSpaceLens, prompt: JSpacePrompt, topK: Int = 8, tracked: [Int] = []) async throws -> JSpaceReadout {
        try lens.validate(); let admission = try JSpaceAdmission(directory:directory)
        try require(admission.binding(modelID:lens.binding.modelID) == lens.binding,"J-space lens belongs to a different model/tokenizer/decoder/precision")
        let container = try await LLMModelFactory.shared.loadContainer(from:admission.directory,using:LocalTokenizerLoader())
        let result = try await container.perform { context in try admission.admit(context); _ = try promoteJacobianParameters(context.model); return try nativeJSpaceReadout(context:context,lens:lens,prompt:prompt,topK:topK,tracked:tracked) }
        try require(localArtifactHashes(admission.directory) == admission.artifacts,"J-space source files changed during readout"); return result
    }
}
