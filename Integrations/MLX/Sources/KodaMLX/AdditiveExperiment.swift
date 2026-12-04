import Foundation
import Koda
import MLX
import MLXNN
import MLXLLM
import MLXLMCommon

public struct AdditiveSourceEvidence: Codable, Sendable {
    public let sampleID: String
    public let site: String
    public let tokenIDs: [Int]
    public let positions: [Int]
    public let wrapperParity: TraceParityEvidence
    public let restorationParity: TraceParityEvidence
}
public struct AdditiveMatrixEvidence: Codable, Sendable {
    public let site: String
    public let parameters: AdditiveRankOne
    public let controlSeed: UInt64?
    public let directionDotFitted: Double
    public let expectedPreCastNorm: Double
    public let actualPostCastNorm: Double
    public let fittedPostCastNorm: Double
    public let controlRelativeNormError: Double?
    public let weightDType: String
    public let shape: [Int]
}
public struct AdditiveArmReport: Codable, Sendable {
    public let id: String
    public let patchFile: String?
    public let patchSHA256: String?
    public let matrices: [AdditiveMatrixEvidence]
    public let runtimeBaked: [TraceParityEvidence]
    public let reopenedBaked: [TraceParityEvidence]
    public let baseline: [ContinuationScores]
    public let candidate: [ContinuationScores]
    public let generationFile: String
    public let generationSHA256: String
    public let runtimeTolerancePassed: Bool
    public let reopenedTokensMatch: Bool
}
public struct NativeAdditiveExperiment: Codable, Sendable {
    public let schemaVersion: Int
    public let runID: String
    public let configuration: AdditiveExperimentConfiguration
    public let modelArtifacts: [String:String]
    public let producer: String
    public let specificationSHA256: String
    public let calibrations: [WriterCalibration]
    public let calibrationEvidence: [AdditiveSourceEvidence]
    public let arms: [AdditiveArmReport]
    public let comparisons: [PairedGenerationComparison]
    public let elapsedSeconds: Double
    public let peakMLXBytes: Int
    public let status: String
    public let semantics: String
    public func validate() throws {
        try configuration.validate()
        try require(schemaVersion == 1 && producer == additiveProducer && UUID(uuidString:runID) != nil && specificationSHA256 == additiveFingerprint(configuration,modelArtifacts),"Additive experiment identity mismatch")
        try require(calibrations.map(\.site) == configuration.sites && calibrationEvidence.count == configuration.sites.count*configuration.calibration.count,"Incomplete writer calibration")
        try require(elapsedSeconds.isFinite && elapsedSeconds >= 0 && peakMLXBytes >= 0,"Invalid additive resource evidence")
        for (index,calibration) in calibrations.enumerated() {
            try calibration.validate(); try require(calibration.fitted.strength == configuration.strength,"Calibration strength changed")
            var positive = 0, negative = 0
            for sampleIndex in configuration.calibration.indices {
                let source = calibrationEvidence[index*configuration.calibration.count+sampleIndex], sample = configuration.calibration[sampleIndex]
                try source.wrapperParity.validate(); try source.restorationParity.validate()
                try require(source.site == calibration.site.path && source.sampleID == sample.id && (1...256).contains(source.tokenIDs.count) && source.tokenIDs.allSatisfy { $0 >= 0 && $0 < source.wrapperParity.vocabulary } && source.positions == (sample.positions ?? [source.tokenIDs.count-1]) && source.positions.allSatisfy { source.tokenIDs.indices.contains($0) },"Calibration source census/position mismatch")
                try require(source.wrapperParity.maximumError <= 1e-4 && source.restorationParity.maximumError <= 1e-4 && source.wrapperParity.positions == source.tokenIDs.count && source.restorationParity.positions == source.tokenIDs.count && source.wrapperParity.vocabulary == source.restorationParity.vocabulary,"Calibration observer changed model/layout")
                if sample.group == "positive" { positive += source.positions.count } else { negative += source.positions.count }
            }
            try require(positive == calibration.positiveRows && negative == calibration.negativeRows,"Calibration row weighting differs from source census")
        }
        let ids = ["base","fitted"]+configuration.controlSeeds.map { "control-\($0)" }
        try require(arms.map(\.id) == ids && comparisons.map(\.candidateArm) == Array(ids.dropFirst()),"Missing/extra additive experiment arms")
        for arm in arms {
            try require(arm.generationFile == "\(arm.id)-generation.json" && arm.generationSHA256.utf8.count == 64,"Invalid generation artifact identity")
            if arm.id != "base" {
                try require(arm.matrices.map(\.site) == configuration.sites.map(\.path) && arm.patchFile == "\(arm.id).safetensors" && arm.patchSHA256?.utf8.count == 64 && arm.runtimeBaked.count == configuration.validation.count && arm.reopenedBaked.count == configuration.validation.count,"Incomplete additive matrix/parity evidence")
                for (index,pair) in zip(arm.matrices,calibrations).enumerated() {
                    let (matrix,calibration) = pair
                    try matrix.parameters.validate()
                    try require(matrix.expectedPreCastNorm == matrix.parameters.expectedFrobeniusNorm && matrix.actualPostCastNorm.isFinite && matrix.actualPostCastNorm > 0 && matrix.fittedPostCastNorm.isFinite && matrix.fittedPostCastNorm > 0 && matrix.fittedPostCastNorm == arms[1].matrices[index].actualPostCastNorm && matrix.shape == [matrix.parameters.outputDirection.count,matrix.parameters.inputUnit.count] && ["float32","float16","bfloat16"].contains(matrix.weightDType) && matrix.directionDotFitted == Numerics.dot(matrix.parameters.outputDirection,calibration.fitted.outputDirection),"Invalid realized additive norm/shape")
                    if let seed = matrix.controlSeed {
                        let proposed = try calibration.fitted.orthogonalControl(seed:seed &+ UInt64(index)*0x9e3779b9)
                        try require(arm.id == "control-\(seed)" && configuration.controlSeeds.contains(seed) && matrix.parameters == proposed.replacingStrength(matrix.parameters.strength) && matrix.parameters.strength/configuration.strength > 0 && matrix.parameters.strength/configuration.strength <= 8 && abs(matrix.directionDotFitted)<1e-10 && matrix.controlRelativeNormError == abs(matrix.actualPostCastNorm-matrix.fittedPostCastNorm)/matrix.fittedPostCastNorm && matrix.controlRelativeNormError! <= configuration.controlNormRelativeTolerance,"Control is not the declared seeded orthogonal/norm matched edit")
                    } else { try require(arm.id == "fitted" && matrix.parameters == calibration.fitted && matrix.controlRelativeNormError == nil,"Fitted arm differs from calibration") }
                }
                for evidence in arm.runtimeBaked+arm.reopenedBaked { try evidence.validate() }
                try require(arm.runtimeTolerancePassed == arm.runtimeBaked.allSatisfy { $0.maximumError <= configuration.runtimeBakedTolerance } && arm.reopenedBaked.allSatisfy { $0.maximumError == 0 } && arm.reopenedTokensMatch,"Additive reopened weights/generation failed")
            } else {
                try require(arm.patchFile == nil && arm.patchSHA256 == nil && arm.matrices.isEmpty && arm.runtimeBaked.isEmpty && arm.reopenedBaked.isEmpty && arm.runtimeTolerancePassed && arm.reopenedTokensMatch && arm.baseline == arm.candidate,"Invalid base arm")
            }
            try require(arm.baseline.count == configuration.validation.count && arm.candidate.count == arm.baseline.count && arm.baseline == arms[0].baseline,"Missing/mixed additive likelihood cases")
            for score in arm.baseline+arm.candidate { try score.validate() }
        }
        let passed = arms.allSatisfy(\.runtimeTolerancePassed)
        try require(status == (passed ? "verified-experimental-patches":"runtime-baked-tolerance-failed"),"Invalid additive status")
    }
    public static func load(from directory: URL) throws -> Self {
        let result = try JSONDecoder().decode(Self.self,from:JSONArtifact.readData(from:directory.appendingPathComponent("report.json"),maximumBytes:80*1024*1024)); try result.validate()
        var ledgers = [GenerationLedger]()
        for arm in result.arms {
            let ledgerURL = directory.appendingPathComponent(arm.generationFile)
            try require(ArtifactHash.file(ledgerURL) == arm.generationSHA256,"Generation ledger bytes changed")
            let ledger = try GenerationLedger.load(from:ledgerURL)
            try require(ledger.armID == arm.id && ledger.runID == result.runID && ledger.specificationSHA256 == result.specificationSHA256 && ledger.problems == result.configuration.generationProblems && ledger.settings == result.configuration.generation && ledger.modelArtifacts == result.modelArtifacts && ledger.producer == generationProducer,"Generation ledger provenance mismatch")
            ledgers.append(ledger)
            if let name = arm.patchFile {
                let file = directory.appendingPathComponent(name)
                try require(ArtifactHash.file(file) == arm.patchSHA256,"Additive patch bytes changed")
                let patch = try SafetensorsFile(url:file)
                try require(Set(patch.tensors.keys) == Set(arm.matrices.map { $0.site+".weight" }) && patch.metadata["koda.kind"] == "experimental-calibrated-additive-patch" && patch.metadata["koda.arm"] == arm.id && patch.metadata["koda.specification"] == result.specificationSHA256 && patch.metadata["koda.requires-exact-base"] == "true","Patch header/provenance differs from arm")
                for matrix in arm.matrices {
                    let descriptor = patch.tensors[matrix.site+".weight"]!
                    try require(descriptor.shape == matrix.shape && descriptor.dtype == ["float32":"F32","float16":"F16","bfloat16":"BF16"][matrix.weightDType],"Patch tensor shape/dtype differs from evidence")
                }
            }
        }
        let comparisons = try ledgers.dropFirst().map { try PairedGenerationComparison.compare(base:ledgers[0],candidate:$0,seed:42) }
        try require(JSONArtifact.encode(comparisons) == JSONArtifact.encode(result.comparisons),"Paired generation aggregates disagree with ledger")
        return result
    }
}
private struct AdditiveSpecification: Encodable { let configuration: AdditiveExperimentConfiguration; let artifacts: [String:String]; let producer: String }
func additiveFingerprint(_ config: AdditiveExperimentConfiguration, _ artifacts: [String:String]) throws -> String { sha256(try JSONArtifact.encode(AdditiveSpecification(configuration:config,artifacts:artifacts,producer:additiveProducer))) }

extension NativeExperiment {
    public static func additiveExperiment(directory: URL, configuration: AdditiveExperimentConfiguration, output: URL) async throws -> NativeAdditiveExperiment {
        try configuration.validate()
        let directory = try localModelDirectory(directory), hashes = try localArtifactHashes(directory), started = Date(), runID = UUID().uuidString
        let raw = try JSONSerialization.jsonObject(with:JSONArtifact.readData(from:directory.appendingPathComponent("config.json"),maximumBytes:1024*1024)) as? [String:Any]
        guard let family = raw?["model_type"] as? String, ["llama","qwen2"].contains(family), let layers = raw?["num_hidden_layers"] as? Int, let hidden = raw?["hidden_size"] as? Int, let heads = raw?["num_attention_heads"] as? Int, let kvHeads = raw?["num_key_value_heads"] as? Int else { throw KodaError.invalid("Additive calibration requires reviewed dense Llama/Qwen2 configuration") }
        try require(layers > 0 && heads > 0 && hidden > 0 && hidden%heads == 0 && kvHeads > 0 && kvHeads <= heads,"Invalid generation architecture dimensions")
        if let headDimension = raw?["head_dim"] as? Int { try require(headDimension == hidden/heads,"Explicit head dimension differs from bounded additive adapter") }
        var kvBytes = 8
        for dimension in [layers,kvHeads,hidden/heads,configuration.generation.maximumPrefixTokens+configuration.generation.maximumNewTokens] {
            let (next,overflow) = kvBytes.multipliedReportingOverflow(by:dimension); try require(!overflow && next <= 128*1024*1024,"Declared generation KV budget exceeds 128 MiB"); kvBytes = next
        }
        let stage = try StagingDirectory(destination:output,kind:"additive-experiment"); defer { stage.cleanup() }; let staging = stage.url
        let specification = try additiveFingerprint(configuration,hashes)
        let container = try await LLMModelFactory.shared.loadContainer(from:directory,using:LocalTokenizerLoader())
        let result = try await container.perform { context in
            try require((family == "llama" && context.model is LlamaModel) || (family == "qwen2" && context.model is Qwen2Model),"Additive runtime/configuration mismatch")
            let vocabulary = try activationVocabulary(context), registry = try traceRegistry(context.model)
            func tokens(_ text: String, bound: Int = 256) throws -> [Int] {
                let ids = context.tokenizer.encode(text:text,addSpecialTokens:true); try require(ids.count <= bound,"Additive prompt exceeds token bound"); try validateActivationTokens(ids,vocabulary:vocabulary); return ids
            }
            let allPrompts = configuration.calibration.map(\.prompt)+configuration.validation.map(\.prefix)+configuration.generationProblems.map(\.prompt)
            let allIDs = try allPrompts.map { try tokens($0) }; try require(Set(allIDs).count == allIDs.count,"Token-identical additive experiment splits")
            func forward(_ ids: [Int]) throws -> MLXArray {
                try Task.checkCancellation(); try validateActivationTokens(ids,vocabulary:vocabulary)
                let logits = context.model(LMInput.Text(tokens:MLXArray(ids).expandedDimensions(axis:0)),cache:nil,state:nil).logits
                try require(logits.nbytes <= 256*1024*1024,"Additive logits exceed byte budget"); eval(logits); return logits
            }
            let identity = try generationIdentity(context:context,directory:directory,settings:configuration.generation,vocabulary:vocabulary)
            func generation(_ arm: String) throws -> GenerationLedger {
                var samples = [GeneratedSample]()
                for problem in configuration.generationProblems {
                    for (index,seed) in configuration.generation.seeds.enumerated() {
                        samples.append(try generateSample(context:context,problem:problem,sampleIndex:index,seed:seed,arm:arm,settings:configuration.generation,stopIDs:identity.0,thinking:identity.1,vocabulary:vocabulary,kvBudget:128*1024*1024))
                    }
                }
                return try GenerationLedger(runID:runID,armID:arm,modelArtifacts:hashes,specificationSHA256:specification,settings:configuration.generation,problems:configuration.generationProblems,stopIDs:identity.0,thinking:identity.1,samples:samples,producer:generationProducer)
            }
            var calibrations = [WriterCalibration](), evidence = [AdditiveSourceEvidence](), editors = [AdditiveDenseEditor]()
            var physical = Set<ObjectIdentifier>(), preparedBytes = 0
            for site in configuration.sites {
                guard let module = registry.first(where: { $0.0 == site.path })?.1 as? Linear else { throw KodaError.invalid("Missing additive writer") }
                try require(physical.insert(ObjectIdentifier(module)).inserted,"Duplicate physical writer")
                try require(module.weight.size <= (256*1024*1024-preparedBytes)/8,"Prepared writer matrices exceed remaining budget")
                let editor = try AdditiveDenseEditor(module); preparedBytes += editor.matrix.values.count*8
                try require(preparedBytes <= 256*1024*1024,"Prepared writer matrices exceed 256 MiB")
                editors.append(editor)
                let residualPath: String
                switch site.residualQuantity {
                case .residualPreAttention: residualPath = "model.layers.\(site.layer).input_layernorm"
                case .residualPostAttention: residualPath = "model.layers.\(site.layer).post_attention_layernorm"
                default: try require(site.layer+1 < layers,"Final post-MLP residual observation unsupported"); residualPath = "model.layers.\(site.layer+1).input_layernorm"
                }
                var inputs = OnlineVectorMean(), positive = OnlineVectorMean(), negative = OnlineVectorMean(), meanNorm = 0.0
                for sample in configuration.calibration {
                    let ids = try tokens(sample.prompt), positions = sample.positions ?? [ids.count-1]
                    try require(positions.allSatisfy { ids.indices.contains($0) },"Calibration row outside prefix")
                    let baseline = try forward(ids), writer = WriterCaptureControl(positions:positions,tokens:ids.count), residual = SemanticCaptureControl(quantity:site.residualQuantity,positions:positions,tokens:ids.count)
                    let observed = try withRegisteredReplacements(context.model,requested:[site.path:CalibratedWriter(module,control:writer)]) {
                        try withObservedResidualNorm(context.model,path:residualPath,control:residual) { try forward(ids) }
                    }
                    try writer.check(); try residual.check()
                    try require(residual.shape[2] == editor.matrix.rows,"Residual direction and writer output axes differ")
                    let width = residual.shape[2]
                    for row in positions.indices {
                        try inputs.add(writer.inputs[row]); meanNorm += (writer.outputNorms[row]-meanNorm)/Double(inputs.count)
                        let values = Array(residual.values[row*width..<(row+1)*width]).map(Double.init)
                        if sample.group == "positive" { try positive.add(values) } else { try negative.add(values) }
                    }
                    evidence.append(AdditiveSourceEvidence(sampleID:sample.id,site:site.path,tokenIDs:ids,positions:positions,wrapperParity:try allPositionTraceParity(observed,baseline),restorationParity:try allPositionTraceParity(forward(ids),baseline)))
                }
                let mean = inputs.values, pos = positive.values, neg = negative.values, norm = meanNorm
                let fitted = try AdditiveRankOne(meanInput:mean,meanOutputNorm:norm,direction:zip(pos,neg).map(-),strength:configuration.strength)
                calibrations.append(try WriterCalibration(site:site,rowCount:inputs.count,positiveRows:positive.count,negativeRows:negative.count,meanInput:mean,meanOutputNorm:norm,positiveResidualMean:pos,negativeResidualMean:neg,fitted:fitted))
            }
            let plans = try configuration.validation.map { sample in
                try TeacherForcingPlan(prefix:tokens(sample.prefix,bound:configuration.scoring.maximumPrefixTokens),full:tokens(sample.prefix+sample.continuation,bound:383),mode:configuration.scoring.mode,maximumPrefix:configuration.scoring.maximumPrefixTokens,maximumContinuation:configuration.scoring.maximumContinuationTokens)
            }
            var baselineLogits = [MLXArray](), baselineBytes = 0
            for plan in plans {
                try require(plan.inputIDs.count*vocabulary*4 <= 128*1024*1024-baselineBytes,"Validation baseline cache exceeds conservative 128 MiB budget")
                let logits = try forward(plan.inputIDs); baselineBytes += logits.nbytes; baselineLogits.append(logits)
            }
            let baselineScores = try zip(baselineLogits,plans).map { try scoreLikelihoodRows($0,plan:$1) }
            let baseGeneration = try generation("base"); try baseGeneration.writeNew(to:staging.appendingPathComponent("base-generation.json"))
            var ledgers = [baseGeneration], arms = [AdditiveArmReport(id:"base",patchFile:nil,patchSHA256:nil,matrices:[],runtimeBaked:[],reopenedBaked:[],baseline:baselineScores,candidate:baselineScores,generationFile:"base-generation.json",generationSHA256:try ArtifactHash.file(staging.appendingPathComponent("base-generation.json")),runtimeTolerancePassed:true,reopenedTokensMatch:true)]
            var fittedNorms = [Double]()
            for armIndex in 0...configuration.controlSeeds.count {
                let seed = armIndex == 0 ? nil:configuration.controlSeeds[armIndex-1], arm = seed.map { "control-\($0)" } ?? "fitted"
                var baked = [String:Module](), runtime = [String:Module](), arrays = [String:MLXArray](), matrixEvidence = [AdditiveMatrixEvidence]()
                for index in editors.indices {
                    let calibration = calibrations[index], editor = editors[index], parameters: AdditiveRankOne, layer: Linear, actualNorm: Double
                    if let seed {
                        let proposed = try calibration.fitted.orthogonalControl(seed:seed &+ UInt64(index)*0x9e3779b9)
                        (parameters,layer,actualNorm) = try editor.matchedControl(proposed,target:fittedNorms[index],tolerance:configuration.controlNormRelativeTolerance)
                    } else {
                        parameters = calibration.fitted; (layer,actualNorm) = try editor.candidate(parameters); try require(actualNorm > 0,"Fitted edit vanished in storage rounding"); fittedNorms.append(actualNorm)
                    }
                    let path = configuration.sites[index].path
                    baked[path] = layer; runtime[path] = try RuntimeAdditiveWriter(editor.original,edit:parameters); arrays[path+".weight"] = layer.weight
                    matrixEvidence.append(AdditiveMatrixEvidence(site:path,parameters:parameters,controlSeed:seed,directionDotFitted:try Numerics.dot(parameters.outputDirection,calibration.fitted.outputDirection),expectedPreCastNorm:parameters.expectedFrobeniusNorm,actualPostCastNorm:actualNorm,fittedPostCastNorm:fittedNorms[index],controlRelativeNormError:seed == nil ? nil:abs(actualNorm-fittedNorms[index])/fittedNorms[index],weightDType:String(describing:layer.weight.dtype),shape:layer.weight.shape))
                }
                let runtimeLogits = try withRegisteredReplacements(context.model,requested:runtime) { try plans.map { try forward($0.inputIDs) } }
                let candidate = try withRegisteredReplacements(context.model,requested:baked) { () -> ([MLXArray],GenerationLedger) in
                    (try plans.map { try forward($0.inputIDs) },try generation(arm))
                }
                let differences = try zip(candidate.0,runtimeLogits).map { try allPositionTraceParity($0,$1) }
                let candidateScores = try plans.indices.map { try scoreLikelihoodRows(candidate.0[$0],plan:plans[$0],baseline:baselineLogits[$0]) }
                let patchFile = "\(arm).safetensors", patchURL = staging.appendingPathComponent(patchFile)
                try save(arrays:arrays,metadata:["koda.kind":"experimental-calibrated-additive-patch","koda.specification":specification,"koda.arm":arm,"koda.requires-exact-base":"true"],url:patchURL)
                let loaded = try loadArrays(url:patchURL); try require(Set(loaded.keys) == Set(arrays.keys),"Reopened additive patch tensor names differ")
                var replacements = [String:Module]()
                for index in editors.indices {
                    let path = configuration.sites[index].path, before = arrays[path+".weight"]!, after = loaded[path+".weight"]!
                    try require(before.shape == after.shape && before.dtype == after.dtype && before.asArray(Float.self).map(\.bitPattern) == after.asArray(Float.self).map(\.bitPattern),"Serialized additive weight bits changed")
                    let layer = Linear(weight:after,bias:editors[index].original.bias); layer.train(editors[index].original.training); if !editors[index].original.noGrad().isEmpty { layer.freeze(keys:Array(editors[index].original.noGrad())) }; replacements[path] = layer
                }
                let reopened = try withRegisteredReplacements(context.model,requested:replacements) { (try plans.map { try forward($0.inputIDs) },try generation(arm)) }
                let reopenedParity = try zip(reopened.0,candidate.0).map { try allPositionTraceParity($0,$1) }
                let tokensMatch = reopened.1.samples == candidate.1.samples
                try candidate.1.writeNew(to:staging.appendingPathComponent("\(arm)-generation.json")); ledgers.append(candidate.1)
                for index in plans.indices { try require(allPositionTraceParity(forward(plans[index].inputIDs),baselineLogits[index]).maximumError == 0,"Original model logits not restored") }
                arms.append(AdditiveArmReport(id:arm,patchFile:patchFile,patchSHA256:try ArtifactHash.file(patchURL),matrices:matrixEvidence,runtimeBaked:differences,reopenedBaked:reopenedParity,baseline:baselineScores,candidate:candidateScores,generationFile:"\(arm)-generation.json",generationSHA256:try ArtifactHash.file(staging.appendingPathComponent("\(arm)-generation.json")),runtimeTolerancePassed:differences.allSatisfy { $0.maximumError <= configuration.runtimeBakedTolerance },reopenedTokensMatch:tokensMatch))
            }
            let restoredGeneration = try generation("base"); try require(restoredGeneration.samples == baseGeneration.samples,"Base generation changed after all scoped edits")
            return NativeAdditiveExperiment(schemaVersion:1,runID:runID,configuration:configuration,modelArtifacts:hashes,producer:additiveProducer,specificationSHA256:specification,calibrations:calibrations,calibrationEvidence:evidence,arms:arms,comparisons:try ledgers.dropFirst().map { try PairedGenerationComparison.compare(base:baseGeneration,candidate:$0,seed:42) },elapsedSeconds:Date().timeIntervalSince(started),peakMLXBytes:Memory.peakMemory,status:arms.allSatisfy(\.runtimeTolerancePassed) ? "verified-experimental-patches":"runtime-baked-tolerance-failed",semantics:"Independent residual-contrast calibration, pooled selected rows; writer mean input and mean output L2 norm. Additive rank-one W[out,in], unchanged bias. Fitted plus multiple seeded orthogonal controls, with control strength adjusted using only realized post-cast matrix norm (24 evaluations, factor <=8); raw vectors/effective strengths stored. Temporary all-alias modules restored. Runtime Float32 input-dependent addition versus Double-baked/storage-cast weights explicitly compared; serialized patches reopened and every candidate token/prediction replayed. Base generation restored. Full-precision fresh bounded KV caches, explicit raw tokenizer/EOS/cap/sampler settings, immutable complete per-arm census, problem-level paired bootstrap. No search/audit selection, accepted-model export, quantized-weight editing, energy measurement or replication of 27B overthinking claims. Missing thinking boundaries leave token counts unclassified.")
        }
        try result.validate(); try require(localArtifactHashes(directory) == hashes,"Source artifacts changed during additive experiment")
        try JSONArtifact.writeNew(result,to:staging.appendingPathComponent("report.json")); try stage.publish(); return result
    }
}
