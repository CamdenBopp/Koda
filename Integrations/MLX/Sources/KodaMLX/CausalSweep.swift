import Foundation
import Koda
import MLX
import MLXLLM
import MLXLMCommon

public struct CausalPreservationResult: Codable, Sendable {
    public let id: String
    public let prefixTokenIDs: [Int]
    public let alignment: [InvocationTokenAlignment]
    public let scores: ContinuationScores
    public let restoration: TraceParityEvidence
}
public struct CausalSweepRecord: Codable, Sendable {
    public let pairID: String
    public let split: CausalSplit
    public let siteID: String
    public let sourceFile: String
    public let cleanPrefixTokenIDs: [Int]
    public let corruptedPrefixTokenIDs: [Int]
    public let clean: ContinuationScores
    public let patched: ContinuationScores
    public let effect: CausalEffect
    public let sourceRecaptureError: Double
    public let wrapperParity: TraceParityEvidence
    public let restorationParity: TraceParityEvidence
    public let preservation: [CausalPreservationResult]
}
public struct CausalSiteSummary: Codable, Sendable {
    public let siteID: String
    public let discoveryMeanNLLGain: Double
    public let discoveryInterval: ConfidenceInterval
    public let meanPreservationNLLChange: Double
    public let meanPreservationForwardKL: Double
    public let maximumPreservationNLLIncrease: Double?
    public let maximumPreservationForwardKL: Double?
}
private struct CausalSourceArtifact: Codable, Sendable {
    let invocation: InvocationSnapshot?
    let trace: MetadataTrace?
    let attention: AttentionContextSnapshot?
    let sourceParity: TraceParityEvidence
}
public struct NativeCausalSweep: Codable, Sendable {
    public let schemaVersion: Int
    public let configuration: CausalSweepConfiguration
    public let modelArtifacts: [String:String]
    public let producer: String
    public let specificationSHA256: String
    public let selectedSiteID: String?
    public let selectionRule: String
    public let summaries: [CausalSiteSummary]
    public let records: [CausalSweepRecord]
    public let auditMeanNLLGain: Double?
    public let auditInterval: ConfidenceInterval?
    public var selectionDecision: CausalSelectionDecision? = nil
    public var auditCaseCount: Int? = nil
    public let files: [String:String]
    public let elapsedSeconds: Double
    public let modelLoadCount: Int
    public let forwardCount: Int
    public let peakMLXBytes: Int
    public let semantics: String
    public func validate() throws {
        try configuration.validate()
        try require(!modelArtifacts.isEmpty && modelArtifacts.values.allSatisfy { $0.utf8.count == 64 } && files.count == records.count && Set(records.map(\.sourceFile)).count == records.count && files.allSatisfy { $0.key.hasPrefix("source-") && $0.key.hasSuffix(".json") && !$0.key.contains("/") && !$0.key.contains("..") && $0.value.utf8.count == 64 },"Invalid causal artifact manifest")
        try require(schemaVersion == (configuration.usesVersion2 ? 2:1) && producer == causalProducer(configuration) && modelLoadCount == 1 && forwardCount > 0 && elapsedSeconds.isFinite && elapsedSeconds >= 0,"Invalid causal sweep report")
        try require(specificationSHA256 == causalFingerprint(configuration,modelArtifacts),"Causal specification identity mismatch")
        try require(summaries.map(\.siteID) == configuration.sites.map(\.id),"Missing/extra causal site summary")
        let expected = configuration.pairs.flatMap { pair in configuration.sites.filter { pair.split == .discovery || $0.id == selectedSiteID }.map { pair.id+"/"+$0.id } }
        try require(records.count == expected.count && Set(records.map { $0.pairID+"/"+$0.siteID }) == Set(expected),"Missing/duplicate causal observations")
        for record in records {
            guard let pair = configuration.pairs.first(where: { $0.id == record.pairID }) else { throw KodaError.invalid("Unknown causal pair") }
            try require(pair.split == record.split && files[record.sourceFile] != nil,"Causal source/split mismatch")
            let expectedPositions = record.corruptedPrefixTokenIDs.count+record.patched.tokenCount-1
            try require(!record.cleanPrefixTokenIDs.isEmpty && !record.corruptedPrefixTokenIDs.isEmpty && record.cleanPrefixTokenIDs.count <= configuration.scoring.maximumPrefixTokens && record.corruptedPrefixTokenIDs.count <= configuration.scoring.maximumPrefixTokens && record.patched.tokenCount <= configuration.scoring.maximumContinuationTokens && (record.cleanPrefixTokenIDs+record.corruptedPrefixTokenIDs).allSatisfy { $0 >= 0 && $0 < record.wrapperParity.vocabulary },"Invalid causal token bounds")
            try require(record.clean.tokens.map(\.targetID) == record.patched.tokens.map(\.targetID) && record.clean.tokens.allSatisfy { $0.baselineNLL == $0.candidateNLL && $0.forwardKL == 0 } && record.wrapperParity.positions == expectedPositions && record.restorationParity.positions == expectedPositions && record.restorationParity.vocabulary == record.wrapperParity.vocabulary,"Causal parity/token coverage mismatch")
            try record.clean.validate(); try record.patched.validate(); try record.wrapperParity.validate(); try record.restorationParity.validate()
            try require(record.sourceRecaptureError.isFinite && record.sourceRecaptureError <= 1e-4 && record.sourceRecaptureError >= 0 && record.wrapperParity.maximumError <= 1e-4 && record.restorationParity.maximumError <= 1e-4,"Causal restoration/source verification failed")
            try require(record.effect == CausalEffect(cleanNLL:record.clean.candidateMeanNLL,corruptedNLL:record.patched.baselineMeanNLL,patchedNLL:record.patched.candidateMeanNLL),"Causal effect disagrees with tokens")
            try require(record.preservation.map(\.id) == configuration.preservation.map { $0.sample.id },"Missing preservation evidence")
            for (probe,declared) in zip(record.preservation,configuration.preservation) { try require(probe.alignment == declared.alignment && probe.prefixTokenIDs.count <= configuration.scoring.maximumPrefixTokens && probe.restoration.positions == probe.prefixTokenIDs.count+probe.scores.tokenCount-1,"Preservation alignment/coverage mismatch"); try probe.scores.validate(); try probe.restoration.validate(); try require(probe.restoration.maximumError <= 1e-4,"Preservation restore failed") }
        }
        let reconstructed = try summarizeCausal(records:records,configuration:configuration)
        try require(JSONArtifact.encode(summaries) == JSONArtifact.encode(reconstructed),"Causal site summary mismatch")
        let decision = try decideCausal(records:records,configuration:configuration)
        try require(selectedSiteID == decision.selectedSiteID,"Audit influenced causal selection")
        let audit = records.filter { $0.split == .audit }.map(\.effect.nllGain)
        if configuration.usesVersion2 {
            let ordered = [CausalSplit.discovery,.audit].flatMap { split in
                configuration.pairs.filter { $0.split == split }.flatMap { pair in configuration.sites.filter { split == .discovery || $0.id == selectedSiteID }.map { pair.id+"/"+$0.id } }
            }
            try require(records.map { $0.pairID+"/"+$0.siteID } == ordered,"Causal record order differs from declared execution order")
            let processedPairs = configuration.pairs.filter { $0.split == .discovery || selectedSiteID != nil }.count
            let expectedForwards = records.count*(5+2*configuration.preservation.count)+3*processedPairs+configuration.preservation.count
            try require(selectionDecision == decision && auditCaseCount == audit.count && forwardCount == expectedForwards,"Causal decision/coverage/forward-count mismatch")
        } else { try require(selectionDecision == nil && auditCaseCount == nil && selectedSiteID != nil,"Historical causal semantics changed") }
        if selectedSiteID == nil {
            try require(audit.isEmpty && auditMeanNLLGain == nil && auditInterval == nil,"Rejected discovery must not evaluate audit or invent audit metrics")
        } else {
            try require(!audit.isEmpty,"Selected site missing audit")
            try require(auditMeanNLLGain == audit.reduce(0,+)/Double(audit.count) && auditInterval == Uncertainty.bootstrapMean95(audit,seed:configuration.seed),"Audit summary mismatch")
        }
    }
    public static func load(from directory: URL) throws -> Self {
        let report = try JSONDecoder().decode(Self.self,from:JSONArtifact.readData(from:directory.appendingPathComponent("report.json"),maximumBytes:80*1024*1024)); try report.validate()
        for record in report.records {
            let url = directory.appendingPathComponent(record.sourceFile)
            let resource = try url.resourceValues(forKeys:[.isSymbolicLinkKey]); try require(resource.isSymbolicLink != true,"Causal source artifact is a symlink")
            let data = try JSONArtifact.readData(from:url,maximumBytes:64*1024*1024)
            try require(sha256(data) == report.files[record.sourceFile],"Causal source artifact hash mismatch")
            let source = try JSONDecoder().decode(CausalSourceArtifact.self,from:data)
            try source.sourceParity.validate(); try require(source.sourceParity.positions == record.cleanPrefixTokenIDs.count && source.sourceParity.maximumError <= 1e-4,"Causal source parity mismatch")
            let pair = report.configuration.pairs.first { $0.id == record.pairID }!, site = report.configuration.sites.first { $0.id == record.siteID }!
            if let invocation = source.invocation {
                try invocation.validate(); try source.trace?.validate()
                try require(site.kind == .linear && source.attention == nil && invocation.modelArtifacts == report.modelArtifacts && invocation.producer == invocationProducer && invocation.sourcePrompt == pair.cleanPrompt && invocation.inputTokenIDs == record.cleanPrefixTokenIDs && invocation.module.registeredPaths.contains(site.path!) && invocation.event.invocation == site.invocation && source.trace?.runID == invocation.traceRunID && source.trace?.outcome == .completed && source.trace?.events.contains(invocation.event) == true && source.trace?.modules.contains(invocation.module) == true && source.trace?.invocationCounts[invocation.module.id] == invocation.sourceInvocationCount,"Causal invocation source provenance mismatch")
            } else if let attention = source.attention {
                try attention.validate(); let observation = attention.observation
                try require(site.kind == .attentionContext && source.trace == nil && observation.modelArtifacts == report.modelArtifacts && observation.producer == attentionContextProducer && observation.prompt == pair.cleanPrompt && observation.inputTokenIDs == record.cleanPrefixTokenIDs && observation.layer == site.layer,"Causal attention source provenance mismatch")
            } else { throw KodaError.invalid("Missing causal source payload") }
        }
        return report
    }
}
func causalProducer(_ configuration: CausalSweepConfiguration) -> String {
    if !configuration.usesVersion2 { return "koda-causal-sweep-1;mlx-centered-float32-1;\(activationProducer)" }
    let numeric = configuration.resolvedNumerics == .batchedFloat32 ? "mlx-centered-float32-batched-1":"mlx-centered-float32-1"
    return "koda-causal-sweep-2;\(numeric);\(activationProducer)"
}
private struct CausalSpecification: Encodable { let configuration: CausalSweepConfiguration; let artifacts: [String:String]; let producer: String }
func causalFingerprint(_ configuration: CausalSweepConfiguration, _ artifacts: [String:String]) throws -> String { sha256(try JSONArtifact.encode(CausalSpecification(configuration:configuration,artifacts:artifacts,producer:causalProducer(configuration)))) }
func summarizeCausal(records: [CausalSweepRecord], configuration: CausalSweepConfiguration) throws -> [CausalSiteSummary] {
    try configuration.sites.map { site in
        let rows = records.filter { $0.siteID == site.id && $0.split == .discovery }, gains = rows.map(\.effect.nllGain)
        try require(!gains.isEmpty,"Missing discovery rows")
        let preservation = rows.flatMap(\.preservation)
        return CausalSiteSummary(siteID:site.id,discoveryMeanNLLGain:gains.reduce(0,+)/Double(gains.count),discoveryInterval:try Uncertainty.bootstrapMean95(gains,seed:configuration.seed),meanPreservationNLLChange:preservation.reduce(0) { $0+$1.scores.candidateMeanNLL-$1.scores.baselineMeanNLL }/Double(preservation.count),meanPreservationForwardKL:preservation.reduce(0) { $0+$1.scores.meanForwardKL }/Double(preservation.count),maximumPreservationNLLIncrease:configuration.usesVersion2 ? preservation.map { $0.scores.candidateMeanNLL-$0.scores.baselineMeanNLL }.max():nil,maximumPreservationForwardKL:configuration.usesVersion2 ? preservation.map { $0.scores.meanForwardKL }.max():nil)
    }
}
func decideCausal(records: [CausalSweepRecord], configuration: CausalSweepConfiguration) throws -> CausalSelectionDecision {
    let evidence = try configuration.sites.map { site -> CausalSelectionEvidence in
        let rows = records.filter { $0.siteID == site.id && $0.split == .discovery }
        let probes = rows.flatMap(\.preservation)
        try require(!rows.isEmpty && !probes.isEmpty,"Missing discovery selection evidence")
        return CausalSelectionEvidence(siteID:site.id,discoveryMeanNLLGain:rows.reduce(0) { $0+$1.effect.nllGain }/Double(rows.count),maximumPreservationNLLIncrease:probes.map { $0.scores.candidateMeanNLL-$0.scores.baselineMeanNLL }.max()!,maximumPreservationForwardKL:probes.map { $0.scores.meanForwardKL }.max()!)
    }
    return try CausalSelectionDecision.decide(evidence:evidence,policy:configuration.selectionPolicy)
}
extension NativeExperiment {
    public static func causalSweep(directory: URL, configuration: CausalSweepConfiguration, output: URL) async throws -> NativeCausalSweep {
        try configuration.validate()
        let directory = try localModelDirectory(directory), hashes = try localArtifactHashes(directory), started = Date()
        let raw = try JSONSerialization.jsonObject(with:JSONArtifact.readData(from:directory.appendingPathComponent("config.json"),maximumBytes:1024*1024)) as? [String:Any]
        let family = raw?["model_type"] as? String ?? ""
        if configuration.sites.contains(where: { $0.kind == .attentionContext }) { try require(["llama","qwen2"].contains(family),"Attention sweep requires exact Llama/Qwen2 configuration") }
        let stage = try StagingDirectory(destination:output,kind:"causal-sweep"); defer { stage.cleanup() }; let staging = stage.url
        let container = try await LLMModelFactory.shared.loadContainer(from:directory,using:LocalTokenizerLoader())
        let report = try await container.perform { context in
            let vocabulary = try activationVocabulary(context)
            let backend: NativeLikelihoodBackend = configuration.resolvedNumerics == .batchedFloat32 ? .mlxBatchedFloat32:.mlxFloat32
            var forwardCount = 0
            func forward(_ ids: [Int], byteBudget: Int = 256*1024*1024) throws -> MLXArray {
                try Task.checkCancellation(); try validateActivationTokens(ids,vocabulary:vocabulary); forwardCount += 1
                let logits = context.model(LMInput.Text(tokens:MLXArray(ids).expandedDimensions(axis:0)),cache:nil,state:nil).logits
                try require(logits.nbytes <= byteBudget,"Causal logits exceed available byte budget"); eval(logits); return logits
            }
            func tokens(_ prompt: String) throws -> [Int] {
                let ids = context.tokenizer.encode(text:prompt,addSpecialTokens:true)
                try require(ids.count <= configuration.scoring.maximumPrefixTokens,"Causal prefix exceeds token bound")
                try validateActivationTokens(ids,vocabulary:vocabulary); return ids
            }
            func plan(_ prompt: String, _ continuation: String) throws -> TeacherForcingPlan {
                let full = context.tokenizer.encode(text:prompt+continuation,addSpecialTokens:true)
                try validateActivationTokens(full,vocabulary:vocabulary)
                return try TeacherForcingPlan(prefix:tokens(prompt),full:full,mode:.fullContinuation,maximumPrefix:configuration.scoring.maximumPrefixTokens,maximumContinuation:configuration.scoring.maximumContinuationTokens)
            }
            let allPrefixes = try configuration.pairs.flatMap { try [tokens($0.cleanPrompt),tokens($0.corruptedPrompt)] } + configuration.preservation.map { try tokens($0.sample.prefix) }
            try require(Set(allPrefixes).count == allPrefixes.count,"Causal splits contain token-identical prompts")
            // Prepare every plan/alignment before any model mutation.
            let cleanPlans = try configuration.pairs.map { try plan($0.cleanPrompt,$0.continuation) }
            let corruptPlans = try configuration.pairs.map { try plan($0.corruptedPrompt,$0.continuation) }
            let probePlans = try configuration.preservation.map { try plan($0.sample.prefix,$0.sample.continuation) }
            for (i,pair) in configuration.pairs.enumerated() {
                let cleanIDs = try tokens(pair.cleanPrompt), targetIDs = try tokens(pair.corruptedPrompt)
                try require(cleanPlans[i].targetIDs == corruptPlans[i].targetIDs,"Clean/corrupt continuations tokenize differently")
                for probe in configuration.preservation { try require(probe.alignment.allSatisfy { cleanIDs.indices.contains($0.sourcePosition) && (try? tokens(probe.sample.prefix).indices.contains($0.targetPosition)) == true },"Preservation mapping outside prefix") }
                try require(pair.alignment.allSatisfy { cleanIDs.indices.contains($0.sourcePosition) && targetIDs.indices.contains($0.targetPosition) },"Causal mapping outside prefix")
            }
            var probeBaselines = [MLXArray](), probeBytes = 0
            for plan in probePlans {
                let logits = try forward(plan.inputIDs,byteBudget:128*1024*1024-probeBytes)
                probeBytes += logits.nbytes; probeBaselines.append(logits)
            }
            var records = [CausalSweepRecord](), files = [String:String](), storedBytes = 0
            var selected: String?
            for split in [CausalSplit.discovery,.audit] {
                if split == .audit {
                    selected = try decideCausal(records:records,configuration:configuration).selectedSiteID
                    if selected == nil { break } // no audit model calls when discovery has no feasible site
                }
                for (pairIndex,pair) in configuration.pairs.enumerated() where pair.split == split {
                    let sourceIDs = try tokens(pair.cleanPrompt), targetIDs = try tokens(pair.corruptedPrompt)
                    let cleanLogits = try forward(cleanPlans[pairIndex].inputIDs), corruptedLogits = try forward(corruptPlans[pairIndex].inputIDs), sourceBaseline = try forward(sourceIDs)
                    let cleanScores = try scoreLikelihoodRows(cleanLogits,plan:cleanPlans[pairIndex],backend:backend)
                    let sourcePositions = Set(pair.alignment.map(\.sourcePosition)+configuration.preservation.flatMap { $0.alignment.map(\.sourcePosition) }).sorted()
                    for (siteIndex,site) in configuration.sites.enumerated() where split == .discovery || site.id == selected {
                        try Task.checkCancellation()
                        let source: CausalSourceArtifact, sourceError: Double
                        if site.kind == .linear {
                            let selection = InvocationSelection(path:site.path!,invocation:site.invocation!)
                            func capture() throws -> (MLXArray,CapturedInvocation,MetadataTrace) {
                                let (result,trace) = try withTracedProjections(context.model,paths:[selection.path],limits:TraceLimits(),capture:InvocationCaptureRequest(selection:selection,positions:sourcePositions)) { control in
                                    let logits = try forward(sourceIDs); try control.check(); return (logits,control.captured!)
                                }; return (result.0,result.1,trace)
                            }
                            let (observed,payload,trace) = try capture(), (_,again,repeated) = try capture()
                            try require(payload.module == again.module && payload.event == again.event && trace.invocationCounts == repeated.invocationCounts && payload.values.count == again.values.count,"Source invocation profile changed")
                            sourceError = zip(payload.values,again.values).map { abs(Double($0)-Double($1)) }.max() ?? 0
                            let snapshot = try InvocationSnapshot(modelArtifacts:hashes,producer:invocationProducer,sourcePrompt:pair.cleanPrompt,inputTokenIDs:sourceIDs,traceRunID:trace.runID,module:payload.module,event:payload.event,sourceInvocationCount:trace.invocationCounts[payload.module.id],positions:sourcePositions,values:payload.values)
                            source = CausalSourceArtifact(invocation:snapshot,trace:trace,attention:nil,sourceParity:try allPositionTraceParity(observed,sourceBaseline))
                        } else {
                            func capture() throws -> (MLXArray,SemanticCaptureControl) {
                                let control = SemanticCaptureControl(quantity:.attentionContext,positions:sourcePositions,tokens:sourceIDs.count)
                                forwardCount += 1
                                return (try attentionContextForward(context:context,ids:sourceIDs,layer:site.layer!,observer:control),control)
                            }
                            let (observed,control) = try capture(), (_,again) = try capture()
                            try require(control.shape == again.shape && control.dtype == again.dtype && control.values.count == again.values.count,"Attention source profile changed")
                            sourceError = zip(control.values,again.values).map { abs(Double($0)-Double($1)) }.max() ?? 0
                            let observation = try SemanticSnapshot(modelArtifacts:hashes,producer:attentionContextProducer,modelType:family,layer:site.layer!,quantity:.attentionContext,source:"runtime-cache-attention",prompt:pair.cleanPrompt,inputTokenIDs:sourceIDs,originalShape:control.shape,dtype:control.dtype,positions:sourcePositions,values:control.values)
                            source = CausalSourceArtifact(invocation:nil,trace:nil,attention:try AttentionContextSnapshot(observation:observation),sourceParity:try allPositionTraceParity(observed,sourceBaseline))
                        }
                        try require(sourceError <= 1e-4 && source.sourceParity.maximumError <= 1e-4,"Causal source recapture/parity failed")
                        func patched(_ ids: [Int], prefixIDs: [Int], alignment: [InvocationTokenAlignment]?) throws -> MLXArray {
                            if let snapshot = source.invocation {
                                let patch = try alignment.map { try InvocationPatchPlan(snapshot:snapshot,target:InvocationSelection(path:site.path!,invocation:site.invocation!),targetTokenIDs:prefixIDs,alignment:$0,modelArtifacts:hashes,producer:invocationProducer) }
                                return try withTracedProjections(context.model,paths:[site.path!],limits:TraceLimits(),patch:patch) { _ in try forward(ids) }.0
                            }
                            let control = try alignment.map { try AttentionContextPatchControl(AttentionContextPatchPlan(snapshot:source.attention!,targetTokenIDs:prefixIDs,alignment:$0,modelArtifacts:hashes,producer:attentionContextProducer,layer:site.layer!)) }
                            forwardCount += 1
                            return try attentionContextForward(context:context,ids:ids,layer:site.layer!,patch:control)
                        }
                        let unmodified = try patched(corruptPlans[pairIndex].inputIDs,prefixIDs:targetIDs,alignment:nil)
                        let wrapper = try allPositionTraceParity(unmodified,corruptedLogits)
                        let candidate = try patched(corruptPlans[pairIndex].inputIDs,prefixIDs:targetIDs,alignment:pair.alignment)
                        let scores = try scoreLikelihoodRows(candidate,plan:corruptPlans[pairIndex],baseline:corruptedLogits,backend:backend)
                        let restored = try allPositionTraceParity(forward(corruptPlans[pairIndex].inputIDs),corruptedLogits)
                        var preservation = [CausalPreservationResult]()
                        for (index,probe) in configuration.preservation.enumerated() {
                            let prefixIDs = try tokens(probe.sample.prefix)
                            let logits = try patched(probePlans[index].inputIDs,prefixIDs:prefixIDs,alignment:probe.alignment)
                            let evidence = try scoreLikelihoodRows(logits,plan:probePlans[index],baseline:probeBaselines[index],backend:backend)
                            preservation.append(CausalPreservationResult(id:probe.sample.id,prefixTokenIDs:prefixIDs,alignment:probe.alignment,scores:evidence,restoration:try allPositionTraceParity(forward(probePlans[index].inputIDs),probeBaselines[index])))
                        }
                        let name = "source-\(pairIndex)-\(siteIndex).json", data = try JSONArtifact.encode(source)
                        storedBytes += data.count; try require(storedBytes <= 256*1024*1024,"Sweep source artifacts exceed 256 MiB")
                        try data.write(to:staging.appendingPathComponent(name),options:.withoutOverwriting); files[name] = sha256(data)
                        records.append(CausalSweepRecord(pairID:pair.id,split:split,siteID:site.id,sourceFile:name,cleanPrefixTokenIDs:sourceIDs,corruptedPrefixTokenIDs:targetIDs,clean:cleanScores,patched:scores,effect:try CausalEffect(cleanNLL:cleanScores.candidateMeanNLL,corruptedNLL:scores.baselineMeanNLL,patchedNLL:scores.candidateMeanNLL),sourceRecaptureError:sourceError,wrapperParity:wrapper,restorationParity:restored,preservation:preservation))
                    }
                }
            }
            let audit = records.filter { $0.split == .audit }.map(\.effect.nllGain)
            let decision = try decideCausal(records:records,configuration:configuration)
            return NativeCausalSweep(schemaVersion:configuration.usesVersion2 ? 2:1,configuration:configuration,modelArtifacts:hashes,producer:causalProducer(configuration),specificationSHA256:try causalFingerprint(configuration,hashes),selectedSiteID:selected,selectionRule:configuration.usesVersion2 ? "declared discovery recovery and worst donor/probe preservation constraints; maximum feasible discovery mean NLL gain; first declared feasible tie; frozen before audit":"maximum discovery equal-case mean NLL gain; ties choose first declared site; frozen before audit; preservation reported separately",summaries:try summarizeCausal(records:records,configuration:configuration),records:records,auditMeanNLLGain:audit.isEmpty ? nil:audit.reduce(0,+)/Double(audit.count),auditInterval:audit.isEmpty ? nil:try Uncertainty.bootstrapMean95(audit,seed:configuration.seed),selectionDecision:configuration.usesVersion2 ? decision:nil,auditCaseCount:configuration.usesVersion2 ? audit.count:nil,files:files,elapsedSeconds:Date().timeIntervalSince(started),modelLoadCount:1,forwardCount:forwardCount,peakMLXBytes:Memory.peakMemory,semantics:"Clean source prefix patched into corrupted prefix at explicitly mapped positions. Full gold-prefix teacher forcing; fresh nil state. Selected Linear invocation or pre-output-projection per-head attention context, never a full residual replacement. Recovery is unclipped NLL gain divided by positive clean-corrupt gap >1e-6, otherwise unavailable. Preservation reports token NLL/KL on separate prompts. Float32 MLX reductions; ordered host Double aggregates. Audit never selects a site. Bootstrap resamples cases, is exploratory after selection and does not correct multiple comparisons. Source artifacts retain exact tokens/values and recapture/parity evidence. One exclusive model container; no weight edits.")
        }
        try report.validate(); try require(localArtifactHashes(directory) == hashes,"Model artifacts changed during causal sweep")
        try require(JSONArtifact.encode(report).count <= 80*1024*1024,"Sweep report exceeds JSON budget")
        try JSONArtifact.writeNew(report,to:staging.appendingPathComponent("report.json"))
        let rows = report.summaries.map { summary in
            let decision = report.selectionDecision?.candidates.first { $0.evidence.siteID == summary.siteID }
            let eligibility = decision.map { $0.checks.isEmpty ? "unconstrained":($0.feasible ? "feasible":"rejected: "+$0.checks.filter { !$0.passed }.map(\.metric).joined(separator:", ")) } ?? "unconstrained"
            return "<tr><td>\(html(summary.siteID))</td><td>\(summary.discoveryMeanNLLGain)</td><td>\(summary.meanPreservationNLLChange)</td><td>\(summary.meanPreservationForwardKL)</td><td>\(html(eligibility))</td></tr>"
        }.joined()
        let auditText: String
        if let gain = report.auditMeanNLLGain, let interval = report.auditInterval {
            auditText = "Held-out audit mean NLL gain: \(gain), 95% case bootstrap [\(interval.lower), \(interval.upper)]."
        } else { auditText = "No feasible discovery site. Audit inference was skipped; audit metrics are unavailable." }
        let page = "<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><title>Koda causal sweep</title><style>body{font:16px system-ui;margin:2rem;max-width:1100px}td,th{padding:12px;text-align:left;border-bottom:1px solid #ddd}table{border-collapse:collapse}.table{overflow-x:auto}</style><h1>Koda causal sweep</h1><p>Selected on discovery: <b>\(html(report.selectedSiteID ?? "none"))</b>. \(auditText)</p><div class=table><table><tr><th>Site</th><th>Discovery NLL gain ↑</th><th>Mean preservation NLL change ↓</th><th>Mean preservation KL ↓</th><th>Discovery eligibility</th></tr>\(rows)</table></div><p>\(html(report.selectionRule)). Policy bounds use the worst individual discovery donor/probe, not the displayed mean. Positive gain means lower NLL for the clean answer. These fixtures do not establish general quality or preservation.</p><p><a href=report.json>Complete checks, uncertainty, token, provenance and restoration evidence</a></p></html>"

        try Data(page.utf8).write(to:staging.appendingPathComponent("report.html"),options:.withoutOverwriting)
        try stage.publish(); return report
    }
}
private func html(_ string: String) -> String { string.replacingOccurrences(of:"&",with:"&amp;").replacingOccurrences(of:"<",with:"&lt;").replacingOccurrences(of:">",with:"&gt;").replacingOccurrences(of:"\"",with:"&quot;") }
