import Foundation
import KodaCore
import KodaNumerics
import KodaSerialization

public enum ExpertActivation: String, Codable, Sendable { case silu, geluTanh }
public struct GatedExpert: Codable, Equatable, Sendable {
    public let gate: Matrix
    public let up: Matrix
    public let down: Matrix
    public let activation: ExpertActivation
    public init(gate: Matrix, up: Matrix, down: Matrix, activation: ExpertActivation = .silu) throws { self.gate = gate; self.up = up; self.down = down; self.activation = activation; try validate() }
    public func validate() throws {
        _ = try gate.validated(); _ = try up.validated(); _ = try down.validated()
        try require((1...1024).contains(gate.columns) && (1...4096).contains(gate.rows) && gate.rows == up.rows && gate.columns == up.columns && down.rows == gate.columns && down.columns == gate.rows && gate.values.count*3 <= 2_097_152,"Invalid bounded gated expert shapes")
    }
    public func output(_ input: [Double]) throws -> [Double] {
        try validate(); let g = try gate.applied(to:input), u = try up.applied(to:input)
        let hidden = zip(g,u).map { gate,up in
            let a: Double
            switch activation {
            case .silu: a = gate >= 0 ? gate/(1+exp(-gate)):gate*exp(gate)/(1+exp(gate))
            case .geluTanh: a = 0.5*gate*(1+tanh(sqrt(2/Double.pi)*(gate+0.044715*gate*gate*gate)))
            }
            return a*up
        }
        return try down.applied(to:hidden)
    }
}
public struct ExpertMoEBlock: Codable, Equatable, Sendable {
    public let router: Matrix
    public let experts: [GatedExpert]
    public let scales: [Double]
    public let topK: Int
    public let policy: ExpertRoutingPolicy
    public let originalExpertIDs: [Int]
    public let adapter: LowRankAdapter?
    public init(router: Matrix, experts: [GatedExpert], topK: Int, policy: ExpertRoutingPolicy = .allSoftmaxRenormalized, scales: [Double]? = nil, originalExpertIDs: [Int]? = nil, adapter: LowRankAdapter? = nil) throws {
        self.router = router; self.experts = experts; self.topK = topK; self.policy = policy; self.scales = scales ?? experts.map { _ in 1 }; self.originalExpertIDs = originalExpertIDs ?? Array(experts.indices); self.adapter = adapter; try validate()
    }
    public func validate() throws {
        _ = try router.validated()
        try require((1...32).contains(experts.count) && router.rows == experts.count && (1...experts.count).contains(topK) && scales.count == experts.count && scales.allSatisfy { $0.isFinite && $0 >= 0 } && originalExpertIDs.count == experts.count && originalExpertIDs == originalExpertIDs.sorted() && Set(originalExpertIDs).count == experts.count && originalExpertIDs.allSatisfy { $0 >= 0 && $0 < 4096 },"Invalid reference MoE/router census")
        for expert in experts { try expert.validate(); try require(expert.gate.columns == router.columns,"Expert/router input mismatch") }
        try require(experts.reduce(0) { $0+$1.gate.values.count*3 } <= 2_097_152,"Reference expert-bank coefficient budget exceeded")
        if let adapter { try adapter.validate(); try require(adapter.inputWidth == router.columns && adapter.outputWidth == router.columns,"Block adapter dimensions differ") }
    }
    public func observe(_ input: [Double], id: String) throws -> (output: [Double],observation: ExpertObservation) {
        try validate()
        let route = try ExpertRouter.route(logits:router.applied(to:input),topK:topK,policy:policy,scales:scales)
        let values = try route.expertIDs.map { try experts[$0].output(input) }
        var output = input
        for slot in values.indices { for column in input.indices { output[column] += route.weights[slot]*values[slot][column] } }
        if let adapter { output = zip(output,try adapter.output(input)).map(+) }
        try require(output.allSatisfy(\.isFinite),"Reference MoE output overflow")
        return (output,ExpertObservation(id:id,expertIDs:route.expertIDs,routingWeights:route.weights,outputNorms:try values.map { try VectorNorm.l2($0) }))
    }
    public func output(_ input: [Double]) throws -> [Double] { try observe(input,id:"forward").output }
    public func pruned(_ selection: ExpertSelection) throws -> Self {
        try validate(); try selection.validate()
        try require(selection.originalExpertCount == experts.count && selection.originalTopK == topK && adapter == nil,"Selection requires an unadapted matching bank and current calibration")
        let routerRows = selection.retainedIDs.flatMap { id in Array(router.values[id*router.columns..<(id+1)*router.columns]) }
        return try Self(router:Matrix(rows:selection.retainedIDs.count,columns:router.columns,values:routerRows),experts:selection.retainedIDs.map { experts[$0] },topK:selection.prunedTopK,policy:policy,scales:selection.retainedIDs.map { scales[$0] },originalExpertIDs:selection.retainedIDs.map { originalExpertIDs[$0] })
    }
    public func withAdapter(_ adapter: LowRankAdapter) throws -> Self { try Self(router:router,experts:experts,topK:topK,policy:policy,scales:scales,originalExpertIDs:originalExpertIDs,adapter:adapter) }
}
public struct PruningReferenceReport: Codable, Sendable {
    public let schemaVersion: Int
    public let producer: String
    public let credit: String
    public let selections: [ExpertSelection]
    public let healing: [HealingFit]
    public let unhealedEvaluationPin: Double
    public let healedEvaluationPin: Double
    public let teacherExpertCount: Int
    public let studentExpertCount: Int
    public let files: [String:String]
    public let semantics: String
}
public enum PruningReference {
    private static let filenames = ["teacher.json","student-pruned.json","student-healed.json","training.json","evaluation.json","teacher-weights.safetensors","expert-pruning.json","expert-observations.json","healing-configuration.json","healing-samples.json"]
    private static func tensors(_ block: ExpertMoEBlock) -> [(String,[Int],[Double])] {
        let e = block.experts.count, d = block.router.columns, h = block.experts[0].gate.rows
        return [("router",[e,d],block.router.values),("experts.gate",[e,h,d],block.experts.flatMap { $0.gate.values }),("experts.up",[e,h,d],block.experts.flatMap { $0.up.values }),("experts.down",[e,d,h],block.experts.flatMap { $0.down.values }),("expert-scales",[e],block.scales)]
    }
    private static func float64Bytes(_ values: [Double]) -> Data {
        var data = Data()
        for value in values { var bits = value.bitPattern.littleEndian; withUnsafeBytes(of:&bits) { data.append(contentsOf:$0) } }; return data
    }
    private static func writeWeights(_ block: ExpertMoEBlock, to url: URL) throws {
        var header: [String:Any] = ["__metadata__":["koda_fixture":"untrained single-bank vector MoE; "+shearsCredit]], offset = 0, payload = Data()
        for (name,shape,values) in tensors(block) { let bytes = float64Bytes(values); header[name] = ["dtype":"F64","shape":shape,"data_offsets":[offset,offset+bytes.count]]; offset += bytes.count; payload.append(bytes) }
        var bytes = try JSONSerialization.data(withJSONObject:header,options:[.sortedKeys,.withoutEscapingSlashes]); while bytes.count%8 != 0 { bytes.append(0x20) }
        var size = UInt64(bytes.count).littleEndian, data = withUnsafeBytes(of:&size) { Data($0) }; data.append(bytes); data.append(payload)
        try data.write(to:url,options:.withoutOverwriting)
    }
    private static func forward(_ model: [ExpertMoEBlock], rows: [[Double]]) throws -> [[Double]] {
        try rows.map { row in try model.reduce(row) { try $1.output($0) } }
    }
    /// Deterministic untrained fixture. Frozen seeds/data/steps; held-out loss never selects a fit.
    public static func run(output: URL) throws -> PruningReferenceReport {
        var rng = SeededRandom(seed:614)
        func matrix(_ rows: Int,_ columns: Int,_ scale: Double) throws -> Matrix { try Matrix(rows:rows,columns:columns,values:(0..<rows*columns).map { _ in scale*rng.normal() }) }
        var teacher = [ExpertMoEBlock]()
        for _ in 0..<2 {
            let experts = try (0..<4).map { _ in try GatedExpert(gate:matrix(5,3,0.5),up:matrix(5,3,0.5),down:matrix(3,5,0.3)) }
            teacher.append(try ExpertMoEBlock(router:matrix(4,3,0.7),experts:experts,topK:2))
        }
        let training = (0..<32).map { _ in (0..<3).map { _ in 2*rng.uniform()-1 } }
        let evaluation = (0..<16).map { _ in (0..<3).map { _ in 2*rng.uniform()-1 } }
        try require(Set(training).isDisjoint(with:Set(evaluation)),"Reference training/evaluation overlap")
        return try execute(teacher:teacher,training:training,evaluation:evaluation,output:output)
    }
    private static func execute(teacher: [ExpertMoEBlock], training: [[Double]], evaluation: [[Double]], output: URL) throws -> PruningReferenceReport {
        let originalHash = sha256(try JSONArtifact.encode(teacher))
        let stage = try StagingDirectory(destination:output,kind:"pruning-reference"); defer { stage.cleanup() }
        var frontier = training, unhealed = [ExpertMoEBlock](), healed = [ExpertMoEBlock](), selections = [ExpertSelection](), fits = [HealingFit]()
        for block in teacher.indices {
            try Task.checkCancellation()
            let observed = try frontier.enumerated().map { try teacher[block].observe($0.element,id:"training-\($0.offset)") }
            let selection = try ExpertSelection(expertCount:4,topK:2,keepCount:2,method:.reap,observations:observed.map(\.observation))
            let pruned = try teacher[block].pruned(selection)
            let samples = try frontier.indices.map { try HealingSample(input:frontier[$0],baseOutput:pruned.output(frontier[$0]),teacherOutput:observed[$0].output) }
            let initial = try LowRankAdapter(inputWidth:3,outputWidth:3,rank:2,scale:2,seed:UInt64(705+block))
            let fit = try LowRankHealer.fit(adapter:initial,samples:samples,settings:HealingSettings(steps:80,learningRate:0.001,weightDecay:0))
            if block == 0 {
                try writeWeights(teacher[0],to:stage.url.appendingPathComponent("teacher-weights.safetensors"))
                let config = try ExpertPruningConfiguration(expertCount:4,topK:2,keepCount:2,tensors:tensors(teacher[0]).map { ExpertTensorAxis(name:$0.0) })
                try JSONArtifact.writeNew(config,to:stage.url.appendingPathComponent("expert-pruning.json"))
                try JSONArtifact.writeNew(observed.map(\.observation),to:stage.url.appendingPathComponent("expert-observations.json"))
                let healingConfig = try AdapterHealingConfiguration(sourceModelSHA256:originalHash,inputWidth:3,outputWidth:3,rank:2,scale:2,seed:705,settings:fit.settings)
                try JSONArtifact.writeNew(healingConfig,to:stage.url.appendingPathComponent("healing-configuration.json"))
                try JSONArtifact.writeNew(samples,to:stage.url.appendingPathComponent("healing-samples.json"))
            }
            selections.append(selection); fits.append(fit); unhealed.append(pruned); healed.append(try pruned.withAdapter(fit.adapter))
            frontier = observed.map(\.output) // teacher-clean frontier, never student states or evaluation data
        }
        let teacherEvaluation = try forward(teacher,rows:evaluation), baseEvaluation = try forward(unhealed,rows:evaluation), healedEvaluation = try forward(healed,rows:evaluation)
        let before = try TeacherPin.evaluate(teacher:teacherEvaluation,student:baseEvaluation,weights:evaluation.map { _ in 1 }).loss
        let after = try TeacherPin.evaluate(teacher:teacherEvaluation,student:healedEvaluation,weights:evaluation.map { _ in 1 }).loss
        try require(sha256(JSONArtifact.encode(teacher)) == originalHash,"Reference healing mutated the teacher")
        try JSONArtifact.writeNew(teacher,to:stage.url.appendingPathComponent("teacher.json"))
        try JSONArtifact.writeNew(unhealed,to:stage.url.appendingPathComponent("student-pruned.json"))
        try JSONArtifact.writeNew(healed,to:stage.url.appendingPathComponent("student-healed.json"))
        try JSONArtifact.writeNew(training,to:stage.url.appendingPathComponent("training.json"))
        try JSONArtifact.writeNew(evaluation,to:stage.url.appendingPathComponent("evaluation.json"))
        var files = [String:String]()
        for name in filenames { files[name] = try ArtifactHash.file(stage.url.appendingPathComponent(name)) }
        let report = PruningReferenceReport(schemaVersion:1,producer:"koda-pruning-reference-1;float64;silu;lowest-id-ties;block-sequential-clean-input",credit:shearsCredit,selections:selections,healing:fits,unhealedEvaluationPin:before,healedEvaluationPin:after,teacherExpertCount:8,studentExpertCount:4,files:files,semantics:"Explicitly untrained two-block vector MoE fixture, not a language model or Gemma/Qwen reproduction. Each block adds its expert mixture to the input. Separate shared block-residual adapters, not upstream per-expert/attention/router adapter coverage. Frozen teacher-clean inputs; train one block/optimizer at a time without cross-block gradients, fixed steps, no global multi-block-gradient-equivalence claim. Float64 normalized hidden-state pin and uncorrected-moment AdamW. Calibration/training uses only 32 training rows; 16 held-out rows report final stacked-state agreement only. No quality-based checkpoint selection, quantization, QAT, casting, language accuracy, resume or accepted-model export. Original teacher frozen; every saved model reopens and replays.")
        try JSONArtifact.writeNew(report,to:stage.url.appendingPathComponent("report.json"))
        _ = try verify(run:stage.url)
        try stage.publish(); return report
    }
    @discardableResult public static func verify(run: URL) throws -> PruningReferenceReport {
        let report = try pruningLoad(PruningReferenceReport.self,from:run.appendingPathComponent("report.json"))
        let sidecars = Set(report.files.keys) == Set(filenames)
        let initialFiles = Set(["teacher.json","student-pruned.json","student-healed.json","training.json","evaluation.json"])
        try require(report.schemaVersion == 1 && report.producer == "koda-pruning-reference-1;float64;silu;lowest-id-ties;block-sequential-clean-input" && report.credit == shearsCredit && (sidecars || Set(report.files.keys) == initialFiles),"Invalid pruning reference report")
        for (name,hash) in report.files { try require(ArtifactHash.file(run.appendingPathComponent(name)) == hash,"Reference artifact changed: \(name)") }
        let teacher = try pruningLoad([ExpertMoEBlock].self,from:run.appendingPathComponent("teacher.json")), pruned = try pruningLoad([ExpertMoEBlock].self,from:run.appendingPathComponent("student-pruned.json")), healed = try pruningLoad([ExpertMoEBlock].self,from:run.appendingPathComponent("student-healed.json"))
        let training = try pruningLoad([[Double]].self,from:run.appendingPathComponent("training.json")), evaluation = try pruningLoad([[Double]].self,from:run.appendingPathComponent("evaluation.json"))
        try require(teacher.count == 2 && pruned.count == 2 && healed.count == 2 && report.selections.count == 2 && report.healing.count == 2 && training.count == 32 && evaluation.count == 16 && (training+evaluation).allSatisfy { $0.count == 3 && $0.allSatisfy(\.isFinite) } && Set(training).isDisjoint(with:Set(evaluation)),"Invalid reference model/data census")
        var frontier = training
        for block in teacher.indices {
            try teacher[block].validate(); try pruned[block].validate(); try healed[block].validate()
            try require(teacher[block].experts.count == 4 && teacher[block].topK == 2 && teacher[block].adapter == nil,"Reference teacher is not the unadapted full bank")
            let observations = try frontier.enumerated().map { try teacher[block].observe($0.element,id:"training-\($0.offset)") }
            let selection = try ExpertSelection(expertCount:4,topK:2,keepCount:2,method:.reap,observations:observations.map(\.observation))
            try require(selection == report.selections[block] && teacher[block].pruned(selection) == pruned[block],"Expert selection/model pruning replay differs")
            let samples = try frontier.indices.map { try HealingSample(input:frontier[$0],baseOutput:pruned[block].output(frontier[$0]),teacherOutput:observations[$0].output) }
            let initial = try LowRankAdapter(inputWidth:3,outputWidth:3,rank:2,scale:2,seed:UInt64(705+block))
            let fit = try LowRankHealer.fit(adapter:initial,samples:samples,settings:HealingSettings(steps:80,learningRate:0.001,weightDecay:0))
            try require(fit == report.healing[block] && pruned[block].withAdapter(fit.adapter) == healed[block],"Fixed-step teacher-guided healing replay differs")
            if block == 0 && sidecars {
                let weights = try SafetensorsFile(url:run.appendingPathComponent("teacher-weights.safetensors"))
                let expected = tensors(teacher[0]); try require(Set(weights.tensors.keys) == Set(expected.map { $0.0 }),"Fixture weight census differs")
                for (name,shape,values) in expected { try require(weights.tensors[name]!.dtype == "F64" && weights.tensors[name]!.shape == shape && weights.payloadSHA256(of:name) == sha256(float64Bytes(values)),"Fixture weight bytes differ") }
                let config = try ExpertPruningConfiguration(expertCount:4,topK:2,keepCount:2,tensors:expected.map { ExpertTensorAxis(name:$0.0) })
                let healingConfig = try AdapterHealingConfiguration(sourceModelSHA256:sha256(JSONArtifact.encode(teacher)),inputWidth:3,outputWidth:3,rank:2,scale:2,seed:705,settings:fit.settings)
                try require(config == ExpertPruningConfiguration.load(from:run.appendingPathComponent("expert-pruning.json")) && observations.map(\.observation) == pruningLoad([ExpertObservation].self,from:run.appendingPathComponent("expert-observations.json")) && samples == pruningLoad([HealingSample].self,from:run.appendingPathComponent("healing-samples.json")) && healingConfig == AdapterHealingConfiguration.load(from:run.appendingPathComponent("healing-configuration.json")),"Exported reference configurations/evidence differ")
            }
            frontier = observations.map(\.output)
        }
        let target = try forward(teacher,rows:evaluation)
        let before = try TeacherPin.evaluate(teacher:target,student:forward(pruned,rows:evaluation),weights:evaluation.map { _ in 1 }).loss
        let after = try TeacherPin.evaluate(teacher:target,student:forward(healed,rows:evaluation),weights:evaluation.map { _ in 1 }).loss
        try require(before == report.unhealedEvaluationPin && after == report.healedEvaluationPin && report.teacherExpertCount == 8 && report.studentExpertCount == 4,"Held-out reference metrics/census differ")
        return report
    }
}
