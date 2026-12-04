import Foundation
import Testing
import Koda

private func pruningObservations() -> [ExpertObservation] {
    [ExpertObservation(id:"a",expertIDs:[0,1],routingWeights:[0.75,0.25],outputNorms:[4,2]),ExpertObservation(id:"b",expertIDs:[1,2],routingWeights:[0.5,0.5],outputNorms:[6,0]),ExpertObservation(id:"c",expertIDs:[0,2],routingWeights:[0.25,0.75],outputNorms:[8,4])]
}
@Test func expertRouterSeparatesAllAndSelectedNormalizationAndStableTies() throws {
    let logits = [log(2.0),0,log(3.0)]
    let all = try ExpertRouter.route(logits:logits,topK:2,policy:.allSoftmax)
    #expect(all.expertIDs == [2,0]); #expect(abs(all.weights[0]-0.5)<1e-14 && abs(all.weights[1]-1.0/3)<1e-14)
    let normalized = try ExpertRouter.route(logits:logits,topK:2,policy:.allSoftmaxRenormalized)
    #expect(abs(normalized.weights[0]-0.6)<1e-14)
    let scaled = try ExpertRouter.route(logits:logits,topK:2,policy:.selectedSoftmax,scales:[2,1,0.5])
    #expect(abs(scaled.weights[0]-0.3)<1e-14 && abs(scaled.weights[1]-0.8)<1e-14)
    #expect(try ExpertRouter.route(logits:[0,0,0],topK:2,policy:.selectedSoftmax).expertIDs == [0,1])
    #expect(throws: KodaError.self) { try ExpertRouter.route(logits:[0,.nan],topK:1,policy:.allSoftmax) }
    #expect(throws: KodaError.self) { try ExpertRouter.route(logits:[0],topK:2,policy:.allSoftmax) }
}
@Test func expertImportanceUsesPerExpertPicksRatherThanAllTokens() throws {
    let reap = try ExpertSelection(expertCount:3,topK:2,keepCount:2,method:.reap,observations:pruningObservations())
    #expect(reap.statistics.map(\.pickCount) == [2,2,2])
    #expect(reap.statistics.map(\.routingMass) == [1,0.75,1.25])
    #expect(reap.statistics.map(\.reap) == [2.5,1.75,1.5] && reap.retainedIDs == [0,1])
    #expect(reap.oldToNew == [0,1,nil] && reap.prunedTopK == 2)
    #expect(try ExpertSelection(expertCount:3,topK:2,keepCount:2,method:.routingMass,observations:pruningObservations()).retainedIDs == [0,2])
    #expect(try ExpertSelection(expertCount:3,topK:2,keepCount:1,method:.pickCount,observations:pruningObservations()).retainedIDs == [0])
    #expect(throws: KodaError.self) { try ExpertSelection(expertCount:3,topK:2,keepCount:0,method:.reap,observations:pruningObservations()) }
    let bad = ExpertObservation(id:"duplicate",expertIDs:[0,0],routingWeights:[0.5,0.5],outputNorms:[1,1])
    #expect(throws: KodaError.self) { try ExpertSelection(expertCount:3,topK:2,keepCount:2,method:.reap,observations:[bad]) }
}
@Test func teacherPinKeepsRMSAndWeightDenominatorsAndKLSeparate() throws {
    let teacher = [[2.0,0],[2,0]], student = [[3.0,0.002],[1,0]]
    let pin = try TeacherPin.evaluate(teacher:teacher,student:student,weights:[0.5,1])
    #expect(pin.rmsScales == [2,0.001] && abs(pin.loss-19.0/24)<1e-12)
    #expect(abs(try TeacherPin.evaluate(teacher:teacher,student:student,weights:[0.1,0.2]).loss-0.2375)<1e-12)
    let kl = try TeacherPin.evaluate(teacher:[[log(0.75),log(0.25)]],student:[[0,0]],weights:[0.1],objective:.vocabularyKL)
    #expect(abs(kl.loss-(0.75*log(1.5)+0.25*log(0.5)))<1e-12)
    #expect(abs(kl.outputGradients[0][0]+0.25)<1e-12)
    #expect(throws: KodaError.self) { try TeacherPin.evaluate(teacher:teacher,student:student,weights:[0,0]) }
    let ramp = try TeacherPin.ramp(count:7,answerStart:5,floor:0.2,length:4)
    for (a,b) in zip(ramp,[0.2,0.2,0.4,0.6,0.8,1,1]) { #expect(abs(a-b)<1e-14) }
    for row in student.indices { for column in student[row].indices {
        var plus = student, minus = student; plus[row][column] += 1e-7; minus[row][column] -= 1e-7
        let fd = try (TeacherPin.evaluate(teacher:teacher,student:plus,weights:[0.5,1]).loss-TeacherPin.evaluate(teacher:teacher,student:minus,weights:[0.5,1]).loss)/2e-7
        #expect(abs(fd-pin.outputGradients[row][column])<1e-5)
    } }
}
@Test func lowRankAdapterGradientsAndMergeRespectOrientationAndDirectScale() throws {
    var adapter = try LowRankAdapter(inputWidth:2,outputWidth:2,rank:1,scale:0.25)
    #expect(try adapter.output([1,2]) == [0,0])
    adapter.a = [1,0.5]; adapter.b = [3,-1]
    #expect(try adapter.output([1,2]) == [1.5,-0.5])
    let merged = try adapter.merged(into:Matrix(rows:2,columns:2,values:[0,0,0,0]))
    #expect(merged.values == [0.75,0.375,-0.25,-0.125])
    #expect(try merged.applied(to:[1,2]) == adapter.output([1,2]))
    let input = [0.2,-0.7], g = [1.2,-0.3], gradient = try adapter.gradients(input:input,outputGradient:g)
    for which in 0..<2 { for index in 0..<2 {
        var plus = adapter, minus = adapter
        if which == 0 { plus.a[index] += 1e-6; minus.a[index] -= 1e-6 } else { plus.b[index] += 1e-6; minus.b[index] -= 1e-6 }
        let fd = try (Numerics.dot(plus.output(input),g)-Numerics.dot(minus.output(input),g))/2e-6
        #expect(abs(fd-(which == 0 ? gradient.a[index]:gradient.b[index]))<1e-9)
    } }
}
@Test func healingAdamUsesUncorrectedMomentsAndRejectsOverflowTransactionally() throws {
    var optimizer = try HealingAdamW(count:1)
    let result = try optimizer.step(parameters:[1],gradients:[2],learningRate:0.01,weightDecay:0.1)
    #expect(abs(result[0]-(0.999-0.002/(sqrt(0.004)+1e-8)))<1e-14)
    #expect(optimizer.firstMoment == [0.2] && optimizer.secondMoment == [0.004])
    let first = optimizer.firstMoment, second = optimizer.secondMoment
    #expect(throws: KodaError.self) { try optimizer.step(parameters:[1],gradients:[Double.greatestFiniteMagnitude],learningRate:0.01,weightDecay:0) }
    #expect(optimizer.firstMoment == first && optimizer.secondMoment == second)
}
@Test func fixedStepHealingLearnsKnownTeacherMapWithoutChangingInitialFactors() throws {
    let initial = try LowRankAdapter(inputWidth:2,outputWidth:2,rank:2,scale:2,seed:19)
    let inputs = [[1.0,0],[0,1],[-1,0],[0,-1]]
    let samples = inputs.map { HealingSample(input:$0,baseOutput:[0,0],teacherOutput:[2*$0[0]-$0[1],0.5*$0[0]+$0[1]]) }
    let fit = try LowRankHealer.fit(adapter:initial,samples:samples,settings:HealingSettings(steps:160,learningRate:0.01))
    #expect(fit.losses.count == 161 && fit.losses.last! < fit.losses[0]*0.2)
    #expect(initial.b == [0,0,0,0] && fit.initialAdapter == initial)
    #expect(try LowRankHealer.fit(adapter:initial,samples:samples,settings:fit.settings) == fit)
}
@Test func keepAllAndZeroAdapterPreserveMoEWhilePrunedTopKClamps() throws {
    let unit = try Matrix(rows:1,columns:1,values:[1])
    let experts = try [1.0,2,3].map { try GatedExpert(gate:unit,up:unit,down:Matrix(rows:1,columns:1,values:[$0])) }
    let block = try ExpertMoEBlock(router:Matrix(rows:3,columns:1,values:[0,1,2]),experts:experts,topK:2)
    let selection = try ExpertSelection(expertCount:3,topK:2,keepCount:3,method:.reap,observations:pruningObservations())
    #expect(try block.pruned(selection).output([1]) == block.output([1]))
    #expect(try block.withAdapter(LowRankAdapter(inputWidth:1,outputWidth:1,rank:1)).output([1]) == block.output([1]))
    let one = try block.pruned(ExpertSelection(expertCount:3,topK:2,keepCount:1,method:.pickCount,observations:pruningObservations()))
    #expect(one.topK == 1 && one.experts.count == 1 && one.originalExpertIDs == [0])
    let expected = 1+1/(1+exp(-1.0))
    #expect(abs(try one.output([1])[0]-expected)<1e-14)
    #expect(block.experts.count == 3 && block.adapter == nil)
}
@Test func pruningReferenceReplaysSelectionHealingAndHeldOutEvaluation() throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent("koda-pruning-\(UUID().uuidString)"); defer { try? FileManager.default.removeItem(at:directory) }
    let report = try PruningReference.run(output:directory)
    #expect(report.teacherExpertCount == 8 && report.studentExpertCount == 4)
    #expect(try PruningReference.verify(run:directory).healedEvaluationPin == report.healedEvaluationPin)
    #expect(throws: (any Error).self) { try PruningReference.run(output:directory) }
    var raw = try JSONSerialization.jsonObject(with:JSONArtifact.encode(report)) as! [String:Any]; raw["healedEvaluationPin"] = -1
    try JSONSerialization.data(withJSONObject:raw).write(to:directory.appendingPathComponent("report.json"))
    #expect(throws: KodaError.self) { try PruningReference.verify(run:directory) }
}

private func pruningTensorFixture(_ url: URL) throws {
    let raw = #"{"router":{"dtype":"U8","shape":[3,2],"data_offsets":[0,6]},"state":{"dtype":"BF16","shape":[2,3,1],"data_offsets":[6,18]},"untouched":{"dtype":"U8","shape":[2],"data_offsets":[18,20]},"__metadata__":{"note":"original"}}"#
    var size = UInt64(raw.utf8.count).littleEndian, data = withUnsafeBytes(of:&size) { Data($0) }
    data.append(contentsOf:raw.utf8); data.append(contentsOf:Array(UInt8(0)..<UInt8(20))); try data.write(to:url)
}
@Test func expertTensorSurgerySlicesAllDeclaredAxesAndPreservesOpaqueBytes() throws {
    let parent = FileManager.default.temporaryDirectory.appendingPathComponent("koda-expert-bytes-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at:parent,withIntermediateDirectories:true); defer { try? FileManager.default.removeItem(at:parent) }
    let source = parent.appendingPathComponent("source.safetensors"); try pruningTensorFixture(source)
    let original = try Data(contentsOf:source), config = try ExpertPruningConfiguration(expertCount:3,topK:2,keepCount:2,method:.routingMass,tensors:[ExpertTensorAxis(name:"router"),ExpertTensorAxis(name:"state",axis:1)])
    let run = parent.appendingPathComponent("run"), report = try ExpertTensorPruner.run(weights:source,configuration:config,observations:pruningObservations(),output:run)
    #expect(report.selection.retainedIDs == [0,2] && report.sourceWeightBytes == 20 && report.outputWeightBytes == 14)
    let output = try SafetensorsFile(url:run.appendingPathComponent("experimental-weights.safetensors"))
    func bytes(_ name: String) throws -> [UInt8] { let t = output.tensors[name]!; return Array(try Data(contentsOf:output.url).subdata(in:(output.payloadOffset+t.dataStart)..<(output.payloadOffset+t.dataEnd))) }
    #expect(try bytes("router") == [0,1,4,5]); #expect(try bytes("state") == [6,7,10,11,12,13,16,17]); #expect(try bytes("untouched") == [18,19])
    #expect(output.tensors["state"]?.shape == [2,2,1] && output.metadata["note"] == "original")
    #expect(try ExpertTensorPruner.verify(weights:source,run:run).selection == report.selection)
    #expect(try Data(contentsOf:source) == original)
    #expect(throws: (any Error).self) { try ExpertTensorPruner.run(weights:source,configuration:config,observations:pruningObservations(),output:run) }
    let invalid = try ExpertPruningConfiguration(expertCount:3,topK:2,keepCount:2,tensors:[ExpertTensorAxis(name:"state",axis:0)])
    #expect(throws: KodaError.self) { try ExpertTensorPruner.run(weights:source,configuration:invalid,observations:pruningObservations(),output:parent.appendingPathComponent("bad")) }
    #expect(!FileManager.default.fileExists(atPath:parent.appendingPathComponent("bad").path))
}
@Test func adapterArtifactReplaysAndRejectsChangedConfiguration() throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent("koda-healing-\(UUID().uuidString)"); defer { try? FileManager.default.removeItem(at:directory) }
    let config = try AdapterHealingConfiguration(sourceModelSHA256:String(repeating:"a",count:64),inputWidth:2,outputWidth:2,rank:1,settings:HealingSettings(steps:10))
    let samples = [HealingSample(input:[1,0],baseOutput:[0,0],teacherOutput:[1,1]),HealingSample(input:[0,1],baseOutput:[0,0],teacherOutput:[-1,-1])]
    let report = try AdapterHealing.run(configuration:config,samples:samples,output:directory)
    #expect(try AdapterHealing.verify(run:directory).fit == report.fit)
    var raw = try JSONSerialization.jsonObject(with:JSONArtifact.encode(config)) as! [String:Any]; raw["unknown"] = true
    try JSONSerialization.data(withJSONObject:raw).write(to:directory.appendingPathComponent("configuration.json"))
    #expect(throws: KodaError.self) { try AdapterHealingConfiguration.load(from:directory.appendingPathComponent("configuration.json")) }
    #expect(throws: KodaError.self) { try AdapterHealing.verify(run:directory) }
}
