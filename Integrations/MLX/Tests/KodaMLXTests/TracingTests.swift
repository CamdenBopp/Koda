import Foundation
import Testing
import Koda
import MLX
import MLXNN
@testable import KodaMLX

@Test func realMetadataTraceReportRoundtripsAndRejectsInputIdentityCorruption() throws {
    let file = Bundle.module.url(forResource:"metadata-trace-report",withExtension:"json")!
    let report = try NativeTraceReport.load(from:file)
    #expect(report.trace.events.count == 2 && report.trace.invocationCounts == [1,1])
    #expect(report.wrapperMaxLogitError == 0 && report.restorationMaxLogitError == 0)
    let output = FileManager.default.temporaryDirectory.appendingPathComponent("koda-native-trace-\(UUID().uuidString).json")
    defer { try? FileManager.default.removeItem(at:output) }
    try report.writeNew(to:output)
    #expect(try NativeTraceReport.load(from:output).trace == report.trace)
    var raw = try JSONSerialization.jsonObject(with:JSONArtifact.encode(report)) as! [String:Any]
    raw["prompt"] = "altered"
    let corrupt = try JSONDecoder().decode(NativeTraceReport.self,from:JSONSerialization.data(withJSONObject:raw))
    #expect(throws: KodaError.self) { try corrupt.validate() }
}

private final class AliasedTraceToy: Module {
    @ModuleInfo var left: Linear
    @ModuleInfo var right: Linear
    @ModuleInfo var unused: Linear
    init(_ layer: Linear) {
        _left = ModuleInfo(wrappedValue:layer); _right = ModuleInfo(wrappedValue:layer)
        _unused = ModuleInfo(wrappedValue:Linear(weight:layer.weight,bias:layer.bias))
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray { right(x+3)-left(x) }
}
private func traceLayer(_ quantized: Bool = false) -> Linear {
    let w = MLXArray((0..<4096).map { Float($0/64 == $0%64 ? 2:0) },[64,64])
    let bias = MLXArray([Float](repeating:1,count:64))
    return quantized ? QuantizedLinear(weight:w,bias:bias,groupSize:32,bits:4) : Linear(weight:w,bias:bias)
}
@Test func tracingPreservesSharedModuleAliasesDenseQuantizedAndTrainingFlags() throws {
    for quantized in [false,true] {
        let original = traceLayer(quantized); original.train(false)
        let toy = AliasedTraceToy(original), x = MLXArray([Float](repeating:4,count:64),[1,1,64])
        let baseline = toy(x).asArray(Float.self)
        #expect(baseline.allSatisfy { abs($0-6)<1e-5 })
        let (_,trace) = try withTracedProjections(toy,paths:["left","unused"],limits:TraceLimits()) { control in
            #expect(toy.left === toy.right && toy.left !== original && !toy.left.training)
            #expect(toy(x).asArray(Float.self) == baseline); try control.check()
        }
        #expect(trace.modules.count == 2 && trace.modules[0].registeredPaths == ["left","right"])
        #expect(trace.invocationCounts == [2,0] && trace.unreachedModuleIDs == [1])
        #expect(trace.events.map(\.moduleID) == [0,0] && trace.events.map(\.invocation) == [1,2])
        #expect(trace.events.allSatisfy { $0.input.shape == [1,1,64] && $0.output.shape == [1,1,64] })
        #expect(toy.left === original && toy.right === original && !original.training)
        #expect(toy(x).asArray(Float.self) == baseline)
    }
}
private final class LoopTraceToy: Module {
    @ModuleInfo var projection: Linear
    override init() { _projection = ModuleInfo(wrappedValue:traceLayer()) }
    func run(_ x: MLXArray, repetitions: Int) -> MLXArray {
        var value = x
        for _ in 0..<repetitions { value = projection(value) }
        return value
    }
}
@Test func tracingReportsActualRepetitionsAndShapesAndKeepsSnapshotGuard() throws {
    let toy = LoopTraceToy(), original = toy.projection
    for (count,time) in [(2,1),(5,2)] {
        let x = MLXArray([Float](repeating:1,count:time*64),[1,time,64])
        let baseline = toy.run(x,repetitions:count).asArray(Float.self)
        let (actual,trace) = try withTracedProjections(toy,paths:["projection"],limits:TraceLimits()) { _ in toy.run(x,repetitions:count).asArray(Float.self) }
        #expect(actual == baseline && trace.events.count == count)
        #expect(trace.events.map(\.invocation) == Array(1...count))
        #expect(trace.events.allSatisfy { $0.output.shape == [1,time,64] })
        #expect(toy.projection === original)
    }
    let control = Intervention(); control.capturePositions = [0]
    #expect(throws: KodaError.self) {
        try withProjection(toy,path:"projection",intervention:control) {
            control.resetObservation(); _ = toy.run(MLXArray([Float](repeating:1,count:64),[1,1,64]),repetitions:2)
            try control.checkObservation()
        }
    }
    #expect(toy.projection === original)
}
@Test func traceFailureRestoresAllAliasesAndRetainsPartialEvidence() throws {
    let layer = traceLayer(), toy = AliasedTraceToy(layer), x = MLXArray([Float](repeating:4,count:64),[1,1,64])
    do {
        _ = try withTracedProjections(toy,paths:["left"],limits:TraceLimits(maximumEvents:1)) { _ in toy(x).asArray(Float.self) }
        Issue.record("Trace budget did not fail")
    } catch let failure as LinearTraceFailure {
        #expect(failure.trace.outcome == .failed && failure.trace.events.count == 1 && failure.moduleIdentitiesRestored)
        #expect(failure.trace.coverage.dependencies == "unobserved")
    }
    #expect(toy.left === layer && toy.right === layer)
    #expect(toy(x).asArray(Float.self).allSatisfy { abs($0-6)<1e-5 })
    #expect(throws: KodaError.self) { try withTracedProjections(toy,paths:["missing"],limits:TraceLimits()) { _ in () } }
}
@Test func cancelledTracingRestoresEvenWhenTheTaskIsAlreadyCancelled() async throws {
    let task = Task {
        let toy = LoopTraceToy(), original = toy.projection
        do {
            _ = try withTracedProjections(toy,paths:["projection"],limits:TraceLimits()) { _ in
                _ = toy.run(MLXArray([Float](repeating:1,count:64),[1,1,64]),repetitions:1)
                withUnsafeCurrentTask { $0?.cancel() }
                throw CancellationError()
            }
            Issue.record("Cancellation swallowed")
        } catch let failure as LinearTraceFailure {
            #expect(failure.trace.outcome == .cancelled && failure.moduleIdentitiesRestored)
            #expect(failure.trace.events.count == 1)
        }
        #expect(toy.projection === original)
    }
    try await task.value
}
private final class SharedTraceParent: Module {
    @ModuleInfo var projection: Linear
    init(_ layer: Linear) { _projection = ModuleInfo(wrappedValue:layer) }
}
private final class SharedTraceRoot: Module {
    @ModuleInfo var a: SharedTraceParent
    @ModuleInfo var b: SharedTraceParent
    init(_ parent: SharedTraceParent) { _a = ModuleInfo(wrappedValue:parent); _b = ModuleInfo(wrappedValue:parent) }
}
private final class TraceCycle: Module {
    override func children() -> ModuleChildren { .unflattened(["again":self]) }
}
private final class SpecializedTraceLayer: Linear {}
@Test func traceDiscoveryHandlesSharedAncestorsAndRejectsCyclesBeforeMutation() throws {
    let layer = traceLayer(), parent = SharedTraceParent(layer), root = SharedTraceRoot(parent)
    let (_,trace) = try withTracedProjections(root,paths:["b.projection"],limits:TraceLimits()) { _ in
        let x = MLXArray([Float](repeating:1,count:64),[1,1,64])
        eval(root.a.projection(x)+root.b.projection(x))
    }
    #expect(trace.modules[0].registeredPaths == ["a.projection","b.projection"] && trace.events.count == 2)
    #expect(root.a === root.b && root.a.projection === layer)
    #expect(throws: KodaError.self) { try traceRegistry(TraceCycle()) }
    let specialized = SpecializedTraceLayer(weight:layer.weight,bias:layer.bias), unsupported = AliasedTraceToy(specialized)
    #expect(throws: KodaError.self) { try withTracedProjections(unsupported,paths:["left"],limits:TraceLimits()) { _ in () } }
    #expect(unsupported.left === specialized && unsupported.right === specialized)
}

@Test func foreignThreadObservationsFailWithoutInspectingOrRecordingTheirArrays() throws {
    let original = traceLayer(), toy = AliasedTraceToy(original)
    do {
        _ = try withTracedProjections(toy,paths:["left"],limits:TraceLimits()) { control in
            let completed = DispatchSemaphore(value:0)
            DispatchQueue.global().async {
                let ownArray = MLXArray([Float(1)],[1,1,1])
                control.observe(moduleID:0,input:ownArray,output:ownArray)
                completed.signal()
            }
            #expect(completed.wait(timeout:.now()+5) == .success)
            try control.check()
        }
        Issue.record("Foreign thread trace accepted")
    } catch let failure as LinearTraceFailure {
        #expect(failure.trace.events.isEmpty && failure.trace.outcome == .failed && failure.moduleIdentitiesRestored)
        #expect(failure.reason.contains("Cross-thread"))
    }
    #expect(toy.left === original && toy.right === original)
}
private final class ArrayTraceToy: Module {
    @ModuleInfo var layers: [Linear]
    override init() { _layers = ModuleInfo(wrappedValue:[traceLayer(),traceLayer(),traceLayer()]) }
}
@Test func sparseNonzeroArraySitesRestoreAndDoNotOverwriteSiblingReplacements() throws {
    let toy = ArrayTraceToy(), originals = toy.layers
    let (_,trace) = try withTracedProjections(toy,paths:["layers.1","layers.2"],limits:TraceLimits()) { _ in
        #expect(toy.layers[0] === originals[0] && toy.layers[1] !== originals[1] && toy.layers[2] !== originals[2])
        let x = MLXArray([Float](repeating:1,count:64),[1,1,64]); eval(toy.layers[1](x)+toy.layers[2](x))
    }
    #expect(trace.events.count == 2)
    for i in originals.indices { #expect(toy.layers[i] === originals[i]) }
}
