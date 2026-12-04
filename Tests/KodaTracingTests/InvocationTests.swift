import Foundation
import Testing
import KodaCore
import KodaTracing

@Test func invocationSnapshotBindsCallAndMapsOnlyTargetPrefixRows() throws {
    let module = TraceModule(id:0,registeredPaths:["a","b"],kind:.denseLinear,training:false)
    let tensor = TraceTensorMetadata(shape:[1,2,2],dtype:"float32")
    let event = TraceEvent(occurrence:1,moduleID:0,invocation:2,input:tensor,output:tensor)
    let hashes = ["model":String(repeating:"a",count:64)]
    let snapshot = try InvocationSnapshot(modelArtifacts:hashes,producer:"fixture",sourcePrompt:"A",inputTokenIDs:[1,2],traceRunID:UUID().uuidString,module:module,event:event,sourceInvocationCount:3,positions:[0,1],values:[3,4,5,6])
    let plan = try InvocationPatchPlan(snapshot:snapshot,target:InvocationSelection(path:"b",invocation:3),targetTokenIDs:[4,5],alignment:[InvocationTokenAlignment(sourcePosition:1,targetPosition:0)],modelArtifacts:hashes,producer:"fixture")
    let replacement = try plan.replacement(module:module,input:TraceTensorMetadata(shape:[1,4,2],dtype:"float32"),output:TraceTensorMetadata(shape:[1,4,2],dtype:"float32"))
    #expect(replacement.mask == [true,false,false,false] && replacement.values == [5,6,0,0,0,0,0,0])
    let fanout = try InvocationPatchPlan(snapshot:snapshot,target:InvocationSelection(path:"a",invocation:1),targetTokenIDs:[4,5],alignment:[InvocationTokenAlignment(sourcePosition:1,targetPosition:0),InvocationTokenAlignment(sourcePosition:1,targetPosition:1)],modelArtifacts:hashes,producer:"fixture")
    #expect(try fanout.replacement(module:module,input:tensor,output:tensor).values == [5,6,5,6])
    #expect(throws: KodaError.self) { try InvocationPatchPlan(snapshot:snapshot,target:InvocationSelection(path:"a",invocation:1),targetTokenIDs:[1],alignment:[InvocationTokenAlignment(sourcePosition:0,targetPosition:0),InvocationTokenAlignment(sourcePosition:1,targetPosition:0)],modelArtifacts:hashes,producer:"fixture") }
    #expect(throws: KodaError.self) { try plan.replacement(module:module,input:tensor,output:TraceTensorMetadata(shape:[1,2,2],dtype:"float16")) }
    #expect(throws: KodaError.self) { try InvocationPatchPlan(snapshot:snapshot,target:InvocationSelection(path:"a",invocation:1),targetTokenIDs:[1],alignment:[InvocationTokenAlignment(sourcePosition:0,targetPosition:0)],modelArtifacts:["model":String(repeating:"b",count:64)],producer:"fixture") }
    let file = FileManager.default.temporaryDirectory.appendingPathComponent("koda-invocation-\(UUID().uuidString).json")
    defer { try? FileManager.default.removeItem(at:file) }
    try snapshot.writeNew(to:file)
    #expect(try InvocationSnapshot.load(from:file) == snapshot)
    #expect(throws: KodaError.self) { try InvocationPatchPlan(snapshot:snapshot,target:InvocationSelection(path:"a",invocation:0),targetTokenIDs:[1],alignment:[InvocationTokenAlignment(sourcePosition:0,targetPosition:0)],modelArtifacts:hashes,producer:"fixture") }
    #expect(throws: KodaError.self) { try InvocationPatchPlan(snapshot:snapshot,target:InvocationSelection(path:"a",invocation:1),targetTokenIDs:[1],alignment:[InvocationTokenAlignment(sourcePosition:0,targetPosition:0)],modelArtifacts:hashes,producer:"wrong") }
    #expect(throws: KodaError.self) { try plan.replacement(module:module,input:TraceTensorMetadata(shape:[1,4,3],dtype:"float32"),output:TraceTensorMetadata(shape:[1,4,2],dtype:"float32")) }
}
