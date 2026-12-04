import Foundation
import Testing
import KodaCore
import KodaTracing

@Test func semanticSnapshotPreservesHeadAndSelectedTokenAxesWithBoundedDecode() throws {
    let snapshot = try SemanticSnapshot(modelArtifacts:["model":String(repeating:"a",count:64)],producer:"fixture",modelType:"qwen2",layer:1,quantity:.attentionValues,source:"runtime-cache-attention",prompt:"A B",inputTokenIDs:[1,2],originalShape:[1,2,2,3],dtype:"bfloat16",positions:[1],values:[1,2,3,4,5,6])
    let data = try JSONArtifact.encode(snapshot)
    let decoded = try JSONDecoder().decode(SemanticSnapshot.self,from:data)
    #expect(decoded.axes == ["batch","head","position","feature"] && decoded.values == snapshot.values && decoded.interventionSupport == "observation-only")
    var raw = try JSONSerialization.jsonObject(with:data) as! [String:Any]
    raw["values"] = [Float](repeating:0,count:7)
    #expect(throws: KodaError.self) { try JSONDecoder().decode(SemanticSnapshot.self,from:JSONSerialization.data(withJSONObject:raw)) }
    raw["originalShape"] = [1,Int.max,2,Int.max]
    #expect(throws: KodaError.self) { try JSONDecoder().decode(SemanticSnapshot.self,from:JSONSerialization.data(withJSONObject:raw)) }
}
