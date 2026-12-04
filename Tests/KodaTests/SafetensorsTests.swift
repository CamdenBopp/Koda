import Foundation
import Testing
import Koda

private func folder() throws -> URL {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at:url,withIntermediateDirectories:false)
    return url
}
private func frame(_ header: String, _ payload: [UInt8] = []) -> Data {
    var count = UInt64(header.utf8.count).littleEndian
    var data = withUnsafeBytes(of:&count) { Data($0) }
    data.append(contentsOf:header.utf8); data.append(contentsOf:payload)
    return data
}
private func fixture(_ directory: URL, _ name: String, _ header: String, _ payload: [UInt8] = []) throws -> URL {
    let url = directory.appendingPathComponent(name)
    try frame(header,payload).write(to:url); return url
}
private func payload(_ file: SafetensorsFile, _ name: String) throws -> Data {
    let tensor = file.tensors[name]!
    return try Data(contentsOf:file.url).subdata(in:(file.payloadOffset+tensor.dataStart)..<(file.payloadOffset+tensor.dataEnd))
}

@Test func streamingOverlayPreservesOpaqueBitsAndMetadata() throws {
    let dir = try folder(); defer { try? FileManager.default.removeItem(at:dir) }
    let bits: [UInt8] = [0x34,0x12,0xc0,0x7f, 0,0,0x80,0x7f, 0,0,0,0x80]
    let base = try fixture(dir,"base",#"{"untouched":{"dtype":"F32","shape":[3],"data_offsets":[0,12]},"édit":{"dtype":"BF16","shape":[],"data_offsets":[12,14]},"empty":{"dtype":"U64","shape":[0,3],"data_offsets":[14,14]},"__metadata__":{"format":"pt","note":"λ"}}"#,bits+[0x80,0x3f])
    let patch = try fixture(dir,"patch",#"{"édit":{"dtype":"BF16","shape":[],"data_offsets":[0,2]}}"#,[0,0x40])
    let original = try Data(contentsOf:base)
    let result = try SafetensorsOverlay.write(base:base,patch:patch,to:dir.appendingPathComponent("output"),bufferBytes:1)
    let out = try SafetensorsFile(url:dir.appendingPathComponent("output"))
    #expect(result.verifiedTensorCount == 3 && result.replacedNames == ["édit"])
    #expect(out.metadata == ["format":"pt","note":"λ"])
    #expect(out.tensors["édit"]?.shape == [])
    #expect(out.tensors["empty"]?.byteCount == 0)
    #expect(try payload(out,"untouched") == Data(bits))
    #expect(try payload(out,"édit") == Data([0,0x40]))
    #expect(try Data(contentsOf:base) == original)
    #expect(out.payloadOffset % 8 == 0)
}
@Test func scalarEmptyAndUnalignedHeadersHaveDistinctSemantics() throws {
    let dir = try folder(); defer { try? FileManager.default.removeItem(at:dir) }
    let scalar = try fixture(dir,"scalar",#"{"a":{"dtype":"U8","shape":[],"data_offsets":[0,1]}}"#,[9])
    #expect(try SafetensorsFile(url:scalar).tensors["a"]?.byteCount == 1)
    let empty = try fixture(dir,"empty",#"{"a":{"dtype":"U8","shape":[0,9223372036854775807,9223372036854775807],"data_offsets":[0,0]}}"#)
    #expect(try SafetensorsFile(url:empty).tensors["a"]?.byteCount == 0)
    let none = try fixture(dir,"none","{}")
    #expect(try SafetensorsFile(url:none).tensors.isEmpty)
}
@Test func malformedTensorHeadersFailWithoutPublishing() throws {
    let dir = try folder(); defer { try? FileManager.default.removeItem(at:dir) }
    let headers = [
        #"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,1]}}"#,
        #"{"a":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}}"#,
        #"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"b":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#,
        #"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#,
        #"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"\u0061":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#,
        #"{"a":{"dtype":"U8","dtype":"I8","shape":[1],"data_offsets":[0,1]}}"#,
        #"{"__metadata__":{"x":"a","x":"b"},"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#,
        #"{"a":{"dtype":"U8","shape":[-1],"data_offsets":[0,1]}}"#,
        #"{"a":{"dtype":"U8","shape":[1.0],"data_offsets":[0,1]}}"#,
        #"{"a":{"dtype":"U8","shape":[1e0],"data_offsets":[0,1]}}"#,
        #"{"a":{"dtype":"U8","shape":[true],"data_offsets":[0,1]}}"#,
        #"{"a":{"dtype":"F128","shape":[1],"data_offsets":[0,1]}}"#,
        #"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,9007199254740993]}}"#,
        #"{"a":{"dtype":"U8","shape":[9223372036854775807,2],"data_offsets":[0,1]}}"#,
        #"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"__metadata__":{"number":1}}"#,
        #"{"\ud800":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#,
        #" {"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#,
        #"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}junk"#,
    ]
    for (i,header) in headers.enumerated() {
        let url = try fixture(dir,"bad-\(i)",header,[1])
        #expect(throws: (any Error).self) { try SafetensorsFile(url:url) }
    }
    let truncated = dir.appendingPathComponent("truncated")
    try Data([1,2,3]).write(to:truncated)
    #expect(throws: KodaError.self) { try SafetensorsFile(url:truncated) }
    try Data(repeating:0xff,count:8).write(to:truncated)
    #expect(throws: KodaError.self) { try SafetensorsFile(url:truncated) }
}
@Test func overlaysRejectMismatchesAndExistingTargets() throws {
    let dir = try folder(); defer { try? FileManager.default.removeItem(at:dir) }
    let base = try fixture(dir,"base",#"{"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}}"#,[1,2])
    let wrong = try fixture(dir,"wrong",#"{"a":{"dtype":"U16","shape":[1],"data_offsets":[0,2]}}"#,[3,4])
    let out = dir.appendingPathComponent("out")
    #expect(throws: KodaError.self) { try SafetensorsOverlay.write(base:base,patch:wrong,to:out) }
    #expect(!FileManager.default.fileExists(atPath:out.path))
    #expect(throws: KodaError.self) { try SafetensorsOverlay.write(base:base,patch:base,to:base) }
    try Data("keep".utf8).write(to:out)
    #expect(throws: KodaError.self) { try SafetensorsOverlay.write(base:base,patch:base,to:out) }
    #expect(try Data(contentsOf:out) == Data("keep".utf8))
}
@Test func cancelledOverlayDoesNotCreateOutput() async throws {
    let dir = try folder(); defer { try? FileManager.default.removeItem(at:dir) }
    let base = try fixture(dir,"base",#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#,[1])
    let output = dir.appendingPathComponent("out")
    let task = Task {
        withUnsafeCurrentTask { $0?.cancel() }
        return try SafetensorsOverlay.write(base:base,patch:base,to:output)
    }
    do { _ = try await task.value; Issue.record("Cancelled overlay was published") }
    catch is CancellationError { }
    #expect(!FileManager.default.fileExists(atPath:output.path))
}

@Test func streamingHashAndMetadataPolicy() throws {
    let dir = try folder(); defer { try? FileManager.default.removeItem(at:dir) }
    let base = try fixture(dir,"base",#"{"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},"__metadata__":{"format":"pt"}}"#,[1,2])
    #expect(try ArtifactHash.file(base,bufferBytes:1) == sha256(Data(contentsOf:base)))
    let out = dir.appendingPathComponent("out")
    _ = try SafetensorsOverlay.write(base:base,patch:base,to:out,metadataAdditions:["koda.modified":"true"])
    #expect(try SafetensorsFile(url:out).metadata["format"] == "pt")
    #expect(try SafetensorsFile(url:out).metadata["koda.modified"] == "true")
    #expect(throws: KodaError.self) { try SafetensorsOverlay.write(base:base,patch:base,to:dir.appendingPathComponent("bad"),metadataAdditions:["format":"changed"]) }
    #expect(!FileManager.default.fileExists(atPath:dir.appendingPathComponent("bad").path))
}

@Test func midCopyCancellationRemovesStagingAndPreservesInputs() async throws {
    let dir = try folder(); defer { try? FileManager.default.removeItem(at:dir) }
    let base = try fixture(dir,"base",#"{"a":{"dtype":"U8","shape":[1048576],"data_offsets":[0,1048576]}}"#,[UInt8](repeating:17,count:1048576))
    let before = try ArtifactHash.file(base)
    let output = dir.appendingPathComponent("out")
    let task = Task.detached { try SafetensorsOverlay.write(base:base,patch:base,to:output,bufferBytes:1) }
    var copiedPayload = false
    for _ in 0..<2000 {
        let files = try FileManager.default.contentsOfDirectory(at:dir,includingPropertiesForKeys:nil)
        for file in files where file.lastPathComponent.hasPrefix(".koda-tensors-") {
            let size = (try FileManager.default.attributesOfItem(atPath:file.path)[.size] as? NSNumber)?.intValue ?? 0
            if size > 1000 { copiedPayload = true }
        }
        if copiedPayload { break }
        try await Task.sleep(for:.milliseconds(1))
    }
    task.cancel()
    do { _ = try await task.value; Issue.record("Cancelled streaming copy completed") }
    catch is CancellationError { }
    #expect(copiedPayload)
    #expect(!FileManager.default.fileExists(atPath:output.path))
    #expect(try FileManager.default.contentsOfDirectory(atPath:dir.path).allSatisfy { !$0.hasPrefix(".koda-tensors-") })
    #expect(try ArtifactHash.file(base) == before)
}

@Test func exactHeaderIntegersAndBoundedNesting() throws {
    let dir = try folder(); defer { try? FileManager.default.removeItem(at:dir) }
    let exact = try fixture(dir,"exact",#"{"a":{"dtype":"U8","shape":[0,9007199254740993],"data_offsets":[0,0]}}"#)
    #expect(try SafetensorsFile(url:exact).tensors["a"]?.shape == [0,9007199254740993])
    let internalEmpty = try fixture(dir,"interior",#"{"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},"z":{"dtype":"U8","shape":[0],"data_offsets":[1,1]}}"#,[1,2])
    #expect(throws: KodaError.self) { try SafetensorsFile(url:internalEmpty) }
    let deep = "{\"x\":" + String(repeating:"[",count:70) + "null" + String(repeating:"]",count:70) + "}"
    #expect(throws: KodaError.self) { try SafetensorsFile.checkpointJSONObject(Data(deep.utf8)) }
}
