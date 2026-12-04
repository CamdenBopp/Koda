import Foundation
import CoreFoundation
import CryptoKit
import KodaCore

public struct TensorDescriptor: Codable, Equatable, Sendable {
    public let name: String
    public let dtype: String
    public let shape: [Int]
    public let dataStart: Int
    public let dataEnd: Int
    public var byteCount: Int { dataEnd-dataStart }
}

/// Dense Safetensors validation independent of MLX. BF16/FP16 are opaque bytes;
/// reading or copying them never converts precision or changes NaN payloads.
public struct SafetensorsFile: Sendable {
    public static let maximumHeaderBytes = 16 * 1024 * 1024
    public let url: URL
    public let tensors: [String:TensorDescriptor]
    public let metadata: [String:String]
    public let payloadOffset: Int
    public let fileByteCount: Int

    public init(url: URL) throws {
        self.url = url
        let file = try FileHandle(forReadingFrom:url); defer { try? file.close() }
        let size = try file.seekToEnd()
        try require(size <= UInt64(Int.max) && size >= 8,"Invalid Safetensors file size")
        fileByteCount = Int(size)
        try file.seek(toOffset:0)
        let prefix = try Self.readExactly(file,count:8)
        var headerLength: UInt64 = 0
        for (i,byte) in prefix.enumerated() { headerLength |= UInt64(byte) << (8*i) }
        try require(headerLength >= 2 && headerLength <= UInt64(Self.maximumHeaderBytes) && headerLength <= size-8,"Invalid or oversized Safetensors header")
        payloadOffset = 8+Int(headerLength)
        let header = try Self.readExactly(file,count:Int(headerLength))
        let json = try Self.checkpointJSONObject(header)
        var parsed = [String:TensorDescriptor](), strings = [String:String]()
        for (name,raw) in json {
            if name == "__metadata__" {
                guard let values = raw as? [String:String] else { throw KodaError.invalid("Safetensors metadata must contain strings only") }
                strings = values; continue
            }
            guard let tensor = raw as? [String:Any], Set(tensor.keys) == ["dtype","shape","data_offsets"],
                  let dtype = tensor["dtype"] as? String, let width = Self.byteWidths[dtype],
                  let dimensions = tensor["shape"] as? [Any], let offsets = tensor["data_offsets"] as? [Any], offsets.count == 2 else {
                throw KodaError.invalid("Invalid/unsupported Safetensors descriptor: \(name)")
            }
            let shape = try dimensions.map(Self.integer)
            try require(shape.count <= 64,"Safetensors rank exceeds 64")
            var elements = shape.contains(0) ? 0 : 1
            if elements != 0 {
                for dimension in shape {
                    let (product,overflow) = elements.multipliedReportingOverflow(by:dimension)
                    try require(!overflow,"Tensor shape product overflow")
                    elements = product
                }
            }
            let (bytes,overflow) = elements.multipliedReportingOverflow(by:width)
            let start = try Self.integer(offsets[0]), end = try Self.integer(offsets[1])
            try require(!overflow && start <= end && end <= fileByteCount-payloadOffset && end-start == bytes,"Tensor byte range/shape mismatch: \(name)")
            parsed[name] = TensorDescriptor(name:name,dtype:dtype,shape:shape,dataStart:start,dataEnd:end)
        }
        var cursor = 0
        for tensor in parsed.values.sorted(by: { $0.dataStart == $1.dataStart ? $0.dataEnd < $1.dataEnd : $0.dataStart < $1.dataStart }) {
            try require(tensor.dataStart == cursor,"Safetensors payload has overlaps or gaps")
            cursor = tensor.dataEnd
        }
        try require(cursor == fileByteCount-payloadOffset,"Unclaimed Safetensors payload bytes")
        tensors = parsed; metadata = strings
    }
    /// Strict checkpoint JSON: duplicate keys, noncanonical integers and deep nesting
    /// are rejected. Intended for Safetensors headers and conventional shard indexes.
    public static func checkpointJSONObject(_ data: Data) throws -> [String:Any] {
        try require(data.count <= maximumHeaderBytes && data.first == 0x7b,"Invalid checkpoint JSON size/object prefix")
        var audit = JSONKeyAudit(bytes:Array(data)); try audit.validate()
        guard let object = try JSONSerialization.jsonObject(with:data) as? [String:Any] else { throw KodaError.invalid("Checkpoint JSON must be an object") }
        return object
    }
    static let byteWidths = ["BOOL":1,"U8":1,"I8":1,"U16":2,"I16":2,"F16":2,"BF16":2,"U32":4,"I32":4,"F32":4,"U64":8,"I64":8,"F64":8]
    static func integer(_ raw: Any) throws -> Int {
        guard let number = raw as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID(),
              let value = Int(number.stringValue), value >= 0 else { throw KodaError.invalid("Tensor dimensions/offsets must be nonnegative integers") }
        return value
    }
    static func readExactly(_ file: FileHandle, count: Int) throws -> Data {
        var data = Data(); data.reserveCapacity(count)
        while data.count < count {
            guard let chunk = try file.read(upToCount:count-data.count), !chunk.isEmpty else { throw KodaError.invalid("Truncated tensor file") }
            data.append(chunk)
        }
        return data
    }
    public func payloadSHA256(of name: String, bufferBytes: Int = 4 * 1024 * 1024) throws -> String {
        guard let tensor = tensors[name] else { throw KodaError.invalid("Tensor not found: \(name)") }
        return try Self.transfer(tensor,from:self,to:nil,bufferBytes:bufferBytes)
    }
    static func transfer(_ tensor: TensorDescriptor, from source: Self, to destination: FileHandle?, bufferBytes: Int) throws -> String {
        try require((1...4*1024*1024).contains(bufferBytes),"Copy buffer must be 1...4194304 bytes")
        let input = try FileHandle(forReadingFrom:source.url); defer { try? input.close() }
        try input.seek(toOffset:UInt64(source.payloadOffset+tensor.dataStart))
        var remaining = tensor.byteCount, hash = SHA256()
        while remaining > 0 {
            try Task.checkCancellation()
            let copied = try autoreleasepool {
                let chunk = try readExactly(input,count:min(remaining,bufferBytes))
                hash.update(data:chunk); try destination?.write(contentsOf:chunk)
                return chunk.count
            }
            remaining -= copied
        }
        return hash.finalize().map { String(format:"%02x",$0) }.joined()
    }
}

public struct TensorOverlayResult: Codable, Sendable {
    public let replacedNames: [String]
    public let verifiedTensorCount: Int
    public let payloadSHA256: [String:String]
    public let outputBytes: Int
    public let copyBufferBytes: Int
}

public enum SafetensorsOverlay {
    /// Copy all base tensors, replacing only the requested names with exact patch bytes.
    /// The destination is published only after every payload is independently rehashed.
    public static func write(base: URL, patch: URL, names: Set<String>? = nil, to destination: URL, bufferBytes: Int = 4 * 1024 * 1024, metadataAdditions: [String:String] = [:]) throws -> TensorOverlayResult {
        try Task.checkCancellation()
        try require((1...4*1024*1024).contains(bufferBytes),"Invalid overlay buffer size")
        let original = try SafetensorsFile(url:base), edited = try SafetensorsFile(url:patch)
        let selected = names ?? Set(edited.tensors.keys)
        try require(!selected.isEmpty && selected.isSubset(of:Set(edited.tensors.keys)) && selected.isSubset(of:Set(original.tensors.keys)),"Patch names are missing or outside the base checkpoint")
        for name in selected {
            try require(original.tensors[name]!.shape == edited.tensors[name]!.shape && original.tensors[name]!.dtype == edited.tensors[name]!.dtype,"Patch descriptor mismatch: \(name)")
        }
        let output = destination.standardizedFileURL.resolvingSymlinksInPath()
        try require(output != base.standardizedFileURL.resolvingSymlinksInPath() && output != patch.standardizedFileURL.resolvingSymlinksInPath(),"Overlay cannot replace an input file")
        try require(!FileManager.default.fileExists(atPath:destination.path),"Overlay destination exists")
        var json = [String:Any](), offset = 0
        var metadata = original.metadata
        for (key,value) in metadataAdditions {
            try require(metadata[key] == nil || metadata[key] == value,"Overlay cannot overwrite existing metadata: \(key)")
            metadata[key] = value
        }
        if !metadata.isEmpty { json["__metadata__"] = metadata }
        let ordered = original.tensors.keys.sorted()
        for name in ordered {
            let tensor = original.tensors[name]!
            let (end,overflow) = offset.addingReportingOverflow(tensor.byteCount)
            try require(!overflow,"Checkpoint size overflow")
            json[name] = ["dtype":tensor.dtype,"shape":tensor.shape,"data_offsets":[offset,end]]
            offset = end
        }
        var header = try JSONSerialization.data(withJSONObject:json,options:[.sortedKeys,.withoutEscapingSlashes])
        while header.count % 8 != 0 { header.append(0x20) }
        try require(header.count <= SafetensorsFile.maximumHeaderBytes,"Output header exceeds limit")
        let manager = FileManager.default
        try manager.createDirectory(at:destination.deletingLastPathComponent(),withIntermediateDirectories:true)
        let temporary = destination.deletingLastPathComponent().appendingPathComponent(".koda-tensors-\(UUID().uuidString)")
        try Data().write(to:temporary,options:.withoutOverwriting)
        defer { try? manager.removeItem(at:temporary) }
        let writer = try FileHandle(forWritingTo:temporary)
        do {
            var length = UInt64(header.count).littleEndian
            try withUnsafeBytes(of:&length) { try writer.write(contentsOf:Data($0)) }
            try writer.write(contentsOf:header)
            var hashes = [String:String]()
            for name in ordered {
                let source = selected.contains(name) ? edited : original
                hashes[name] = try SafetensorsFile.transfer(source.tensors[name]!,from:source,to:writer,bufferBytes:bufferBytes)
            }
            try writer.synchronize(); try writer.close()
            let reopened = try SafetensorsFile(url:temporary)
            try require(Set(reopened.tensors.keys) == Set(original.tensors.keys),"Output tensor names changed")
            for name in ordered {
                try require(reopened.tensors[name]!.shape == original.tensors[name]!.shape && reopened.tensors[name]!.dtype == original.tensors[name]!.dtype,"Output tensor descriptor changed")
                try require(reopened.payloadSHA256(of:name,bufferBytes:bufferBytes) == hashes[name],"Output tensor payload hash mismatch: \(name)")
            }
            try Task.checkCancellation()
            try manager.moveItem(at:temporary,to:destination)
            return TensorOverlayResult(replacedNames:selected.sorted(),verifiedTensorCount:ordered.count,payloadSHA256:hashes,outputBytes:reopened.fileByteCount,copyBufferBytes:bufferBytes)
        } catch { try? writer.close(); throw error }
    }
}
