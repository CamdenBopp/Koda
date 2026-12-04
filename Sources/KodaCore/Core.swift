import Foundation

public enum KodaError: Error, CustomStringConvertible, Sendable {
    case invalid(String)
    public var description: String { switch self { case .invalid(let message): return message } }
}

public func require(_ condition: Bool, _ message: String) throws {
    guard condition else { throw KodaError.invalid(message) }
}

/// SplitMix64, version 1. Persist the state, not merely the original seed.
public struct SeededRandom: RandomNumberGenerator, Codable, Sendable {
    public private(set) var state: UInt64
    public init(seed: UInt64) { state = seed }
    public mutating func next() -> UInt64 {
        state &+= 0x9e3779b97f4a7c15
        var value = state
        value = (value ^ (value >> 30)) &* 0xbf58476d1ce4e5b9
        value = (value ^ (value >> 27)) &* 0x94d049bb133111eb
        return value ^ (value >> 31)
    }
    public mutating func uniform() -> Double { Double(next() >> 11) * 0x1.0p-53 }
    public mutating func normal() -> Double {
        sqrt(-2 * log(max(uniform(), Double.leastNormalMagnitude))) * cos(2 * .pi * uniform())
    }
}

public struct Matrix: Codable, Equatable, Sendable {
    public let rows: Int
    public let columns: Int
    public private(set) var values: [Double]
    public init(rows: Int, columns: Int, values: [Double]) throws {
        let (count, overflow) = rows.multipliedReportingOverflow(by: columns)
        try require(rows > 0 && columns > 0 && !overflow && count == values.count, "Invalid matrix shape")
        try require(values.allSatisfy(\.isFinite), "Nonfinite matrix")
        self.rows = rows; self.columns = columns; self.values = values
    }
    public func validated() throws -> Matrix { try Matrix(rows: rows, columns: columns, values: values) }
    public subscript(_ row: Int, _ column: Int) -> Double { values[row * columns + column] }
    public func applied(to input: [Double]) throws -> [Double] {
        try require(input.count == columns && input.allSatisfy(\.isFinite), "Matrix input shape/value mismatch")
        return (0..<rows).map { row in (0..<columns).reduce(0) { $0 + self[row, $1] * input[$1] } }
    }
}

public enum JSONArtifact {
    public static func readData(from url: URL, maximumBytes: Int) throws -> Data {
        try require((1...80*1024*1024).contains(maximumBytes),"Invalid JSON read budget")
        let file = try FileHandle(forReadingFrom:url); defer { try? file.close() }
        try require(file.seekToEnd() <= UInt64(maximumBytes),"JSON input exceeds byte budget")
        try file.seek(toOffset:0)
        var data = Data()
        while true {
            try Task.checkCancellation()
            guard let chunk = try file.read(upToCount:min(4*1024*1024,maximumBytes+1-data.count)), !chunk.isEmpty else { break }
            data.append(chunk)
            try require(data.count <= maximumBytes,"JSON input grew beyond byte budget")
        }
        return data
    }
    public static func encode<T: Encodable>(_ value: T) throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .prettyPrinted, .withoutEscapingSlashes]
        return try encoder.encode(value)
    }
    public static func write<T: Encodable>(_ value: T, to url: URL) throws {
        try encode(value).write(to: url, options: .atomic)
    }
    /// Publish a complete new artifact without overwriting an existing destination.
    public static func writeNew<T: Encodable>(_ value: T, to url: URL) throws {
        try Task.checkCancellation()
        let manager = FileManager.default
        try require(!manager.fileExists(atPath:url.path),"Artifact destination exists")
        try manager.createDirectory(at:url.deletingLastPathComponent(),withIntermediateDirectories:true)
        let staging = url.deletingLastPathComponent().appendingPathComponent(".koda-json-\(UUID().uuidString)")
        defer { try? manager.removeItem(at:staging) }
        try encode(value).write(to:staging,options:.withoutOverwriting)
        try Task.checkCancellation()
        try manager.moveItem(at:staging,to:url)
    }
}
