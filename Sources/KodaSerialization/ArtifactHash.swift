import Foundation
import CryptoKit
import KodaCore

public enum ArtifactHash {
    public static func file(_ url: URL, bufferBytes: Int = 4 * 1024 * 1024) throws -> String {
        try require((1...4*1024*1024).contains(bufferBytes),"Hash buffer must be 1...4194304 bytes")
        let input = try FileHandle(forReadingFrom:url); defer { try? input.close() }
        var hash = SHA256()
        while true {
            try Task.checkCancellation()
            let count = try autoreleasepool {
                guard let chunk = try input.read(upToCount:bufferBytes), !chunk.isEmpty else { return 0 }
                hash.update(data:chunk)
                return chunk.count
            }
            if count == 0 { break }
        }
        return hash.finalize().map { String(format:"%02x",$0) }.joined()
    }
}
