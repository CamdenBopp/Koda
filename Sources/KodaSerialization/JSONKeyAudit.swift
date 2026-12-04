import Foundation
import KodaCore

/// Foundation discards duplicate JSON object keys. Audit them before decoding a
/// checkpoint header so ambiguous tensor descriptors cannot silently overwrite.
struct JSONKeyAudit {
    let bytes: [UInt8]
    var offset = 0
    mutating func validate() throws {
        try value(depth:0); whitespace()
        try require(offset == bytes.count,"Trailing data in Safetensors JSON header")
    }
    mutating func whitespace() {
        while offset < bytes.count && [UInt8(0x20),0x09,0x0a,0x0d].contains(bytes[offset]) { offset += 1 }
    }
    mutating func consume(_ byte: UInt8) throws {
        whitespace()
        try require(offset < bytes.count && bytes[offset] == byte,"Malformed Safetensors JSON structure")
        offset += 1
    }
    mutating func string() throws -> String {
        whitespace(); let start = offset
        try consume(0x22)
        while offset < bytes.count {
            if bytes[offset] == 0x22 {
                offset += 1
                let raw = Data(bytes[start..<offset])
                guard let decoded = try JSONSerialization.jsonObject(with:raw,options:.fragmentsAllowed) as? String else { throw KodaError.invalid("Invalid JSON string") }
                return decoded
            }
            if bytes[offset] == 0x5c { offset += 1 }
            offset += 1
        }
        throw KodaError.invalid("Unterminated JSON string")
    }
    mutating func value(depth: Int) throws {
        try require(depth <= 64,"Safetensors header nesting exceeds 64")
        whitespace()
        try require(offset < bytes.count,"Incomplete JSON header")
        switch bytes[offset] {
        case 0x7b:
            offset += 1; whitespace(); var keys = Set<String>()
            if offset < bytes.count && bytes[offset] == 0x7d { offset += 1; return }
            while true {
                let key = try string()
                try require(keys.insert(key).inserted,"Duplicate or canonically ambiguous JSON key: \(key)")
                try consume(0x3a); try value(depth:depth+1); whitespace()
                if offset < bytes.count && bytes[offset] == 0x7d { offset += 1; return }
                try consume(0x2c)
            }
        case 0x5b:
            offset += 1; whitespace()
            if offset < bytes.count && bytes[offset] == 0x5d { offset += 1; return }
            while true {
                try value(depth:depth+1); whitespace()
                if offset < bytes.count && bytes[offset] == 0x5d { offset += 1; return }
                try consume(0x2c)
            }
        case 0x22: _ = try string()
        default:
            let start = offset
            while offset < bytes.count && ![UInt8(0x2c),0x5d,0x7d,0x20,0x09,0x0a,0x0d].contains(bytes[offset]) { offset += 1 }
            try require(offset > start,"Invalid JSON value")
            let token = Array(bytes[start..<offset])
            if token != Array("true".utf8) && token != Array("false".utf8) && token != Array("null".utf8) {
                let canonical = token == [0x30] || (token.first.map { (0x31...0x39).contains($0) } == true && token.allSatisfy { (0x30...0x39).contains($0) })
                try require(canonical && Int(String(decoding:token,as:UTF8.self)) != nil,"Header numbers must be canonical nonnegative machine integers")
            }
        }
    }
}
