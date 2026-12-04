import Foundation
import KodaCore
import KodaNumerics

/// An independently authored, untrained causal transformer fixture. Not a pretrained LLM.
/// One attention head and one tanh feed-forward block; no KV cache or tokenizer ambiguity.
public struct ReferenceTransformer: Codable, Equatable, Sendable {
    public let formatVersion: Int
    public let vocabulary: [String]
    public let embedding: Matrix
    public let query: Matrix
    public let key: Matrix
    public let value: Matrix
    public let attentionOutput: Matrix
    public let feedForward: Matrix
    public let readout: Matrix
    public static let activationSite = "reference.final-residual.before-readout"
    public var width: Int { embedding.columns }

    public init(seed: UInt64 = 17, width: Int = 8) throws {
        try require((2...64).contains(width), "Reference width must be 2...64")
        var random = SeededRandom(seed: seed)
        func matrix(_ rows: Int, _ columns: Int) throws -> Matrix {
            try Matrix(rows: rows, columns: columns, values: (0..<(rows*columns)).map { _ in (random.uniform()*2-1)/sqrt(Double(columns)) })
        }
        formatVersion = 1
        vocabulary = ["a", "b", "c", "d", "e", "f", "g", "h"]
        embedding = try matrix(vocabulary.count,width)
        query = try matrix(width,width); key = try matrix(width,width); value = try matrix(width,width)
        attentionOutput = try matrix(width,width); feedForward = try matrix(width,width)
        readout = try matrix(vocabulary.count,width)
    }
    private init(copy: Self, readout: Matrix) {
        formatVersion = copy.formatVersion; vocabulary = copy.vocabulary; embedding = copy.embedding
        query = copy.query; key = copy.key; value = copy.value; attentionOutput = copy.attentionOutput
        feedForward = copy.feedForward; self.readout = readout
    }
    public func validate() throws {
        try require(formatVersion == 1 && vocabulary.count == 8 && (2...64).contains(width), "Unsupported reference checkpoint")
        try require(Set(vocabulary).count == vocabulary.count, "Duplicate vocabulary")
        for matrix in [embedding,query,key,value,attentionOutput,feedForward,readout] { _ = try matrix.validated() }
        try require(embedding.rows == vocabulary.count && readout.rows == vocabulary.count && readout.columns == width, "Invalid embedding/readout")
        for matrix in [query,key,value,attentionOutput,feedForward] {
            try require(matrix.rows == width && matrix.columns == width, "Invalid transformer matrix")
        }
    }
    public func activation(tokens: [Int]) throws -> [Double] {
        try validate()
        try require(!tokens.isEmpty && tokens.count <= 64 && tokens.allSatisfy { vocabulary.indices.contains($0) }, "Invalid reference token sequence")
        let inputs = tokens.enumerated().map { position, token in
            (0..<width).map { embedding[token,$0] + 0.05*sin(Double(position+1)*Double($0+1)) }
        }
        let queries = try inputs.map { try query.applied(to: $0) }
        let keys = try inputs.map { try key.applied(to: $0) }
        let values = try inputs.map { try value.applied(to: $0) }
        // Only the final token is required; its causal attention sees the complete prefix.
        let scores = try keys.map { try Numerics.dot(queries.last!, $0)/sqrt(Double(width)) }
        let probabilities = try Numerics.logSoftmax(scores).map(exp)
        var context = [Double](repeating: 0, count: width)
        for i in inputs.indices { for j in context.indices { context[j] += probabilities[i]*values[i][j] } }
        let attention = try attentionOutput.applied(to: context)
        let residual = zip(inputs.last!,attention).map(+)
        let mlp = try feedForward.applied(to: residual).map(tanh)
        return zip(residual,mlp).map(+)
    }
    public func logits(tokens: [Int], direction: [Double]? = nil, strength: Double = 0) throws -> [Double] {
        var hidden = try activation(tokens: tokens)
        if let direction { hidden = try Numerics.project(hidden, direction: direction, strength: strength) }
        else { try require(strength == 0, "Direction is required for nonzero strength") }
        return try readout.applied(to: hidden)
    }
    /// W' = W(I-alpha uuᵀ) at the readout input, equivalent to the named runtime site.
    /// The original is immutable, including when the candidate's caller throws or cancels.
    public func edited(direction: [Double], strength: Double) throws -> Self {
        Self(copy: self, readout: try Numerics.editInput(readout, direction: direction, strength: strength))
    }
}
