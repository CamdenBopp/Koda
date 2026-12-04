import Foundation
import KodaCore

public enum MetricDirection: String, Codable, Sendable { case higherIsBetter, lowerIsBetter, informational }
public enum MetricAggregation: String, Codable, Sendable { case mean, weightedMean, perplexity }
public enum MetricOutcome: String, Codable, Sendable { case pass, fail, score, ignored, error }

public struct MetricDefinition: Codable, Equatable, Sendable {
    public let id: String
    public let version: String
    public let direction: MetricDirection
    public let aggregation: MetricAggregation
    public let parameters: [String:String]
    public init(id: String, version: String = "1", direction: MetricDirection, aggregation: MetricAggregation = .mean, parameters: [String:String] = [:]) {
        self.id = id; self.version = version; self.direction = direction; self.aggregation = aggregation; self.parameters = parameters
    }
    public func validate() throws {
        try validateIdentity(id,version)
        try validateMetadata(parameters)
    }
}
func validateIdentity(_ id: String, _ version: String) throws {
    try require(!id.isEmpty && id.utf8.count <= 256 && !version.isEmpty && version.utf8.count <= 256,"Invalid evaluation identity/version")
}
func validateMetadata(_ metadata: [String:String]) throws {
    try require(metadata.count <= 128 && metadata.allSatisfy { !$0.key.isEmpty && $0.key.utf8.count <= 256 && $0.value.utf8.count <= 16384 },"Evaluation metadata exceeds bounds")
    try require(metadata.reduce(0) { $0+$1.key.utf8.count+$1.value.utf8.count } <= 64*1024,"Evaluation metadata exceeds 64 KiB")
}

/// Ignored/error observations are explicit and excluded from numeric aggregation.
public struct MetricObservation: Codable, Equatable, Sendable {
    public let outcome: MetricOutcome
    public let value: Double?
    public let weight: Double
    public let rationale: String?
    public init(outcome: MetricOutcome, value: Double? = nil, weight: Double = 1, rationale: String? = nil) {
        self.outcome = outcome; self.value = value; self.weight = weight; self.rationale = rationale
    }
    public static func pass(_ rationale: String? = nil) -> Self { Self(outcome:.pass,value:1,rationale:rationale) }
    public static func fail(_ rationale: String? = nil) -> Self { Self(outcome:.fail,value:0,rationale:rationale) }
    public static func score(_ value: Double, weight: Double = 1) -> Self { Self(outcome:.score,value:value,weight:weight) }
    public static func ignored(_ rationale: String) -> Self { Self(outcome:.ignored,rationale:rationale) }
    public static func error(_ rationale: String) -> Self { Self(outcome:.error,rationale:rationale) }
    public var eligible: Bool { outcome == .pass || outcome == .fail || outcome == .score }
    public func validate() throws {
        try require(weight.isFinite && weight > 0,"Invalid metric weight")
        if let rationale { try require(rationale.utf8.count <= 4096,"Metric rationale exceeds bounds") }
        if eligible {
            try require(value?.isFinite == true,"Eligible metric requires a finite value")
            if outcome == .pass { try require(value == 1,"Pass observation must equal one") }
            if outcome == .fail { try require(value == 0,"Fail observation must equal zero") }
        } else {
            try require(value == nil && rationale?.isEmpty == false,"Ignored/error observation requires rationale and no value")
        }
    }
}

public struct MetricSummary: Codable, Equatable, Sendable {
    public let definition: MetricDefinition
    public let passCount: Int
    public let failCount: Int
    public let scoreCount: Int
    public let ignoredCount: Int
    public let errorCount: Int
    public let eligibleCount: Int
    public let totalWeight: Double?
    public let mean: Double?
    /// Perplexity is exp(weighted mean NLL); nil on overflow, with error recorded.
    public let value: Double?
    public let aggregationError: String?
    public init(definition: MetricDefinition, observations: [MetricObservation]) throws {
        try definition.validate()
        for observation in observations { try observation.validate() }
        self.definition = definition
        passCount = observations.filter { $0.outcome == .pass }.count
        failCount = observations.filter { $0.outcome == .fail }.count
        scoreCount = observations.filter { $0.outcome == .score }.count
        ignoredCount = observations.filter { $0.outcome == .ignored }.count
        errorCount = observations.filter { $0.outcome == .error }.count
        let usable = observations.filter(\.eligible)
        eligibleCount = usable.count
        let weighted = definition.aggregation != .mean
        let denominator = usable.reduce(0) { $0 + (weighted ? $1.weight : 1) }
        if !denominator.isFinite { totalWeight = nil; mean = nil; value = nil; aggregationError = "Metric weight overflow"; return }
        totalWeight = denominator
        if usable.isEmpty { mean = nil; value = nil; aggregationError = nil; return }
        // Divide weights first, avoiding overflow in value * weight intermediates.
        let result = usable.reduce(0) { $0 + $1.value! * ((weighted ? $1.weight : 1)/denominator) }
        if !result.isFinite { mean = nil; value = nil; aggregationError = "Metric mean overflow"; return }
        mean = result
        let transformed = definition.aggregation == .perplexity ? exp(result) : result
        value = transformed.isFinite ? transformed : nil
        aggregationError = transformed.isFinite ? nil : "Metric transformation overflow; mean retained"
    }
}

public struct EvaluationSample<Input: Codable & Sendable>: Codable, Sendable {
    public let id: String
    public let input: Input
    public init(id: String, input: Input) { self.id = id; self.input = input }
}
public struct EvaluationSuite<Input: Codable & Sendable>: Codable, Sendable {
    public let schemaVersion: Int
    public let id: String
    public let version: String
    public let samples: [EvaluationSample<Input>]
    public let metadata: [String:String]
    public init(id: String, version: String = "1", samples: [EvaluationSample<Input>], metadata: [String:String] = [:]) {
        schemaVersion = 1; self.id = id; self.version = version; self.samples = samples; self.metadata = metadata
    }
    public func validate() throws {
        try require(schemaVersion == 1,"Unsupported evaluation suite schema")
        try validateIdentity(id,version); try validateMetadata(metadata)
        try require((1...512).contains(samples.count) && Set(samples.map(\.id)).count == samples.count,"Suite requires 1...512 unique sample IDs")
        for sample in samples { try validateIdentity(sample.id,"1") }
        try require(JSONArtifact.encode(self).count <= 8*1024*1024,"Evaluation suite exceeds 8 MiB")
    }
}
public struct SubjectIdentity: Codable, Equatable, Sendable {
    public let id: String
    public let revision: String
    public let metadata: [String:String]
    public init(id: String, revision: String, metadata: [String:String] = [:]) { self.id = id; self.revision = revision; self.metadata = metadata }
    public func validate() throws { try validateIdentity(id,revision); try validateMetadata(metadata) }
}
public struct EvaluationSubject<Input: Sendable, Output: Sendable>: Sendable {
    public let identity: SubjectIdentity
    let produce: @Sendable (Input) async throws -> Output
    public init(identity: SubjectIdentity, produce: @escaping @Sendable (Input) async throws -> Output) { self.identity = identity; self.produce = produce }
}
public struct Evaluator<Input: Sendable, Output: Sendable>: Sendable {
    public let definition: MetricDefinition
    let evaluate: @Sendable (Input,Output) async throws -> MetricObservation
    public init(definition: MetricDefinition, evaluate: @escaping @Sendable (Input,Output) async throws -> MetricObservation) { self.definition = definition; self.evaluate = evaluate }
    public func callAsFunction(_ input: Input, _ output: Output) async throws -> MetricObservation {
        try Task.checkCancellation()
        let result = try await evaluate(input,output); try result.validate()
        try Task.checkCancellation(); return result
    }
    public func withDefinition(_ definition: MetricDefinition) -> Self { Self(definition:definition,evaluate:evaluate) }
    /// Reuse a scorer on an embedded output while keeping its metric definition.
    public func mapOutput<NewOutput: Sendable>(_ transform: @escaping @Sendable (NewOutput) throws -> Output) -> Evaluator<Input,NewOutput> {
        Evaluator<Input,NewOutput>(definition:definition) { input,output in try await evaluate(input,transform(output)) }
    }
}
public struct EvaluationResult<Output: Codable & Sendable>: Codable, Sendable {
    public let id: String
    public let output: Output?
    public let subjectError: String?
    /// Keys are the unique, versioned definitions in EvaluationRun.metrics.
    public let metrics: [String:MetricObservation]
}
public struct EvaluationRun<Input: Codable & Sendable, Output: Codable & Sendable>: Codable, Sendable {
    public let schemaVersion: Int
    public let suite: EvaluationSuite<Input>
    public let subject: SubjectIdentity
    public let metrics: [MetricDefinition]
    public let specificationSHA256: String
    public let results: [EvaluationResult<Output>]
    public let summaries: [MetricSummary]
    public let elapsedSeconds: Double
    public let environment: String
    public var hasErrors: Bool { results.contains { $0.subjectError != nil || $0.metrics.values.contains { $0.outcome == .error } } || summaries.contains { $0.aggregationError != nil } }
    /// Validates identities, recorded outcome/aggregate consistency and the run spec.
    /// Arbitrary output semantics and custom evaluator code require the caller's oracle.
    public func validate() throws {
        try require(schemaVersion == 1 && elapsedSeconds.isFinite && elapsedSeconds >= 0,"Invalid evaluation run schema/timing")
        try suite.validate(); try subject.validate()
        try require((1...32).contains(metrics.count) && Set(metrics.map(\.id)).count == metrics.count,"Invalid saved metric definitions")
        for metric in metrics { try metric.validate() }
        try require(specificationSHA256 == sha256(JSONArtifact.encode(RunSpecification(suite:suite,subject:subject,metrics:metrics))),"Saved evaluation specification fingerprint mismatch")
        try require(results.map(\.id) == suite.samples.map(\.id),"Saved results do not match suite order/IDs")
        for row in results {
            try require(Set(row.metrics.keys) == Set(metrics.map(\.id)),"Saved metric keys differ from definitions")
            if let error = row.subjectError {
                try require(row.output == nil && error.utf8.count <= 4096 && row.metrics.values.allSatisfy { $0.outcome == .error },"Invalid subject-error row")
            } else { try require(row.output != nil,"Missing subject output") }
            for value in row.metrics.values { try value.validate() }
        }
        let expected = try metrics.map { definition in try MetricSummary(definition:definition,observations:results.map { $0.metrics[definition.id]! }) }
        try require(expected == summaries,"Saved summaries disagree with recorded observations")
        try require(JSONArtifact.encode(results).count <= 64*1024*1024,"Saved results exceed 64 MiB")
    }
    public func writeNew(to url: URL) throws {
        try validate(); try Task.checkCancellation()
        try require(JSONArtifact.encode(self).count <= 80*1024*1024,"Evaluation artifact exceeds 80 MiB")
        try JSONArtifact.writeNew(self,to:url)
    }
    public static func load(_ data: Data) throws -> Self {
        try require(data.count <= 80*1024*1024,"Evaluation artifact exceeds 80 MiB")
        let result = try JSONDecoder().decode(Self.self,from:data); try result.validate(); return result
    }
}
private struct RunSpecification<Input: Codable & Sendable>: Encodable {
    let suite: EvaluationSuite<Input>
    let subject: SubjectIdentity
    let metrics: [MetricDefinition]
}
func evaluationError(_ error: any Error) -> String {
    let message = String(decoding:String(describing:error).utf8.prefix(3000),as:UTF8.self)
    return message.isEmpty ? "Unspecified error" : message
}

public enum EvaluationRunner {
    /// Sequential, deterministic sample order. Per-sample errors are retained;
    /// task cancellation is thrown and is never converted into an error metric.
    public static func run<Input: Codable & Sendable, Output: Codable & Sendable>(suite: EvaluationSuite<Input>, subject: EvaluationSubject<Input,Output>, evaluators: [Evaluator<Input,Output>]) async throws -> EvaluationRun<Input,Output> {
        try suite.validate(); try subject.identity.validate()
        try require((1...32).contains(evaluators.count) && Set(evaluators.map { $0.definition.id }).count == evaluators.count,"Evaluation requires 1...32 unique metric IDs")
        let definitions = evaluators.map(\.definition)
        for definition in definitions { try definition.validate() }
        let fingerprint = sha256(try JSONArtifact.encode(RunSpecification(suite:suite,subject:subject.identity,metrics:definitions)))
        let started = Date()
        var results = [EvaluationResult<Output>](), bytes = 0
        for sample in suite.samples {
            try Task.checkCancellation()
            var output: Output?, subjectError: String?, observations = [String:MetricObservation]()
            do { output = try await subject.produce(sample.input); try Task.checkCancellation() }
            catch is CancellationError { throw CancellationError() }
            catch { try Task.checkCancellation(); subjectError = evaluationError(error) }
            for evaluator in evaluators {
                try Task.checkCancellation()
                let observation: MetricObservation
                if let output {
                    do {
                        let value = try await evaluator(sample.input,output)
                        observation = value
                    } catch is CancellationError { throw CancellationError() }
                    catch { try Task.checkCancellation(); observation = .error(evaluationError(error)) }
                } else { observation = .error("Subject failed: \(subjectError ?? "missing output")") }
                observations[evaluator.definition.id] = observation
            }
            let row = EvaluationResult(id:sample.id,output:output,subjectError:subjectError,metrics:observations)
            bytes += try JSONArtifact.encode(row).count
            try require(bytes <= 64*1024*1024,"Evaluation results exceed 64 MiB")
            results.append(row)
        }
        let summaries = try definitions.map { definition in
            try MetricSummary(definition:definition,observations:results.map { $0.metrics[definition.id]! })
        }
        try Task.checkCancellation()
        return EvaluationRun(schemaVersion:1,suite:suite,subject:subject.identity,metrics:definitions,specificationSHA256:fingerprint,results:results,summaries:summaries,elapsedSeconds:Date().timeIntervalSince(started),environment:ProcessInfo.processInfo.operatingSystemVersionString)
    }
}
