import Foundation
import Testing
import Koda
@testable import KodaMLX

@Test func modelDirectoryAliasesResolveBeforeEnumerationAndLoading() throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent("koda-model-alias-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at:root) }
    let real = root.appendingPathComponent("real"), alias = root.appendingPathComponent("alias")
    try FileManager.default.createDirectory(at:real,withIntermediateDirectories:true)
    try Data("{}".utf8).write(to:real.appendingPathComponent("config.json"))
    try Data([1,2,3]).write(to:real.appendingPathComponent("model.safetensors"))
    try FileManager.default.createSymbolicLink(at:alias,withDestinationURL:real)
    #expect(try localModelDirectory(alias) == real.resolvingSymlinksInPath())
    #expect(try NativeExperiment.artifactHashes(directory:alias) == NativeExperiment.artifactHashes(directory:real))
    #expect(throws: KodaError.self) { try localModelDirectory(root.appendingPathComponent("missing")) }
}

@Test func realNativeSuiteArtifactRoundtrip() throws {
    let file = Bundle.module.url(forResource:"continuation-suite-report",withExtension:"json")!
    let report = try NativeSuiteEvaluation.load(Data(contentsOf:file))
    #expect(report.corpus.tokenCount == 46 && report.evaluation.results.count == 12)
    #expect(report.evaluation.hasErrors == false)
    let reopened = try NativeSuiteEvaluation.load(JSONArtifact.encode(report))
    #expect(reopened.evaluation.summaries == report.evaluation.summaries)
    #expect(reopened.evaluation.specificationSHA256 == report.evaluation.specificationSHA256)
}

@Test func nativeSuiteArtifactRevalidatesIdentityMetricsAndTokenEvidence() async throws {
    let suite = ContinuationSuite(id:"fixture",cases:[EvaluationCase(id:"a",prefix:"A",continuation:" a")])
    let distribution = try CategoricalDistribution(logits:[0,0])
    let scores = try ContinuationScores(tokens:[TokenComparison(targetID:0,baseline:distribution,candidate:distribution)])
    let output = try ConditionalLikelihood(prefixTokenIDs:[1],scores:scores)
    let hashes = ["model.safetensors":String(repeating:"a",count:64)]
    let identity = SubjectIdentity(id:"fixture",revision:sha256(try JSONArtifact.encode(hashes)),metadata:["adapter":"koda-native-conditional-likelihood-1","backend":activationProducer,"parameterDTypes":"bfloat16"])
    let run = try await EvaluationRunner.run(suite:suite.evaluationSuite,subject:EvaluationSubject<EvaluationCase,ConditionalLikelihood>(identity:identity) { _ in output },evaluators:ContinuationMetrics.standard())
    let native = NativeSuiteEvaluation(schemaVersion:1,configuration:suite,artifactSHA256:hashes,scoringSemantics:"fixture",evaluation:run,corpus:try ContinuationCorpus([scores]),parameterDTypes:["bfloat16"],elapsedSeconds:0,peakMLXBytes:0,peakProcessResidentBytes:0,caseTimings:nil,modelLoadSeconds:nil)
    try native.validate()
    let reopened = try NativeSuiteEvaluation.load(JSONArtifact.encode(native))
    #expect(reopened.evaluation.summaries == run.summaries)
    for section in ["corpus","artifactSHA256"] {
        var raw = try JSONSerialization.jsonObject(with:JSONArtifact.encode(native)) as! [String:Any]
        if section == "corpus" {
            var corpus = raw[section] as! [String:Any]; corpus["tokenCount"] = 9; raw[section] = corpus
        } else { raw[section] = ["model.safetensors":String(repeating:"b",count:64)] }
        #expect(throws: KodaError.self) { try NativeSuiteEvaluation.load(JSONSerialization.data(withJSONObject:raw)) }
    }
}
