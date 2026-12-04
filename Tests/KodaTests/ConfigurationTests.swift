import Foundation
import Testing
import Koda

@Test func strictConfigurationRoundTripAndUnknownFields() throws {
    let config = ExperimentConfiguration.smoke
    #expect(try ExperimentConfiguration.load(JSONArtifact.encode(config)) == config)
    var object = try JSONSerialization.jsonObject(with:JSONArtifact.encode(config)) as! [String:Any]
    var policy = object["acceptance"] as! [String:Any]
    policy["maximimMeanKL"] = 100
    object["acceptance"] = policy
    #expect(throws: KodaError.self) { try ExperimentConfiguration.load(JSONSerialization.data(withJSONObject:object)) }
}
@Test func splitLeakageAndLimitsFailBeforeInference() throws {
    let source = ExperimentConfiguration.smoke.dataset
    let overlapping = TextDataset(extractionPositive:source.extractionPositive,extractionNegative:source.extractionNegative,validation:source.validation,audit:[EvaluationCase(id:"new",prefix:"  THE CAPITAL\nOF SPAIN IS ",continuation:" Madrid")])
    #expect(throws: KodaError.self) { try overlapping.validate() }
    let tooStrict = ExperimentConfiguration(dataset:source,acceptance:AcceptancePolicy(minimumSamplesPerSplit:3))
    #expect(throws: KodaError.self) { try tooStrict.validate() }
    #expect(throws: KodaError.self) { try AcceptancePolicy(maximumMeanKL:.nan).validate() }
    #expect(throws: KodaError.self) { try ExperimentConfiguration(dataset:source,maximumPrefixTokens:0).validate() }
}
private func observation(_ candidate: Double = 0.95, kl: Double = 0.002, correct: Bool = true) -> QualityObservation {
    QualityObservation(baselineNLL:1,candidateNLL:candidate,forwardKL:kl,baselineCorrect:true,candidateCorrect:correct)
}
@Test func auditRegressionCannotBeHiddenByValidationGain() throws {
    let result = try AcceptanceDecision.evaluate(validation:[observation(0.1)],audit:[observation(1.1)],runtimeDrift:0,policy:AcceptancePolicy())
    #expect(result.status == "rejected")
    #expect(result.checks.filter { !$0.passed }.map(\.name) == ["audit.meanNLLRegression"])
}
@Test func acceptancePolicyUsesBakedScoresAndExplicitEquivalence() throws {
    let good = [observation()]
    let optional = try AcceptanceDecision.evaluate(validation:good,audit:good,runtimeDrift:0.625,policy:AcceptancePolicy())
    #expect(optional.status == "accepted")
    let required = try AcceptanceDecision.evaluate(validation:good,audit:good,runtimeDrift:0.625,policy:AcceptancePolicy(requireRuntimeEquivalence:true))
    #expect(required.status == "rejected")
    #expect(required.checks.last?.name == "runtime.logitDrift")
    let exact = try AcceptanceDecision.evaluate(validation:[observation(1,kl:0.01)],audit:[observation(1,kl:0.01)],runtimeDrift:0.0001,policy:AcceptancePolicy(requireRuntimeEquivalence:true))
    #expect(exact.status == "accepted")
}
@Test func acceptanceRejectsMissingEvidenceAndMetricInvalidity() throws {
    let result = try AcceptanceDecision.evaluate(validation:[observation()],audit:[observation(correct:false)],runtimeDrift:0,policy:AcceptancePolicy(minimumSamplesPerSplit:2))
    #expect(result.status == "rejected")
    #expect(result.checks.contains { $0.name == "audit.accuracyDrop" && !$0.passed })
    #expect(throws: KodaError.self) { try AcceptanceDecision.evaluate(validation:[],audit:[observation()],runtimeDrift:0,policy:AcceptancePolicy()) }
    #expect(throws: KodaError.self) { try AcceptanceDecision.evaluate(validation:[observation(.nan)],audit:[observation()],runtimeDrift:0,policy:AcceptancePolicy()) }
}

@Test func candidateExecutionCompatibilityAndValidationGate() throws {
    let config = ExperimentConfiguration.smoke
    #expect(config.resolvedCandidateExecution == .bakedWeights)
    var json = try JSONSerialization.jsonObject(with:JSONArtifact.encode(config)) as! [String:Any]
    json.removeValue(forKey:"candidateExecution")
    let legacy = try ExperimentConfiguration.load(JSONSerialization.data(withJSONObject:json))
    #expect(legacy.resolvedCandidateExecution == .runtimeProjection)
    let encoded = try JSONSerialization.jsonObject(with:JSONArtifact.encode(legacy)) as! [String:Any]
    #expect(encoded["candidateExecution"] == nil) // Preserve legacy canonical fingerprints.
    let checks = try AcceptanceDecision.splitChecks([observation(0.9,correct:false)],name:"validation",policy:AcceptancePolicy())
    #expect(checks.allSatisfy { $0.passed } == false)
    #expect(checks.contains { $0.name == "validation.accuracyDrop" && !$0.passed })
    let eligible = try AcceptanceDecision.splitChecks([observation()],name:"validation",policy:AcceptancePolicy()).allSatisfy { $0.passed }
    #expect(eligible)
}
