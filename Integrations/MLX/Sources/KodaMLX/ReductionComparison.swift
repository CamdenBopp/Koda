import Foundation
import Koda

public struct NativeReductionComparison: Codable, Sendable {
    public let schemaVersion: Int
    public let actualSHA256: String
    public let referenceSHA256: String
    public let actualSpecificationSHA256: String
    public let referenceSpecificationSHA256: String
    public let caseCount: Int
    public let tokenCount: Int
    public let maximumNLLDifference: Double
    public let identicalTokenIDsAndPredictions: Bool
    public let acceptanceRule: String
}
extension NativeExperiment {
    public static func compareReductions(actual: URL, reference: URL) throws -> NativeReductionComparison {
        let actualData = try JSONArtifact.readData(from:actual,maximumBytes:80*1024*1024), referenceData = try JSONArtifact.readData(from:reference,maximumBytes:80*1024*1024)
        let a = try NativeSuiteEvaluation.load(actualData), b = try NativeSuiteEvaluation.load(referenceData)
        try require(a.configuration == b.configuration && a.artifactSHA256 == b.artifactSHA256 && [NativeLikelihoodBackend.mlxFloat32.adapter,NativeLikelihoodBackend.mlxBatchedFloat32.adapter].contains(a.evaluation.subject.metadata["adapter"] ?? "") && b.evaluation.subject.metadata["adapter"] == NativeLikelihoodBackend.referenceDouble.adapter,"Reduction comparison requires identical cases/model and MLX-versus-Double producers")
        var maximum = 0.0, count = 0
        for (left,right) in zip(a.evaluation.results,b.evaluation.results) {
            guard let x = left.output, let y = right.output else { throw KodaError.invalid("Missing reduction output") }
            try require(left.id == right.id && x.prefixTokenIDs == y.prefixTokenIDs && x.scores.tokens.count == y.scores.tokens.count,"Reduction case/token alignment mismatch")
            for (u,v) in zip(x.scores.tokens,y.scores.tokens) {
                try require(u.targetID == v.targetID && u.candidateTopToken == v.candidateTopToken,"Reduction target/prediction disagreement")
                let difference = abs(u.candidateNLL-v.candidateNLL)
                try require(difference <= 5e-5+5e-6*abs(v.candidateNLL),"Reduction exceeds declared Double-oracle tolerance")
                maximum = max(maximum,difference); count += 1
            }
        }
        return NativeReductionComparison(schemaVersion:1,actualSHA256:sha256(actualData),referenceSHA256:sha256(referenceData),actualSpecificationSHA256:a.evaluation.specificationSHA256,referenceSpecificationSHA256:b.evaluation.specificationSHA256,caseCount:a.configuration.cases.count,tokenCount:count,maximumNLLDifference:maximum,identicalTokenIDsAndPredictions:true,acceptanceRule:"Each target: abs(MLX Float32 NLL - host Double reference NLL) <= 5e-5 + 5e-6*abs(reference). All case/token identities and predictions exact. Model/config identical. Producers remain distinct; historical fingerprints unchanged.")
    }
}
