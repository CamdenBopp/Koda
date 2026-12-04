import Foundation
import Koda
import MLX

public enum NativeLikelihoodBackend: String, Codable, Sendable {
    case mlxFloat32, mlxBatchedFloat32, referenceDouble
    var adapter: String {
        switch self {
        case .referenceDouble: "koda-native-conditional-likelihood-1"
        case .mlxFloat32: "koda-native-conditional-likelihood-2"
        case .mlxBatchedFloat32: "koda-native-conditional-likelihood-3"
        }
    }
    var policy: String {
        switch self {
        case .referenceDouble: "model logits through Float32; natural-log probabilities in Double"
        case .mlxFloat32: "mlx-centered-float32-1; lowest-index ties; ordered Double host sums; natural logarithms"
        case .mlxBatchedFloat32: "mlx-centered-float32-batched-1; at most 16 rows and 2097152 work elements per chunk; lowest-index ties; ordered Double host sums; natural logarithms"
        }
    }
}
/// Only compact scalars leave MLX. One selected vocabulary row lives at a time.
func reducedTokenComparison(target: Int, baseline: MLXArray, candidate: MLXArray? = nil) throws -> TokenComparison {
    try Task.checkCancellation()
    try require(baseline.ndim == 1 && baseline.size > 0 && baseline.size <= 1_000_000 && (0..<baseline.size).contains(target) && (candidate == nil || candidate!.shape == baseline.shape),"Invalid likelihood reduction shape/target")
    let a = baseline.asType(.float32), b = (candidate ?? baseline).asType(.float32)
    let aMax = MLX.max(a,stream:.gpu), bMax = MLX.max(b,stream:.gpu)
    let ac = a-aMax, bc = b-bMax
    let az = logSumExp(ac,stream:.gpu), bz = logSumExp(bc,stream:.gpu)
    let an = az-ac[target], bn = bz-bc[target]
    let indices = MLXArray(0..<baseline.size)
    let at = MLX.min(which(equal(a,aMax),indices,baseline.size),axis:0,stream:.gpu)
    let bt = MLX.min(which(equal(b,bMax),indices,baseline.size),axis:0,stream:.gpu)
    let logP = ac-az, logQ = bc-bz
    let kl = candidate == nil ? MLXArray(Float(0)) : MLX.sum(exp(logP)*(logP-logQ),axis:0,stream:.gpu)
    let finite = MLX.all(isFinite(a)), finiteB = MLX.all(isFinite(b)), centered = MLX.all(isFinite(ac)), centeredB = MLX.all(isFinite(bc))
    eval(an,bn,at,bt,kl,finite,finiteB,centered,centeredB)
    try require(finite.item(Bool.self) && finiteB.item(Bool.self) && centered.item(Bool.self) && centeredB.item(Bool.self),"Nonfinite scoring logits/reduction")
    let aValue = Double(an.item(Float.self)), bValue = Double(bn.item(Float.self)), divergence = Double(kl.item(Float.self))
    try require([aValue,bValue,divergence].allSatisfy(\.isFinite) && divergence >= -1e-4,"Invalid reduced likelihood/divergence")
    return try TokenComparison(targetID:target,baselineNLL:aValue,candidateNLL:bValue,forwardKL:max(0,divergence),baselineTopToken:at.item(Int.self),candidateTopToken:bt.item(Int.self))
}
func scoreLikelihoodRows(_ logits: MLXArray, plan: TeacherForcingPlan, baseline: MLXArray? = nil, backend: NativeLikelihoodBackend = .mlxBatchedFloat32) throws -> ContinuationScores {
    try require(logits.ndim == 3 && logits.shape[0] == 1 && logits.nbytes <= 256*1024*1024 && logits.shape[1] == plan.inputIDs.count && (baseline == nil || baseline!.shape == logits.shape),"Invalid likelihood tensor")
    if backend == .mlxBatchedFloat32 {
        let chunkSize = try likelihoodChunkSize(vocabulary:logits.shape[2])
        var result = [TokenComparison]()
        for first in stride(from:0,to:plan.positions.count,by:chunkSize) {
            try Task.checkCancellation()
            let end = min(first+chunkSize,plan.positions.count), positions = Array(plan.positions[first..<end])
            let rows = take(logits,MLXArray(positions),axis:1).reshaped([positions.count,logits.shape[2]])
            let base = baseline.map { take($0,MLXArray(positions),axis:1).reshaped(rows.shape) }
            result += try batchedTokenComparisons(targets:Array(plan.targetIDs[first..<end]),baseline:base ?? rows,candidate:base == nil ? nil:rows)
        }
        return try ContinuationScores(tokens:result)
    }
    let tokens = try plan.positions.indices.map { i -> TokenComparison in
        let row = logits[0,plan.positions[i]], base = baseline.map { $0[0,plan.positions[i]] }
        if backend == .mlxFloat32 { return try reducedTokenComparison(target:plan.targetIDs[i],baseline:base ?? row,candidate:base == nil ? nil:row) }
        let candidate = try CategoricalDistribution(logits:row.asArray(Float.self).map(Double.init))
        let reference = try base.map { try CategoricalDistribution(logits:$0.asArray(Float.self).map(Double.init)) } ?? candidate
        return try TokenComparison(targetID:plan.targetIDs[i],baseline:reference,candidate:candidate)
    }
    return try ContinuationScores(tokens:tokens)
}

/// Each Float32 vocabulary-shaped work tensor is at most 8 MiB. The bound is
/// per tensor, not a process/backend allocation ceiling.
func likelihoodChunkSize(vocabulary: Int) throws -> Int {
    try require((1...1_000_000).contains(vocabulary),"Unsupported reduction vocabulary")
    return min(16,2_097_152/vocabulary)
}
func batchedTokenComparisons(targets: [Int], baseline: MLXArray, candidate: MLXArray? = nil) throws -> [TokenComparison] {
    try Task.checkCancellation()
    try require(baseline.ndim == 2,"Batched reduction requires [row,vocabulary]")
    let rows = baseline.shape[0], vocabulary = baseline.shape[1]
    let limit = try likelihoodChunkSize(vocabulary:vocabulary)
    try require(rows > 0 && rows <= limit && targets.count == rows && targets.allSatisfy { (0..<vocabulary).contains($0) } && (candidate == nil || candidate!.shape == baseline.shape),"Invalid bounded reduction rows/targets")
    let a = baseline.asType(.float32), b = candidate?.asType(.float32) ?? a
    let am = MLX.max(a,axis:1,keepDims:true,stream:.gpu)
    let bm = candidate == nil ? am:MLX.max(b,axis:1,keepDims:true,stream:.gpu)
    let ac = a-am, bc = candidate == nil ? ac:b-bm
    let az = logSumExp(ac,axis:1,keepDims:true,stream:.gpu)
    let bz = candidate == nil ? az:logSumExp(bc,axis:1,keepDims:true,stream:.gpu)
    let selected = MLXArray(targets,[rows,1])
    let an = (az-takeAlong(ac,selected,axis:1)).reshaped([rows])
    let bn = candidate == nil ? an:(bz-takeAlong(bc,selected,axis:1)).reshaped([rows])
    let indices = MLXArray(0..<vocabulary)
    let at = MLX.min(which(equal(a,am),indices,vocabulary),axis:1,stream:.gpu)
    let bt = candidate == nil ? at:MLX.min(which(equal(b,bm),indices,vocabulary),axis:1,stream:.gpu)
    let logP = ac-az, logQ = bc-bz
    let kl = candidate == nil ? MLXArray([Float](repeating:0,count:rows)):MLX.sum(exp(logP)*(logP-logQ),axis:1,stream:.gpu)
    let finiteA = MLX.all(isFinite(a)), finiteB = candidate == nil ? finiteA:MLX.all(isFinite(b))
    let centeredA = MLX.all(isFinite(ac)), centeredB = candidate == nil ? centeredA:MLX.all(isFinite(bc))
    eval(an,bn,at,bt,kl,finiteA,finiteB,centeredA,centeredB)
    try require(finiteA.item(Bool.self) && finiteB.item(Bool.self) && centeredA.item(Bool.self) && centeredB.item(Bool.self),"Nonfinite batched logits/reduction")
    let av = an.asArray(Float.self), bv = bn.asArray(Float.self), kv = kl.asArray(Float.self)
    let ai = at.asArray(Int32.self), bi = bt.asArray(Int32.self)
    return try targets.indices.map { i in
        let divergence = Double(kv[i])
        try require(divergence.isFinite && divergence >= -1e-4,"Invalid batched KL reduction")
        return try TokenComparison(targetID:targets[i],baselineNLL:Double(av[i]),candidateNLL:Double(bv[i]),forwardKL:max(0,divergence),baselineTopToken:Int(ai[i]),candidateTopToken:Int(bi[i]))
    }
}
