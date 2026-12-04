import Foundation
import Koda
import MLX
import MLXLLM
import MLXLMCommon

let generationProducer = "koda-direct-generation-1; lowest-index greedy or SplitMix64 host-Double categorical temperature; raw text; no cache sharing;\(activationProducer)"
func generationIdentity(context: ModelContext, directory: URL, settings: GenerationSettings, vocabulary: Int) throws -> ([Int],ResolvedThinkingBoundary?) {
    var stops = Set<Int>()
    if let id = context.tokenizer.eosTokenId { stops.insert(id) }
    for name in ["config.json","generation_config.json"] {
        let file = directory.appendingPathComponent(name)
        if FileManager.default.fileExists(atPath:file.path), let object = try JSONSerialization.jsonObject(with:JSONArtifact.readData(from:file,maximumBytes:1024*1024)) as? [String:Any] {
            if let id = object["eos_token_id"] as? Int { stops.insert(id) }
            if let ids = object["eos_token_id"] as? [Int] { stops.formUnion(ids) }
        }
    }
    try require(!stops.isEmpty && stops.allSatisfy { (0..<vocabulary).contains($0) },"Generation needs valid recorded EOS identities")
    var boundary: ResolvedThinkingBoundary?
    if let requested = settings.thinking {
        func resolve(_ marker: String) throws -> Int {
            guard let id = context.tokenizer.convertTokenToId(marker) else { throw KodaError.invalid("Thinking marker is not a known token") }
            try require(context.tokenizer.encode(text:marker,addSpecialTokens:false) == [id] && (0..<vocabulary).contains(id),"Thinking boundary must resolve to one exact token")
            return id
        }
        boundary = try ResolvedThinkingBoundary(startID:resolve(requested.startToken),endID:resolve(requested.endToken),startsInsideThinking:requested.startsInsideThinking)
    }
    _ = try TokenPhaseCounts.classify([],stopIDs:stops.sorted(),boundary:boundary)
    return (stops.sorted(),boundary)
}
func generateSample(context: ModelContext, problem: GenerationProblem, sampleIndex: Int, seed: UInt64, arm: String, settings: GenerationSettings, stopIDs: [Int], thinking: ResolvedThinkingBoundary?, vocabulary: Int, kvBudget: Int) throws -> GeneratedSample {
    try settings.validate(); try Task.checkCancellation()
    let prompt = context.tokenizer.encode(text:problem.prompt,addSpecialTokens:true)
    try require((1...settings.maximumPrefixTokens).contains(prompt.count),"Generation prefix exceeds bound")
    try validateActivationTokens(prompt,vocabulary:vocabulary)
    if thinking?.startsInsideThinking == true { try require((prompt.lastIndex(of:thinking!.startID) ?? -1) > (prompt.lastIndex(of:thinking!.endID) ?? -1),"Prompt does not end inside the declared thinking boundary") }
    let caches = try context.model.newCache(parameters:nil)
    try require(!caches.isEmpty && caches.allSatisfy { $0.offset == 0 && $0.maxSize == nil },"Generation requires fresh full-precision append-only caches")
    var state: LMOutput.State?, input = prompt, generated = [Int](), rng = SeededRandom(seed:seed), forwards = 0
    let indices = MLXArray(0..<vocabulary)
    for _ in 0..<settings.maximumNewTokens {
        try Task.checkCancellation()
        let output = context.model(LMInput.Text(tokens:MLXArray(input).expandedDimensions(axis:0)),cache:caches,state:state)
        try require(output.logits.ndim == 3 && output.logits.shape[0] == 1 && output.logits.shape[1] == input.count && output.logits.shape[2] == vocabulary && output.logits.nbytes <= 256*1024*1024,"Generation logits exceed layout/byte contract")
        eval(output.logits); state = output.state; forwards += 1
        try require(caches.reduce(0) { $0+$1.innerState().reduce(0) { $0+$1.nbytes } } <= kvBudget,"Generation KV cache exceeds budget")
        try Task.checkCancellation()
        let row = output.logits[0,output.logits.shape[1]-1].asType(.float32)
        let token: Int
        if settings.temperature == 0 {
            let index = MLX.min(which(equal(row,MLX.max(row)),indices,vocabulary),axis:0), finite = MLX.all(isFinite(row))
            eval(index,finite); try require(finite.item(Bool.self),"Nonfinite generation logits"); token = index.item(Int.self)
        } else {
            let values = row.asArray(Float.self).map { Double($0)/settings.temperature }
            let probabilities = try Numerics.logSoftmax(values).map(exp), uniform = rng.uniform()
            var cumulative = 0.0, selected = probabilities.count-1
            for index in probabilities.indices { cumulative += probabilities[index]; if uniform < cumulative { selected = index; break } }
            token = selected
        }
        try require((0..<vocabulary).contains(token),"Generated token outside vocabulary")
        generated.append(token)
        if stopIDs.contains(token) { break }
        input = [token]
    }
    let offset = prompt.count+generated.count-1
    try require(caches.allSatisfy { $0.offset == offset },"Generation cache timeline differs from exact forward census")
    let visible = generated.filter { !stopIDs.contains($0) }, answer = TokenPhaseCounts.answerTokens(generated,stopIDs:stopIDs,boundary:thinking)
    let text = context.tokenizer.decode(tokenIds:visible,skipSpecialTokens:false), graded = context.tokenizer.decode(tokenIds:answer,skipSpecialTokens:true)
    return GeneratedSample(problemID:problem.id,sampleIndex:sampleIndex,seed:seed,armID:arm,promptTokenIDs:prompt,generatedTokenIDs:generated,responseText:text,gradedText:graded,finishReason:stopIDs.contains(generated.last!) ? "stopToken":"tokenLimit",correct:problem.correct(graded),phases:try TokenPhaseCounts.classify(generated,stopIDs:stopIDs,boundary:thinking),forwardCount:forwards,cacheOffset:offset)
}
