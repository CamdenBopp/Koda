import Foundation
import Testing
import Koda

private func close(_ a: [Double], _ b: [Double], tolerance: Double = 1e-12) -> Bool {
    a.count == b.count && zip(a,b).allSatisfy { abs($0-$1) <= tolerance }
}
@Test func projectionOraclesAndDegeneracy() throws {
    let d = [3.0,4]
    #expect(close(try Numerics.project([5,0],direction:d),[3.2,-2.4]))
    #expect(close(try Numerics.project([5,0],direction:d,strength:0.5),[4.1,-1.2]))
    let projected = try Numerics.project([7,1],direction:d)
    #expect(close(projected,try Numerics.project(projected,direction:d)))
    #expect(close(projected,try Numerics.project([7,1],direction:[-6,-8])))
    #expect(throws: KodaError.self) { try Numerics.unit([0,0]) }
    #expect(throws: KodaError.self) { try Numerics.project([1],direction:d) }
    #expect(throws: KodaError.self) { try Numerics.unit([.nan,1]) }
    #expect(close(try Numerics.direction(positive:[[3,1],[5,3]],negative:[[1,1],[1,3]]),[1,0]))
}
@Test func affineAxisAndBias() throws {
    let w = try Matrix(rows:2,columns:2,values:[1,2,3,4])
    let (out,bias) = try Numerics.editOutput(w,bias:[1,-1],direction:[1,0],strength:1)
    #expect(close(zip(try out.applied(to:[5,6]),bias).map(+),[0,38]))
    let input = try Numerics.editInput(w,direction:[1,0],strength:1)
    #expect(close(zip(try input.applied(to:[5,6]),[1.0,-1]).map(+),[13,23]))
    #expect(w.values == [1,2,3,4])
}
@Test func stableDivergence() throws {
    #expect(abs(try Numerics.forwardKL(baseline:[0,0],candidate:[log(3.0),0])-0.1438410362258904) < 1e-12)
    #expect(close(try Numerics.logSoftmax([10000,10001]),try Numerics.logSoftmax([0,1])))
    #expect(throws: KodaError.self) { try Numerics.logSoftmax([.infinity]) }
}
@Test func densityNormalizationAndKnownValues() throws {
    let density = try GaussianMixture(lower:0,upper:1,observations:[0.25,0.75])
    #expect(density.sigmas == [0.25,0.25,0.25])
    #expect(abs(exp(try density.logDensity(0.5))-1.3405006961215937)<1e-12)
    var integral = 0.0
    for i in 0..<10000 { integral += exp(try density.logDensity((Double(i)+0.5)/10000))/10000 }
    #expect(abs(integral-1)<1e-8)
    #expect(try density.logDensity(1) == -.infinity)
    var rng = SeededRandom(seed:1)
    for _ in 0..<1000 { let x = try density.sample(using:&rng); #expect(x>=0 && x<1) }
}
@Test func replayAndTrialLifecycle() throws {
    var sampler = try Sampler(domain:.continuous(lower:-1,upper:1),seed:41)
    for _ in 0..<15 { let t=try sampler.ask(); if case .number(let x)=t.value { try sampler.finish(t.id,objective:pow(x-0.3,2)) } }
    var replay = try Sampler.restore(from:JSONArtifact.encode(sampler))
    for _ in 0..<10 {
        let a=try sampler.ask(),b=try replay.ask()
        #expect(a==b)
        #expect(throws: KodaError.self) { try sampler.ask() }
        #expect(throws: KodaError.self) { try sampler.finish(a.id,objective:.nan) }
        try sampler.fail(a.id,reason:"synthetic",cancelled:true)
        try replay.fail(b.id,reason:"synthetic",cancelled:true)
        #expect(throws: KodaError.self) { try sampler.finish(a.id,objective:0) }
    }
    #expect(sampler.trials.filter { $0.status == .complete }.count == 15)
}
@Test func categoricalSearchAndCheckpoint() throws {
    var sampler = try Sampler(domain:.categorical(["a","b","c"]),seed:3)
    for _ in 0..<30 {
        let t=try sampler.ask()
        try sampler.finish(t.id,objective:t.value == .category("b") ? 0:1)
    }
    let history=try Sampler.restore(from:JSONArtifact.encode(sampler)).trials
    #expect(history == sampler.trials)
    #expect(history.contains { $0.value == .category("b") && $0.objective == 0 })
}
@Test func modelCausalityRestorationAndExport() throws {
    let model=try ReferenceTransformer(),original=try JSONArtifact.encode(model)
    let d=try Numerics.unit([1,2,3,4,5,6,7,8])
    let prefix=[0,1,2]
    let baseline=try model.logits(tokens:prefix)
    #expect(close(baseline,try model.logits(tokens:prefix,direction:d,strength:0)))
    let candidate=try model.edited(direction:d,strength:0.7)
    #expect(close(try candidate.logits(tokens:prefix),try model.logits(tokens:prefix,direction:d,strength:0.7)))
    func throwingEdit() throws { _ = try model.edited(direction:d,strength:1); throw KodaError.invalid("injected") }
    #expect(throws: KodaError.self) { try throwingEdit() }
    #expect(try JSONArtifact.encode(model)==original)
    #expect(throws: KodaError.self) { try model.logits(tokens:[99]) }
}
@Test func experimentReproducibilityAndPublication() throws {
    let parent=FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? FileManager.default.removeItem(at:parent) }
    let a=try ExperimentRunner.runReference(output:parent.appendingPathComponent("a"))
    let b=try ExperimentRunner.runReference(output:parent.appendingPathComponent("b"))
    #expect(a.direction==b.direction && a.sampler.trials==b.sampler.trials)
    #expect(a.candidateValidation==b.candidateValidation && a.finalAudit==b.finalAudit)
    #expect(a.baselineRestored && a.exportMaxLogitError<1e-12)
    #expect(a.candidateValidation.objective<=a.baselineValidation.objective)
    #expect(throws: KodaError.self) { try ExperimentRunner.runReference(output:parent.appendingPathComponent("a")) }
    #expect(a.modelSHA256 != a.datasetSHA256)
}
@Test func cancellationDoesNotPublish() async throws {
    let path=FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    let task = Task {
        withUnsafeCurrentTask { $0?.cancel() }
        return try ExperimentRunner.runReference(output:path)
    }
    do { _ = try await task.value; Issue.record("Cancelled experiment completed") }
    catch is CancellationError { }
    #expect(!FileManager.default.fileExists(atPath:path.path))
}

@Test func cachedCategoricalDistributionMatchesAnalyticKL() throws {
    let p = try CategoricalDistribution(logits:[0,0])
    let q = try CategoricalDistribution(logits:[log(3.0),0])
    #expect(abs(try p.forwardKL(to:q)-0.1438410362258904) < 1e-12)
    #expect(abs(try q.negativeLogLikelihood(of:0) + log(0.75)) < 1e-12)
    #expect(q.topIndex == 0)
    #expect(throws: KodaError.self) { try q.negativeLogLikelihood(of:2) }
    #expect(throws: KodaError.self) { try p.forwardKL(to:CategoricalDistribution(logits:[0])) }
}
