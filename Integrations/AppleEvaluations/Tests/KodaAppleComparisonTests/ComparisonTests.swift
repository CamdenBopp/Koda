import Testing
@testable import KodaAppleComparison

@Test func cleanAppleAndKodaResultsMatchPerRowAndAggregate() async throws {
    let result = try await runComparison(subjectError:false,directory:nil)
    #expect(result.resultsMatch && result.appleMeans == [2.0/3,1.0/3])
    #expect(result.appleRows.count == 4 && result.appleSubjectErrors == 0)
}
@Test func subjectFailuresRemainDistinctFromIgnoredAndFailedScores() async throws {
    let result = try await runComparison(subjectError:true,directory:nil)
    #expect(result.resultsMatch && result.appleRows.count == 5 && result.appleSubjectErrors == 1)
    #expect(result.appleMeans == [2.0/3,1.0/3])
}
