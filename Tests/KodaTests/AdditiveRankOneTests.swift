import Foundation
import Testing
import Koda

@Test func additiveRankOneUsesCorrectAxesMeanMagnitudeAndUnchangedBias() throws {
    let edit = try AdditiveRankOne(meanInput:[3,4,0],meanOutputNorm:10,direction:[2,0],strength:0.5)
    let weight = try Matrix(rows:2,columns:3,values:[1,2,3,4,5,6]), bias = [Double(7),-3]
    let candidate = try edit.applying(to:weight)
    #expect(candidate.values == [1.6,2.8,3,4,5,6])
    #expect(try edit.deltaOutput(for:[3,4,0]) == [5,0])
    let input = [Double(1),-2,3], base = try weight.applied(to:input), actual = try candidate.applied(to:input), delta = try edit.deltaOutput(for:input)
    #expect(zip(zip(actual,base),delta).allSatisfy { abs($0.0.0-$0.0.1-$0.1)<1e-12 })
    let actualWithBias: [Double] = zip(actual,bias).map { $0+$1 }
    let expectedWithoutBias: [Double] = zip(base,delta).map { $0+$1 }
    let expectedWithBias: [Double] = zip(expectedWithoutBias,bias).map { $0+$1 }
    #expect(actualWithBias == expectedWithBias)
    let norm = try VectorNorm.l2(zip(candidate.values,weight.values).map(-))
    #expect(abs(norm-edit.expectedFrobeniusNorm)<1e-12 && norm == 1)
    #expect(try edit.deltaOutput(for:[0,0,2]) == [0,0])
}
@Test func additiveControlsAreSeededOrthogonalAndHaveEqualAnalyticalNorm() throws {
    let edit = try AdditiveRankOne(meanInput:[2,-1],meanOutputNorm:3,direction:[1,2,3,4],strength:-0.2)
    for seed: UInt64 in [1,2,3] {
        let control = try edit.orthogonalControl(seed:seed)
        #expect(abs(try Numerics.dot(control.outputDirection,edit.outputDirection))<1e-12)
        #expect(control.expectedFrobeniusNorm == edit.expectedFrobeniusNorm)
        #expect(try control == edit.orthogonalControl(seed:seed))
    }
    let zero = try edit.replacingStrength(0), w = try Matrix(rows:4,columns:2,values:[-0.0,1,2,3,4,5,6,7])
    #expect(try zero.applying(to:w).values.map(\.bitPattern) == w.values.map(\.bitPattern))
    #expect(throws: KodaError.self) { try AdditiveRankOne(meanInput:[0,0],meanOutputNorm:1,direction:[1,0],strength:1) }
    #expect(throws: KodaError.self) { try AdditiveRankOne(meanInput:[1],meanOutputNorm:0,direction:[1],strength:1) }
    #expect(throws: KodaError.self) { try AdditiveRankOne(meanInput:[1],meanOutputNorm:1,direction:[1],strength:1).orthogonalControl(seed:1) }
    #expect(throws: KodaError.self) { try AdditiveRankOne(meanInput:[1],meanOutputNorm:1,direction:[1],strength:.infinity) }
    #expect(try JSONDecoder().decode(AdditiveRankOne.self,from:JSONArtifact.encode(edit)) == edit)
}
