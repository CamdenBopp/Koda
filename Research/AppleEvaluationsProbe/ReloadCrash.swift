// Optional isolated reproduction: compile with the same Evaluations -F/rpath settings.
// This process is expected to abort on the observed Xcode 27.1 SDK/runtime.
import Foundation
import Evaluations
@main struct Main {
    static func main() throws {
        let url = URL(fileURLWithPath: "/tmp/koda-research/apple-evaluations/clean.json")
        let reloaded = try EvaluationResult(jsonData: Data(contentsOf:url))
        print(reloaded.aggregateValue(.mean(of:Metric("exactMatch"))))
    }
}
