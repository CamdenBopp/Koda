import Foundation
import Koda

@main struct KodaCLI {
    static func main() async {
        let cancellation = CommandLineCancellation()
        let task = Task { try Task.checkCancellation(); try run() }
        cancellation.onSignal { task.cancel() }
        var code: Int32 = 0
        do { try await task.value }
        catch is CancellationError { FileHandle.standardError.write(Data("koda: cancelled\n".utf8)); code = 130 }
        catch { FileHandle.standardError.write(Data("koda: \(error)\n".utf8)); code = 1 }
        if let signal = cancellation.receivedSignal { code = 128+signal }
        cancellation.close(); exit(code)
    }
    static func run() throws {
        var args = Array(CommandLine.arguments.dropFirst())
        if args == ["--version"] { print("Koda \(KodaRelease.version)"); return }
        guard !args.isEmpty && args[0] != "--help" && args[0] != "help" else {
            print("""
            Koda — model editing experiments
            Usage: koda reference --output DIRECTORY [--seed 42] [--trials 24]
                   koda --version
                   koda inspect-weights --file FILE [--tensor NAME]
                   koda staging --parent DIRECTORY
                   koda recover-staging --parent DIRECTORY --id STAGING_IDENTIFIER --output DIRECTORY
                   koda feature-demo --output DIRECTORY
                   koda feature-search --catalog FILE --query TEXT [--model ID] [--source ID] [--collection ID]
                   koda feature-collect --catalog FILE --query TEXT --name NAME --output FILE [--note TEXT]
                   koda check-feature-bundle --run DIRECTORY
                   koda pruning-demo --output DIRECTORY
                   koda check-pruning-demo --run DIRECTORY
                   koda prune-experts --weights FILE --config FILE --observations FILE --output DIRECTORY
                   koda check-expert-pruning --weights FILE --run DIRECTORY
                   koda heal-adapter --config FILE --samples FILE --output DIRECTORY
                   koda check-adapter-healing --run DIRECTORY
            The reference command runs an untrained synthetic causal transformer fixture.
            Feature commands browse local observations without executing a model.
            """)
            return
        }
        let command = args.removeFirst()
        let allowed: Set<String>
        switch command {
        case "reference": allowed = ["--output","--seed","--trials"]
        case "inspect-weights": allowed = ["--file","--tensor"]
        case "staging": allowed = ["--parent"]
        case "recover-staging": allowed = ["--parent","--id","--output"]
        case "feature-demo": allowed = ["--output"]
        case "feature-search": allowed = ["--catalog","--query","--model","--source","--collection"]
        case "feature-collect": allowed = ["--catalog","--query","--name","--output","--note"]
        case "check-feature-bundle": allowed = ["--run"]
        case "pruning-demo": allowed = ["--output"]
        case "check-pruning-demo", "check-adapter-healing": allowed = ["--run"]
        case "prune-experts": allowed = ["--weights","--config","--observations","--output"]
        case "check-expert-pruning": allowed = ["--weights","--run"]
        case "heal-adapter": allowed = ["--config","--samples","--output"]
        default: throw KodaError.invalid("Unknown command; use --help")
        }
        var options: [String:String] = [:]
        while !args.isEmpty {
            let key = args.removeFirst()
            try require(allowed.contains(key) && !args.isEmpty && options[key] == nil, "Invalid/duplicate option: \(key)")
            options[key] = args.removeFirst()
        }
        if ["pruning-demo","check-pruning-demo","prune-experts","check-expert-pruning","heal-adapter","check-adapter-healing"].contains(command) {
            func required(_ key: String) throws -> URL {
                guard let value = options[key], !value.isEmpty else { throw KodaError.invalid("\(key) is required") }
                return URL(fileURLWithPath:(value as NSString).expandingTildeInPath)
            }
            switch command {
            case "pruning-demo":
                let result = try PruningReference.run(output:required("--output"))
                print("Untrained vector MoE: experts \(result.teacherExpertCount) → \(result.studentExpertCount); held-out teacher pin \(result.unhealedEvaluationPin) → \(result.healedEvaluationPin)")
            case "check-pruning-demo":
                _ = try PruningReference.verify(run:required("--run")); print("Pruning fixture: expert selection, training and held-out forward replay exact")
            case "prune-experts":
                let config = try ExpertPruningConfiguration.load(from:required("--config"))
                let observations = try JSONDecoder().decode([ExpertObservation].self,from:JSONArtifact.readData(from:required("--observations"),maximumBytes:16*1024*1024))
                let result = try ExpertTensorPruner.run(weights:required("--weights"),configuration:config,observations:observations,output:required("--output"))
                print("Experimental expert weights: kept original IDs \(result.selection.retainedIDs); payload \(result.sourceWeightBytes) → \(result.outputWeightBytes) bytes. Model configuration and quality acceptance remain separate.")
            case "check-expert-pruning":
                _ = try ExpertTensorPruner.verify(weights:required("--weights"),run:required("--run")); print("Expert tensor replay exact against source bytes; inference not executed")
            case "heal-adapter":
                let config = try AdapterHealingConfiguration.load(from:required("--config"))
                let samples = try JSONDecoder().decode([HealingSample].self,from:JSONArtifact.readData(from:required("--samples"),maximumBytes:16*1024*1024))
                let result = try AdapterHealing.run(configuration:config,samples:samples,output:required("--output"))
                print("Teacher-guided adapter: training loss \(result.fit.losses.first!) → \(result.fit.losses.last!); \(result.fit.settings.steps) fixed updates")
            default:
                _ = try AdapterHealing.verify(run:required("--run")); print("Adapter initialization, training, factors and loss history replay exact")
            }
            print(shearsCredit); return
        }
        if command.hasPrefix("feature-") || command == "check-feature-bundle" {
            func required(_ key: String) throws -> String { guard let value = options[key], !value.isEmpty else { throw KodaError.invalid("\(key) is required") }; return value }
            func url(_ value: String) -> URL { URL(fileURLWithPath:(value as NSString).expandingTildeInPath) }
            if command == "feature-demo" {
                let output = try url(required("--output")), fixture = try FeatureFixtures.demo()
                try FeatureBundle.writeNew(catalog:fixture.catalog,snapshots:[fixture.snapshot],dictionaries:[fixture.dictionary],to:output)
                print("Synthetic feature bundle: \(output.path); \(fixture.catalog.features.count) features. No trained SAE or model inference.")
            } else if command == "check-feature-bundle" {
                let catalog = try FeatureBundle.load(from:url(required("--run")))
                print("Feature evidence replay: \(catalog.features.count) records; captured values recomputed, model inference not rerun")
            } else {
                let catalog = try FeatureCatalog.load(from:url(required("--catalog")))
                let matches = try catalog.search(options["--query"] ?? "",modelID:options["--model"],sourceID:options["--source"],collectionID:options["--collection"],limit:4096)
                if command == "feature-search" { FileHandle.standardOutput.write(try JSONArtifact.encode(matches)); print("") }
                else {
                    let collection = try FeatureCollection(name:required("--name"),notes:options["--note"] ?? "",features:matches.map(\.id))
                    let updated = try catalog.addingCollection(collection), output = try url(required("--output"))
                    try updated.writeNew(to:output); print("Saved catalog copy with collection \(collection.id): \(matches.count) features; \(output.path)")
                }
            }
            return
        }
        if command == "staging" || command == "recover-staging" {
            guard let value = options["--parent"], !value.isEmpty else { throw KodaError.invalid("--parent is required") }
            func url(_ path: String) -> URL { URL(fileURLWithPath:(path as NSString).expandingTildeInPath) }
            let parent = url(value)
            if command == "staging" {
                FileHandle.standardOutput.write(try JSONArtifact.encode(StagingRecovery.list(in:parent))); print("")
            } else {
                guard let id = options["--id"], let output = options["--output"], !output.isEmpty else { throw KodaError.invalid("--id and --output are required") }
                let metadata = try StagingRecovery.recover(in:parent,identifier:id,to:url(output))
                print("Recovered unfinished \(metadata.kind) for inspection: \(url(output).path)")
                print("Original intended destination: \(metadata.destination)")
            }
            return
        }
        if command == "inspect-weights" {
            guard let path = options["--file"] else { throw KodaError.invalid("--file is required") }
            let index = try SafetensorsFile(url:URL(fileURLWithPath:(path as NSString).expandingTildeInPath))
            struct Inspection: Encodable {
                let fileBytes: Int
                let payloadOffset: Int
                let tensorCount: Int
                let metadata: [String:String]
                let tensors: [TensorDescriptor]
                let selectedPayloadSHA256: String?
            }
            let names: [String]
            if let name = options["--tensor"] {
                try require(index.tensors[name] != nil,"Tensor not found: \(name)")
                names = [name]
            } else { names = index.tensors.keys.sorted() }
            let result = Inspection(fileBytes:index.fileByteCount,payloadOffset:index.payloadOffset,tensorCount:index.tensors.count,metadata:index.metadata,tensors:names.map { index.tensors[$0]! },selectedPayloadSHA256:try options["--tensor"].map { try index.payloadSHA256(of:$0) })
            FileHandle.standardOutput.write(try JSONArtifact.encode(result)); print("")
            return
        }
        guard let path = options["--output"], let seed = UInt64(options["--seed"] ?? "42"), let trials = Int(options["--trials"] ?? "24") else { throw KodaError.invalid("Required --output; seed/trials must be integers") }
        let output = URL(fileURLWithPath: (path as NSString).expandingTildeInPath)
        let result = try ExperimentRunner.runReference(output: output, seed: seed, trials: trials)
        print("Synthetic reference run: \(output.path)")
        print("Strength: \(result.selectedStrength); validation objective: \(result.candidateValidation.objective)")
        print("Audit NLL: \(result.finalAudit.meanNLL); KL: \(result.finalAudit.meanKL)")
        print("Baseline restored; export max logit error: \(result.exportMaxLogitError)")
        print("Peak process resident bytes: \(result.peakResidentBytes)")
    }
}
