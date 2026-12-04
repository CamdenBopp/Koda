import Foundation
import KodaMLX
import Koda

@main struct NativeCLI {
    static func main() async {
        let cancellation = CommandLineCancellation()
        let task = Task { try Task.checkCancellation(); return try await execute() }
        cancellation.onSignal { task.cancel() }
        var code: Int32
        do { code = try await task.value }
        catch is CancellationError { FileHandle.standardError.write(Data("koda-mlx: cancelled\n".utf8)); code = 130 }
        catch let failure as NativeTraceFailure {
            FileHandle.standardError.write(Data("koda-mlx: \(failure)\n".utf8))
            code = failure.diagnostic.outcome == .cancelled ? 130 : 1
        }
        catch let failure as LinearTraceFailure {
            FileHandle.standardError.write(Data("koda-mlx: \(failure)\n".utf8))
            code = failure.trace.outcome == .cancelled ? 130 : 1
        }
        catch let error as ArtifactPolicyRejection { FileHandle.standardError.write(Data("koda-mlx: \(error)\n".utf8)); code = 2 }
        catch { FileHandle.standardError.write(Data("koda-mlx: \(error)\n".utf8)); code = 1 }
        if let signal = cancellation.receivedSignal { code = 128+signal }
        cancellation.close(); exit(code)
    }
    static func execute() async throws -> Int32 {
        var args = Array(CommandLine.arguments.dropFirst())
        if args == ["--version"] { print("Koda MLX \(KodaRelease.version)"); return 0 }
        guard !args.isEmpty && args[0] != "--help" else {
            print("""
            Usage:
              koda-mlx --version
              koda-mlx additive-experiment --model DIRECTORY --config FILE --output DIRECTORY
              koda-mlx check-additive-artifacts --run DIRECTORY
              koda-mlx probe-jspace --model DIRECTORY --model-id ID --prompt TEXT --layers 0,14
                                   --skip-first 16 --output FILE
              koda-mlx fit-jspace --model DIRECTORY --model-id ID --config FILE --output DIRECTORY
              koda-mlx check-jspace-artifacts --run DIRECTORY
              koda-mlx benchmark-jspace --model DIRECTORY --runs DIRECTORY,DIRECTORY --config FILE --output DIRECTORY
              koda-mlx check-jspace-benchmark --run DIRECTORY
              koda-mlx verify-jspace-benchmark --model DIRECTORY --run DIRECTORY
              koda-mlx verify-jspace --model DIRECTORY --run DIRECTORY --output FILE
              koda-mlx read-jspace --model DIRECTORY --lens FILE --prompt TEXT --output FILE
                                  [--positions -6,-5,-4,-3,-2,-1] [--top-k 8]
              koda-mlx capture-features --model DIRECTORY --model-id ID --source-id ID
                                        --quantity residual.post-attention --layer N --prompt TEXT
                                        --features 0,1,2 --output DIRECTORY [--dictionary FILE]
              koda-mlx init-config --output FILE
              koda-mlx inspect --model DIRECTORY
              koda-mlx evaluate --model DIRECTORY --config FILE --output FILE
              koda-mlx evaluate-suite --model DIRECTORY --suite FILE --output FILE
              koda-mlx causal-sweep --model DIRECTORY --config FILE --output DIRECTORY
              koda-mlx check-causal-artifacts --run DIRECTORY
              koda-mlx compare-reductions --actual FILE --reference FILE --output FILE
              koda-mlx evaluate-multiple-choice --model DIRECTORY --benchmark FILE --output FILE
              koda-mlx benchmark --model DIRECTORY --suite FILE --output DIRECTORY [--repetitions 3]
                                 [--scorer mlxBatchedFloat32|mlxFloat32|referenceDouble]
              koda-mlx quantize --model DIRECTORY --output DIRECTORY [--bits 4] [--group-size 64]
              koda-mlx capture-invocation --model DIRECTORY --site PATH --invocation N --prompt TEXT
                                          --output DIRECTORY [--positions all|0,1,2]
              koda-mlx patch-invocation --model DIRECTORY --snapshot FILE --site PATH --invocation N
                                        --prompt TEXT --continuation TEXT --alignment 0:0 --output FILE
              koda-mlx capture-semantic --model DIRECTORY --quantity QUANTITY --layer N --prompt TEXT
                                        --output FILE [--positions all|0,1,2]
              koda-mlx capture --model DIRECTORY --site MODULE_PATH --prompt TEXT --output DIRECTORY
                               [--positions all|0,1,2]
              koda-mlx trace --model DIRECTORY --sites PATH,PATH --prompt TEXT --output FILE
                            [--max-events 4096] [--max-event-bytes 4194304] [--diagnostic-output FILE]
              koda-mlx patch-activation --model DIRECTORY --snapshot FILE --prompt TEXT
                                       --continuation TEXT --alignment 0:0,1:1 --output FILE
              koda-mlx experiment --model DIRECTORY --projection MODULE_PATH --output DIRECTORY
                                  [--config FILE] [--trials 12] [--seed 42]
              koda-mlx verify --model DIRECTORY --run DIRECTORY --output FILE
              koda-mlx materialize --model DIRECTORY --run DIRECTORY --output DIRECTORY [--license FILE]
            Exit codes: 0 accepted/success; 1 invalid input or verification mismatch; 2 policy rejected.
            Experiments preserve reports and candidate patches even when policy rejects them.
            """)
            return 0
        }
        let command = args.removeFirst()
        let allowed: Set<String>
        switch command {
        case "additive-experiment": allowed = ["--model","--config","--output"]
        case "check-additive-artifacts": allowed = ["--run"]
        case "probe-jspace": allowed = ["--model","--model-id","--prompt","--layers","--skip-first","--output"]
        case "fit-jspace": allowed = ["--model","--model-id","--config","--output"]
        case "check-jspace-artifacts": allowed = ["--run"]
        case "benchmark-jspace": allowed = ["--model","--runs","--config","--output"]
        case "check-jspace-benchmark": allowed = ["--run"]
        case "verify-jspace-benchmark": allowed = ["--model","--run"]
        case "verify-jspace": allowed = ["--model","--run","--output"]
        case "read-jspace": allowed = ["--model","--lens","--prompt","--positions","--top-k","--output"]
        case "capture-features": allowed = ["--model","--model-id","--source-id","--quantity","--layer","--prompt","--features","--dictionary","--output"]
        case "init-config": allowed = ["--output"]
        case "inspect": allowed = ["--model"]
        case "evaluate": allowed = ["--model","--config","--output"]
        case "benchmark": allowed = ["--model","--suite","--output","--repetitions","--scorer"]
        case "evaluate-suite": allowed = ["--model","--suite","--output","--scorer"]
        case "compare-reductions": allowed = ["--actual","--reference","--output"]
        case "check-causal-artifacts": allowed = ["--run"]
        case "causal-sweep": allowed = ["--model","--config","--output"]
        case "evaluate-multiple-choice": allowed = ["--model","--benchmark","--output"]
        case "capture": allowed = ["--model","--site","--prompt","--output","--positions"]
        case "capture-invocation": allowed = ["--model","--site","--invocation","--prompt","--output","--positions"]
        case "patch-invocation": allowed = ["--model","--snapshot","--site","--invocation","--prompt","--continuation","--alignment","--output"]
        case "capture-semantic": allowed = ["--model","--quantity","--layer","--prompt","--positions","--output"]
        case "quantize": allowed = ["--model","--output","--bits","--group-size","--license"]
        case "trace": allowed = ["--model","--sites","--prompt","--output","--max-events","--max-event-bytes","--diagnostic-output"]
        case "patch-activation": allowed = ["--model","--snapshot","--prompt","--continuation","--alignment","--output"]
        case "experiment": allowed = ["--model","--projection","--output","--config","--trials","--seed"]
        case "verify": allowed = ["--model","--run","--output"]
        case "materialize": allowed = ["--model","--run","--output","--license"]
        default: throw KodaError.invalid("Unknown command; use --help")
        }
        var options = [String:String]()
        while !args.isEmpty {
            let key = args.removeFirst()
            try require(allowed.contains(key) && !args.isEmpty && options[key] == nil, "Invalid/duplicate option for \(command): \(key)")
            options[key] = args.removeFirst()
        }
        func required(_ key: String) throws -> String {
            guard let value = options[key], !value.isEmpty else { throw KodaError.invalid("\(key) is required") }
            return value
        }
        func url(_ value: String) -> URL { URL(fileURLWithPath:(value as NSString).expandingTildeInPath) }
        func destination() throws -> URL {
            let result = url(try required("--output"))
            try require(!FileManager.default.fileExists(atPath:result.path), "Output already exists")
            return result
        }
        func writeNew<T: Encodable>(_ value: T, to output: URL) throws {
            try JSONArtifact.writeNew(value,to:output)
        }
        func show(_ decision: AcceptanceDecision) {
            print("Saved patch policy: \(decision.status)")
            for check in decision.checks where !check.passed {
                print("  \(check.name): \(check.observed) exceeds \(check.maximumAllowed)")
            }
        }
        switch command {
        case "benchmark-jspace":
            let config = try JSpaceBenchmarkConfiguration.load(from:url(required("--config"))), output = try destination()
            let runs = try required("--runs").split(separator:",",omittingEmptySubsequences:false).map { value -> URL in try require(!value.isEmpty,"Empty benchmark run path"); return url(String(value)) }
            let result = try await NativeExperiment.benchmarkJSpace(directory:url(required("--model")),runs:runs,configuration:config,output:output)
            print("Saved J-space agreement benchmark: \(result.captures.count) captures; no fit selected")
            for summary in result.summaries { for layer in summary.layers { print("Source \(summary.source), layer \(layer.layer): Jacobian hit@10 \(layer.jacobian.hitAt10), ordinary \(layer.ordinary.hitAt10); median complete readout seconds \(summary.medianReadoutSeconds)") } }; return 0
        case "check-jspace-benchmark":
            let report = try NativeJSpaceBenchmark.load(from:url(required("--run")))
            print("J-space benchmark consistency: \(report.captures.count) captures, exact repeats and recomputed aggregates; inference not rerun"); return 0
        case "verify-jspace-benchmark":
            let count = try await NativeExperiment.verifyJSpaceBenchmark(directory:url(required("--model")),run:url(required("--run")))
            print("Fresh J-space benchmark verification: \(count) exact source/prompt readouts; original fits not repeated"); return 0
        case "verify-jspace":
            let output = try destination(), result = try await NativeExperiment.verifyJSpace(directory:url(required("--model")),run:url(required("--run")))
            try writeNew(result,to:output); print("Fresh J-space verification: \(result.exactReadoutCount) exact readouts; matrix directional error \(result.maximumOperatorProbeError)"); return 0
        case "fit-jspace":
            let config = try JSpaceConfiguration.load(from:url(required("--config"))), output = try destination()
            let result = try await NativeExperiment.fitJSpace(directory:url(required("--model")),modelID:required("--model-id"),configuration:config,output:output)
            print("Fitted J-space lens: \(output.path); \(result.configuration.sourceLayers.count) layers, \(result.configuration.calibration.count) prompts"); return 0
        case "check-jspace-artifacts":
            let result = try NativeJSpaceRun.load(from:url(required("--run")))
            print("J-space artifact consistency: \(result.configuration.calibration.count) complete prompt matrices, equal-prompt mean and readout census; inference not rerun"); return 0
        case "read-jspace":
            let lens = try JSpaceLens.load(from:url(required("--lens")))
            let positions = try options["--positions"].map { text in try text.split(separator:",",omittingEmptySubsequences:false).map { token in guard let n = Int(token) else { throw KodaError.invalid("Invalid J-space position") }; return n } }
            guard let topK = Int(options["--top-k"] ?? "8") else { throw KodaError.invalid("Invalid J-space top K") }
            let result = try await NativeExperiment.readJSpace(directory:url(required("--model")),lens:lens,prompt:JSpacePrompt(id:"inspection",text:required("--prompt"),positions:positions),topK:topK)
            try result.writeNew(to:destination()); print("J-space readout: \(result.positions.count) positions, \(result.cells.count) cells"); return 0
        case "probe-jspace":
            let layers = try required("--layers").split(separator:",",omittingEmptySubsequences:false).map { value in guard let n = Int(value) else { throw KodaError.invalid("Invalid J-space layer") }; return n }
            guard let skip = Int(options["--skip-first"] ?? "16") else { throw KodaError.invalid("Invalid J-space skip count") }
            let result = try await NativeExperiment.probeJSpace(directory:url(required("--model")),modelID:required("--model-id"),prompt:required("--prompt"),sources:layers,skipFirst:skip)
            try writeNew(result,to:destination()); print("J-space derivative/decoder probe: \(result.passed ? "passed":"failed")"); return result.passed ? 0:2
        case "capture-features":
            guard let layer = Int(try required("--layer")), let quantity = SemanticQuantity(rawValue:try required("--quantity")) else { throw KodaError.invalid("Invalid residual quantity/layer") }
            let indices = try required("--features").split(separator:",",omittingEmptySubsequences:false).map { value in guard let index = Int(value) else { throw KodaError.invalid("Invalid feature coordinate") }; return index }
            let dictionary = try options["--dictionary"].map { try SparseDictionary.load(from:url($0)) }, output = try destination()
            let catalog = try await NativeExperiment.captureFeatures(directory:url(required("--model")),modelID:required("--model-id"),sourceID:required("--source-id"),quantity:quantity,layer:layer,prompt:required("--prompt"),indices:indices,dictionary:dictionary,output:output)
            print("Observed \(catalog.features.count) features; open \(output.appendingPathComponent("bundle").path) in koda-explorer. No semantic labels inferred.")
            return 0
        case "additive-experiment":
            let configuration = try AdditiveExperimentConfiguration.load(from:url(required("--config"))), output = try destination()
            let report = try await NativeExperiment.additiveExperiment(directory:url(required("--model")),configuration:configuration,output:output)
            print("Additive experiment: \(output.path); \(report.arms.count) arms, \(report.calibrations.count) writers; \(report.status)")
            return report.status == "verified-experimental-patches" ? 0:2
        case "check-additive-artifacts":
            let report = try NativeAdditiveExperiment.load(from:url(required("--run")))
            print("Additive artifact consistency: \(report.arms.count) complete paired ledgers and patch hashes; inference was not replayed")
            return 0
        case "init-config":
            try writeNew(ExperimentConfiguration.smoke,to:destination())
            return 0
        case "inspect":
            for path in try await NativeExperiment.inspect(directory:url(required("--model"))) { print(path) }
            return 0
        case "evaluate":
            let directory = url(try required("--model")), file = url(try required("--config")), output = try destination()
            let config = try ExperimentConfiguration.load(JSONArtifact.readData(from:file,maximumBytes:8*1024*1024))
            let result = try await NativeExperiment.evaluate(directory:directory,configuration:config)
            try Task.checkCancellation()
            try writeNew(result,to:output)
            print("Evaluation: \(output.path); scoring: \(config.resolvedScoringMode.rawValue)")
            return 0
        case "capture":
            let directory = url(try required("--model")), site = try required("--site"), prompt = try required("--prompt"), output = try destination()
            let positions: [Int]?
            if let text = options["--positions"], text != "all" {
                positions = try text.split(separator:",",omittingEmptySubsequences:false).map {
                    guard let value = Int($0) else { throw KodaError.invalid("Invalid capture position") }
                    return value
                }
            } else { positions = nil }
            let result = try await NativeExperiment.capture(directory:directory,sitePath:site,prompt:prompt,positions:positions)
            let manager = FileManager.default
            try manager.createDirectory(at:output.deletingLastPathComponent(),withIntermediateDirectories:true)
            let stage = try StagingDirectory(destination:output,kind:"activation-capture")
            defer { stage.cleanup() }; let staging = stage.url
            try JSONArtifact.write(result.snapshot,to:staging.appendingPathComponent("snapshot.json"))
            try JSONArtifact.write(result.report,to:staging.appendingPathComponent("report.json"))
            try Task.checkCancellation()
            try stage.publish()
            print("Snapshot: \(output.appendingPathComponent("snapshot.json").path); \(result.snapshot.positions.count) positions, \(result.snapshot.valueBytes) Float32 bytes")
            return 0
        case "capture-invocation":
            let directory = url(try required("--model")), output = try destination()
            guard let invocation = Int(try required("--invocation")) else { throw KodaError.invalid("Invalid invocation number") }
            let positions: [Int]?
            if let text = options["--positions"], text != "all" {
                positions = try text.split(separator:",",omittingEmptySubsequences:false).map { item in
                    guard let value = Int(item) else { throw KodaError.invalid("Invalid invocation position") }; return value
                }
            } else { positions = nil }
            let result = try await NativeExperiment.captureInvocation(directory:directory,selection:InvocationSelection(path:required("--site"),invocation:invocation),prompt:required("--prompt"),positions:positions)
            let stage = try StagingDirectory(destination:output,kind:"invocation-capture"); defer { stage.cleanup() }
            try JSONArtifact.write(result.snapshot,to:stage.url.appendingPathComponent("snapshot.json"))
            try JSONArtifact.write(result.report,to:stage.url.appendingPathComponent("trace.json"))
            try JSONArtifact.write(["snapshotSHA256":result.snapshotSHA256],to:stage.url.appendingPathComponent("manifest.json"))
            try stage.publish(); print("Invocation snapshot: \(output.path); call \(invocation)"); return 0
        case "capture-semantic":
            let directory = url(try required("--model")), output = try destination()
            guard let quantity = SemanticQuantity(rawValue:try required("--quantity")), let layer = Int(try required("--layer")) else { throw KodaError.invalid("Invalid semantic quantity/layer") }
            let positions: [Int]?
            if let text = options["--positions"], text != "all" {
                positions = try text.split(separator:",",omittingEmptySubsequences:false).map { item in
                    guard let value = Int(item) else { throw KodaError.invalid("Invalid semantic position") }; return value
                }
            } else { positions = nil }
            let report = try await NativeExperiment.captureSemantic(directory:directory,quantity:quantity,layer:layer,prompt:required("--prompt"),positions:positions)
            try report.writeNew(to:output)
            print("Semantic snapshot: \(output.path); \(quantity.rawValue), shape \(report.snapshot.originalShape); all-position parity \(report.wrapperParity.maximumError)"); return 0
        case "quantize":
            let directory = url(try required("--model")), output = try destination()
            guard let bits = Int(options["--bits"] ?? "4"), let group = Int(options["--group-size"] ?? "64") else { throw KodaError.invalid("Invalid quantization parameters") }
            let result = try await NativeExperiment.quantizeCheckpoint(directory:directory,output:output,bits:bits,groupSize:group,licenseFile:options["--license"].map(url))
            print("Complete MLX checkpoint: \(output.path); \(result.quantizedModulePaths.count) quantized matrices, \(result.tensorCount) tensors, reload error \(result.reloadMaximumLogitError)"); return 0
        case "patch-invocation":
            let directory = url(try required("--model")), output = try destination()
            guard let invocation = Int(try required("--invocation")) else { throw KodaError.invalid("Invalid invocation number") }
            let alignment = try required("--alignment").split(separator:",",omittingEmptySubsequences:false).map { item in
                let pair = item.split(separator:":",omittingEmptySubsequences:false)
                guard pair.count == 2, let a = Int(pair[0]), let b = Int(pair[1]) else { throw KodaError.invalid("Invalid invocation alignment") }
                return InvocationTokenAlignment(sourcePosition:a,targetPosition:b)
            }
            let snapshot = try InvocationSnapshot.load(from:url(required("--snapshot")))
            let report = try await NativeExperiment.patchInvocation(directory:directory,snapshot:snapshot,selection:InvocationSelection(path:required("--site"),invocation:invocation),target:EvaluationCase(id:"target",prefix:required("--prompt"),continuation:required("--continuation")),alignment:alignment)
            try report.writeNew(to:output)
            print("Invocation effect: NLL \(report.result.baselineNLL) -> \(report.result.candidateNLL); all-position restoration \(report.restorationParity.maximumError)"); return 0
        case "trace":
            let directory = url(try required("--model")), output = try destination(), prompt = try required("--prompt")
            let diagnosticURL = options["--diagnostic-output"].map(url) ?? output.appendingPathExtension("failure.json")
            try require(output.standardizedFileURL != diagnosticURL.standardizedFileURL && !FileManager.default.fileExists(atPath:diagnosticURL.path),"Trace diagnostic destination exists or aliases completed output")
            let paths = try required("--sites").split(separator:",",omittingEmptySubsequences:false).map(String.init)
            guard let count = Int(options["--max-events"] ?? "4096"), let bytes = Int(options["--max-event-bytes"] ?? "4194304") else { throw KodaError.invalid("Invalid trace event/byte limits") }
            let limits = TraceLimits(maximumEvents:count,maximumEventBytes:bytes); try limits.validate()
            let report: NativeTraceReport
            do { report = try await NativeExperiment.trace(directory:directory,sitePaths:paths,prompt:prompt,limits:limits) }
            catch let failure as NativeTraceFailure {
                // A cancelled inference task hands immutable CPU diagnostics to a
                // separate owner; it never publishes a completed trace or edits.
                do {
                    try await Task.detached { try failure.diagnostic.writeNew(to:diagnosticURL) }.value
                    FileHandle.standardError.write(Data("Partial trace diagnostic: \(diagnosticURL.path)\n".utf8))
                } catch { FileHandle.standardError.write(Data("Unable to save partial trace diagnostic: \(error)\n".utf8)) }
                throw failure
            }
            try report.writeNew(to:output)
            print("Metadata trace: \(output.path); \(report.trace.events.count) calls, \(report.trace.modules.count) module instances")
            print("Coverage: \(report.trace.coverage.boundary); replay: \(report.replayAvailability)")
            print("Wrapper/restoration max logit error: \(report.wrapperMaxLogitError) / \(report.restorationMaxLogitError)")
            return 0
        case "evaluate-multiple-choice":
            let benchmark = try MultipleChoiceBenchmark.load(from:url(required("--benchmark")))
            let output = try destination()
            let result = try await NativeExperiment.evaluateMultipleChoice(directory:url(required("--model")),benchmark:benchmark)
            try result.writeNew(to:output)
            for summary in result.summaries { print("\(summary.split): \(summary.correct)/\(summary.count), accuracy \(summary.accuracy), Wilson95 [\(summary.accuracyInterval.lower), \(summary.accuracyInterval.upper)]") }
            return 0
        case "compare-reductions":
            let output = try destination()
            let comparison = try NativeExperiment.compareReductions(actual:url(required("--actual")),reference:url(required("--reference")))
            try JSONArtifact.writeNew(comparison,to:output)
            print("Reduction oracle: \(comparison.tokenCount) tokens, max NLL difference \(comparison.maximumNLLDifference); token IDs/predictions identical")
            return 0
        case "check-causal-artifacts":
            let report = try NativeCausalSweep.load(from:url(required("--run")))
            print("Causal artifact consistency: \(report.records.count) records, \(report.files.count) verified source payloads; inference was not replayed")
            return 0
        case "causal-sweep":
            let configuration = try CausalSweepConfiguration.load(from:url(required("--config")))
            let output = try destination()
            let report = try await NativeExperiment.causalSweep(directory:url(required("--model")),configuration:configuration,output:output)
            print("Causal sweep: \(output.path); selected \(report.selectedSiteID ?? "none"); audit NLL gain \(report.auditMeanNLLGain.map(String.init(describing:)) ?? "unavailable"); \(report.modelLoadCount) model load, \(report.forwardCount) forwards")
            return report.selectedSiteID == nil ? 2:0
        case "benchmark":
            let directory = url(try required("--model")), file = url(try required("--suite")), output = try destination()
            guard let repetitions = Int(options["--repetitions"] ?? "3") else { throw KodaError.invalid("Invalid repetition count") }
            let suite = try ContinuationSuite.load(JSONArtifact.readData(from:file,maximumBytes:8*1024*1024))
            guard let backend = NativeLikelihoodBackend(rawValue:options["--scorer"] ?? "mlxBatchedFloat32") else { throw KodaError.invalid("Unknown scorer") }
            let report = try await NativeExperiment.benchmark(directory:directory,suite:suite,output:output,repetitions:repetitions,backend:backend)
            print("Benchmark: \(output.path); \(report.measurements.count) measured runs; max repeated NLL difference \(report.maximumRepeatedNLLDifference)")
            return 0
        case "evaluate-suite":
            let directory = url(try required("--model")), file = url(try required("--suite")), output = try destination()
            let suite = try ContinuationSuite.load(JSONArtifact.readData(from:file,maximumBytes:8*1024*1024))
            guard let backend = NativeLikelihoodBackend(rawValue:options["--scorer"] ?? "mlxBatchedFloat32") else { throw KodaError.invalid("Unknown scorer") }
            let result = try await NativeExperiment.evaluate(directory:directory,suite:suite,backend:backend)
            try result.writeNew(to:output)
            print("Suite evaluation: \(output.path); errors: \(result.evaluation.hasErrors)")
            for metric in result.evaluation.summaries { print("  \(metric.definition.id): \(metric.value.map(String.init(describing:)) ?? "unavailable"); eligible: \(metric.eligibleCount)") }
            return result.evaluation.hasErrors ? 1 : 0
        case "patch-activation":
            let directory = url(try required("--model")), snapshotFile = url(try required("--snapshot")), output = try destination()
            let target = EvaluationCase(id:"target",prefix:try required("--prompt"),continuation:try required("--continuation"))
            let alignment = try required("--alignment").split(separator:",",omittingEmptySubsequences:false).map { item in
                let pair = item.split(separator:":",omittingEmptySubsequences:false)
                guard pair.count == 2, let source = Int(pair[0]), let target = Int(pair[1]) else { throw KodaError.invalid("Alignment must use source:target integer pairs") }
                return TokenAlignment(sourcePosition:source,targetPosition:target)
            }
            let result = try await NativeExperiment.patchActivation(directory:directory,snapshot:ActivationSnapshot.load(from:snapshotFile),target:target,alignment:alignment)
            try writeNew(result,to:output)
            print("Activation effect: \(output.path); NLL \(result.result.baselineNLL) -> \(result.result.candidateNLL); KL \(result.result.forwardKL)")
            print("Restoration max logit error: \(result.restorationMaxLogitError)")
            return 0
        case "experiment":
            let directory = url(try required("--model")), path = try required("--projection"), output = try destination()
            guard let trials = Int(options["--trials"] ?? "12"), let seed = UInt64(options["--seed"] ?? "42") else { throw KodaError.invalid("Invalid trial count/seed") }
            let config: ExperimentConfiguration
            if let file = options["--config"] { config = try ExperimentConfiguration.load(JSONArtifact.readData(from:url(file),maximumBytes:8*1024*1024)) }
            else { config = .smoke }
            try config.validate()
            let manager = FileManager.default
            try manager.createDirectory(at:output.deletingLastPathComponent(),withIntermediateDirectories:true)
            let stage = try StagingDirectory(destination:output,kind:"native-experiment")
            defer { stage.cleanup() }; let staging = stage.url
            struct RunIntent: Encodable {
                let schemaVersion = 1
                let modelDirectory: String
                let artifactSHA256: [String:String]
                let projection: String
                let trials: Int
                let seed: UInt64
                let configurationSHA256: String
            }
            let hashes = try NativeExperiment.artifactHashes(directory:directory)
            try JSONArtifact.write(config,to:staging.appendingPathComponent("configuration.json"))
            try JSONArtifact.write(RunIntent(modelDirectory:directory.path,artifactSHA256:hashes,projection:path,trials:trials,seed:seed,configurationSHA256:sha256(try JSONArtifact.encode(config))),to:staging.appendingPathComponent("intent.json"))
            let progressURL = staging.appendingPathComponent("trials.jsonl")
            try require(manager.createFile(atPath:progressURL.path,contents:nil),"Cannot create trial journal")
            let progress = try FileHandle(forWritingTo:progressURL)
            defer { try? progress.close() }
            let result = try await NativeExperiment.run(directory:directory,projection:path,trials:trials,seed:seed,configuration:config,exportPatchTo:staging.appendingPathComponent("parameter-edits.safetensors"),onTrial:{ trial in
                let encoder = JSONEncoder(); encoder.outputFormatting = [.sortedKeys,.withoutEscapingSlashes]
                var line = try encoder.encode(trial); line.append(10)
                try progress.write(contentsOf:line); try progress.synchronize()
                FileHandle.standardError.write(Data("Trial \(trial.id+1)/\(trials): objective \(trial.objective), validation eligible: \(trial.validationEligible)\n".utf8))
            })
            try require(result.artifactSHA256 == hashes && NativeExperiment.artifactHashes(directory:directory) == hashes,"Base model changed during experiment")
            try JSONArtifact.write(result,to:staging.appendingPathComponent("report.json"))
            try JSONArtifact.write(config,to:staging.appendingPathComponent("configuration.json"))
            guard let patch = result.patch else { throw KodaError.invalid("Export did not produce a patch") }
            try JSONArtifact.write(patch.acceptance,to:staging.appendingPathComponent("acceptance.json"))
            try Task.checkCancellation()
            try stage.publish()
            print("Report: \(output.appendingPathComponent("report.json").path)")
            print("Selected \(result.searchExecution?.rawValue ?? "runtimeProjection") strength: \(result.strength); objective: \(result.baselineObjective) -> \(result.selectedObjective)")
            print("Restoration max logit error: \(result.restorationMaxLogitError)")
            show(patch.acceptance)
            return patch.acceptance.status == "accepted" ? 0 : 2
        case "materialize":
            let directory = url(try required("--model")), run = url(try required("--run")), output = try destination()
            let license = options["--license"].map(url)
            let result = try await NativeExperiment.materialize(directory:directory,runDirectory:run,output:output,licenseFile:license)
            print("Materialized checkpoint: \(output.path)")
            print("Verified tensor count: \(result.tensorCount); reload NLL error: \(result.maximumReloadCandidateNLLError)")
            return 0
        case "verify":
            let directory = url(try required("--model")), run = url(try required("--run")), output = try destination()
            let result = try await NativeExperiment.verify(directory:directory,runDirectory:run)
            try writeNew(result,to:output)
            print("Verification: \(output.path); recorded scores match: \(result.scoresMatchRecorded)")
            show(result.acceptance)
            if !result.scoresMatchRecorded { return 1 }
            return result.acceptance.status == "accepted" ? 0 : 2
        default: throw KodaError.invalid("Unsupported command")
        }
    }
}
