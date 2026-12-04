// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "Koda",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "Koda", targets: ["Koda"]),
        .library(name: "KodaCore", targets: ["KodaCore"]),
        .library(name: "KodaEvaluation", targets: ["KodaEvaluation"]),
        .library(name: "KodaTracing", targets: ["KodaTracing"]),
        .library(name: "KodaAnalysis", targets: ["KodaAnalysis"]),
        .library(name: "KodaFeatures", targets: ["KodaFeatures"]),
        .library(name: "KodaJSpace", targets: ["KodaJSpace"]),
        .library(name: "KodaPruning", targets: ["KodaPruning"]),
        .executable(name: "koda", targets: ["KodaCLI"]),
        .executable(name: "koda-explorer", targets: ["KodaExplorer"]),
    ],
    targets: [
        .target(name: "KodaCore"),
        .target(name: "KodaTracing", dependencies: ["KodaCore"]),
        .target(name: "KodaAnalysis", dependencies: ["KodaCore", "KodaNumerics", "KodaTracing", "KodaEvaluation"]),
        .target(name: "KodaNumerics", dependencies: ["KodaCore"]),
        .target(name: "KodaFeatures", dependencies: ["KodaCore", "KodaNumerics", "KodaTracing"]),
        .target(name: "KodaJSpace", dependencies: ["KodaCore", "KodaNumerics"]),
        .target(name: "KodaPruning", dependencies: ["KodaCore", "KodaNumerics", "KodaSerialization"]),
        .target(name: "KodaEvaluation", dependencies: ["KodaCore", "KodaNumerics"]),
        .target(name: "KodaSerialization", dependencies: ["KodaCore"]),
        .target(name: "KodaOptimization", dependencies: ["KodaCore", "KodaNumerics"]),
        .target(name: "KodaExperiment", dependencies: ["KodaCore", "KodaNumerics", "KodaOptimization", "KodaEvaluation"]),
        .target(name: "Koda", dependencies: ["KodaCore", "KodaNumerics", "KodaOptimization", "KodaExperiment", "KodaSerialization", "KodaEvaluation", "KodaTracing", "KodaAnalysis", "KodaFeatures", "KodaJSpace", "KodaPruning"]),
        .executableTarget(name: "KodaCLI", dependencies: ["Koda"]),
        .executableTarget(name: "KodaExplorer", dependencies: ["KodaFeatures", "KodaJSpace", "KodaCore"]),
        .testTarget(name: "KodaFeaturesTests", dependencies: ["KodaFeatures", "KodaCore", "KodaTracing"]),
        .testTarget(name: "KodaTests", dependencies: ["Koda"]),
        .testTarget(name: "KodaEvaluationTests", dependencies: ["KodaEvaluation", "KodaCore", "KodaNumerics"]),
        .testTarget(name: "KodaTracingTests", dependencies: ["KodaTracing", "KodaCore"]),
        .testTarget(name: "KodaAnalysisTests", dependencies: ["KodaAnalysis", "KodaCore", "KodaTracing", "KodaEvaluation"]),
    ]
)
