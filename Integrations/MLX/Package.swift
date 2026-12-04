// swift-tools-version: 6.3
import PackageDescription
let package = Package(
    name: "KodaMLXIntegration",
    platforms: [.macOS(.v14)],
    products: [.library(name: "KodaMLX", targets: ["KodaMLX"]), .executable(name: "koda-mlx", targets: ["KodaMLXCLI"])],
    dependencies: [
        .package(name: "Koda", path: "../.."),
        .package(url: "https://github.com/ml-explore/mlx-swift", exact: "0.33.0"),
        .package(url: "https://github.com/ml-explore/mlx-swift-lm", revision: "4ab267996c83a1ae60789850cddfe646043cc36d", traits: []),
        .package(url: "https://github.com/huggingface/swift-transformers", revision: "bd29696aa427a913812c7ef5cb03874633b04bfa"),
    ],
    targets: [
        .target(name: "KodaMLX", dependencies: [.product(name:"Koda",package:"Koda"), .product(name:"MLX",package:"mlx-swift"), .product(name:"MLXNN",package:"mlx-swift"), .product(name:"MLXLLM",package:"mlx-swift-lm"), .product(name:"MLXLMCommon",package:"mlx-swift-lm"), .product(name:"Tokenizers",package:"swift-transformers")]),
        .executableTarget(name: "KodaMLXCLI", dependencies: ["KodaMLX"]),
        .testTarget(name: "KodaMLXTests", dependencies: ["KodaMLX"], resources: [.process("Fixtures")]),
    ]
)
