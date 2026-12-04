// swift-tools-version: 6.4
import PackageDescription
let frameworks = "/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/Library/Frameworks"
let package = Package(
    name: "AppleEvaluationsPublicProbe",
    platforms: [.macOS("27.0")],
    targets: [
        .testTarget(name: "MatchedTests",
            swiftSettings: [.unsafeFlags(["-F", frameworks])],
            linkerSettings: [.unsafeFlags(["-F", frameworks, "-Xlinker", "-rpath", "-Xlinker", "/Applications/Xcode.app/Contents", "-Xlinker", "-rpath", "-Xlinker", frameworks])])
    ]
)
