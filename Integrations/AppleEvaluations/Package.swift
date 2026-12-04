// swift-tools-version: 6.4
import PackageDescription
import Foundation
let developer = ProcessInfo.processInfo.environment["DEVELOPER_DIR"] ?? "/Applications/Xcode.app/Contents/Developer"
let frameworks = developer + "/Platforms/MacOSX.platform/Developer/Library/Frameworks"
let contents = URL(fileURLWithPath:developer).deletingLastPathComponent().path
let flags: [SwiftSetting] = [.unsafeFlags(["-F",frameworks])]
let links: [LinkerSetting] = [.unsafeFlags(["-F",frameworks,"-Xlinker","-rpath","-Xlinker",contents,"-Xlinker","-rpath","-Xlinker",frameworks])]
let package = Package(name:"KodaAppleEvaluationsComparison",platforms:[.macOS("27.0")],products:[.executable(name:"koda-apple-compare",targets:["KodaAppleComparison"])],dependencies:[.package(name:"Koda",path:"../..")],targets:[
    .executableTarget(name:"KodaAppleComparison",dependencies:[.product(name:"KodaEvaluation",package:"Koda"),.product(name:"KodaCore",package:"Koda")],swiftSettings:flags,linkerSettings:links),
    .testTarget(name:"KodaAppleComparisonTests",dependencies:["KodaAppleComparison"],swiftSettings:flags,linkerSettings:links)
])
