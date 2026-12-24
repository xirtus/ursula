// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "UrsulaGlass",
    platforms: [
        .macOS(.v14)
    ],
    products: [
        .executable(name: "UrsulaGlass", targets: ["UrsulaGlass"])
    ],
    targets: [
        .executableTarget(
            name: "UrsulaGlass",
            path: "Sources/UrsulaGlass",
            linkerSettings: [
                .linkedFramework("AppKit"),
                .linkedFramework("AVFoundation"),
                .linkedFramework("SwiftUI"),
                .linkedFramework("UniformTypeIdentifiers")
            ]
        )
    ]
)
