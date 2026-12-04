// swift-tools-version: 6.0
import PackageDescription
let package = Package(name:"ROGUE",platforms:[.macOS(.v15)],targets:[.executableTarget(name:"ROGUE",path:"Sources",exclude:["Askpass.swift"])],swiftLanguageModes:[.v5])
