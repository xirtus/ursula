import AVFoundation
import Darwin
import Foundation
import SwiftUI

// MARK: - Vocoder Selection

enum VocoderKind: String, CaseIterable, Identifiable, Sendable {
    case omniEcho = "VOXVOC02-OMNI-ECHO"
    case p3WavLM = "VOXVOC02-P3"
    case vocos01 = "VOXVOC01"

    var id: String { rawValue }

    var displayLabel: String {
        switch self {
        case .omniEcho: return "VOXVOC02-OMNI-ECHO · 8/8 CLEAN"
        case .p3WavLM: return "VOXVOC02-P3 WavLM"
        case .vocos01: return "VOXVOC01"
        }
    }

    var shortLabel: String {
        switch self {
        case .omniEcho: return "OMNI-ECHO"
        case .p3WavLM: return "P3 WavLM"
        case .vocos01: return "VOXVOC01"
        }
    }

    var modelRelativePath: String {
        switch self {
        case .omniEcho: return "models/ursula_vocos_v2_48k.bin"
        case .p3WavLM: return "models/ursula_vocos_p3_wavlm_48k.bin"
        case .vocos01: return "models/ursula_vocos_48k.bin"
        }
    }
}

// MARK: - Expression Sliders

struct ExpressionSliders: Sendable, Equatable {
    var breath: Double = 0.22       // 0.0 ... 1.0
    var tension: Double = 0.12      // -1.0 ... 1.0
    var chest: Double = -0.05       // -1.0 ... 1.0
    var air: Double = 0.35          // 0.0 ... 1.0
    var brightness: Double = 0.18   // -1.0 ... 1.0
    var fry: Double = 0.0           // 0.0 ... 1.0
    var mode: String = "bright"

    mutating func apply(from payload: SliderPayload) {
        if let v = payload.breath { breath = min(max(v, 0.0), 1.0) }
        if let v = payload.tension { tension = min(max(v, -1.0), 1.0) }
        if let v = payload.chestWeight ?? payload.chest { chest = min(max(v, -1.0), 1.0) }
        if let v = payload.air { air = min(max(v, 0.0), 1.0) }
        if let v = payload.brightness { brightness = min(max(v, -1.0), 1.0) }
        if let v = payload.fry { fry = min(max(v, 0.0), 1.0) }
        if let m = payload.mode, !m.isEmpty { mode = m }
    }

    /// True when the 4 extended sliders (chest, air, brightness, fry) are at their Rust defaults.
    var hasNeutralExtendedSliders: Bool {
        abs(chest) < 0.005
            && abs(air - 0.25) < 0.005
            && abs(brightness) < 0.005
            && abs(fry) < 0.005
    }
}

struct SliderPayload: Decodable, Sendable {
    let breath: Double?
    let tension: Double?
    let chestWeight: Double?
    let chest: Double?
    let air: Double?
    let brightness: Double?
    let fry: Double?
    let mode: String?

    enum CodingKeys: String, CodingKey {
        case breath
        case tension
        case chestWeight = "chest_weight"
        case chest
        case air
        case brightness
        case fry
        case mode
    }
}

// MARK: - Preset & Voice Manifests

struct PresetsFile: Decodable, Sendable {
    let presets: [UrsulaPreset]
}

struct UrsulaPreset: Decodable, Identifiable, Hashable, Sendable {
    struct RangeInfo: Decodable, Hashable, Sendable {
        let midiMin: Int
        let midiMax: Int
        let label: String

        enum CodingKeys: String, CodingKey {
            case midiMin = "midi_min"
            case midiMax = "midi_max"
            case label
        }
    }

    let id: String
    let name: String
    let category: String
    let voiceID: Int
    let voiceSlug: String
    let displayName: String
    let modelFile: String
    let range: RangeInfo?
    let tags: [String]?
    let promptEquivalent: String?
    let description: String?
    let sliders: SliderPayload

    enum CodingKeys: String, CodingKey {
        case id
        case name
        case category
        case voiceID = "voice_id"
        case voiceSlug = "voice_slug"
        case displayName = "display_name"
        case modelFile = "model_file"
        case range
        case tags
        case promptEquivalent = "prompt_equivalent"
        case description
        case sliders
    }

    static func == (lhs: UrsulaPreset, rhs: UrsulaPreset) -> Bool {
        lhs.id == rhs.id
    }

    func hash(into hasher: inout Hasher) {
        hasher.combine(id)
    }

    /// Groups the 18 curated presets into clean studio sections in the Left Rail.
    var studioGroup: String {
        switch category {
        case "pop", "double_tracked_radio_lead", "crispy_hyperpop", "bright_anime_jpop":
            return "POP & MODERN"
        case "velvet_alto", "warm_soul", "smoky_baritone", "dark_chest_bass":
            return "VELVET & SOUL"
        case "glass_soprano", "choir_silk", "opera_ring":
            return "SOPRANO & CHOIR"
        case "airy_indie", "breathy_folk", "whisper_intimate", "swedish_nordic_folk":
            return "INDIE & INTIMATE"
        default:
            return "STAGE & CHARACTER"
        }
    }

    static let studioGroupOrder: [String] = [
        "POP & MODERN",
        "VELVET & SOUL",
        "SOPRANO & CHOIR",
        "INDIE & INTIMATE",
        "STAGE & CHARACTER"
    ]
}

struct VoicesFile: Decodable, Sendable {
    let voices: [UrsulaVoice]
}

struct UrsulaVoice: Decodable, Identifiable, Hashable, Sendable {
    let id: Int
    let slug: String
    let displayName: String
    let category: String
    let language: String
    let midiRange: [Int]?
    let description: String?

    enum CodingKeys: String, CodingKey {
        case id
        case slug
        case displayName = "display_name"
        case category
        case language
        case midiRange = "midi_range"
        case description
    }
}

// MARK: - CLI Response Models

struct ClonedShellInfo: Sendable, Equatable {
    let name: String
    let shellPath: String
    let sourceWavPath: String
    let f0MedianHz: Double
    let eIhStatus: String
    let elapsedMs: Double
    let blendSummary: String
    let sliders: ExpressionSliders
}

struct PromptCompileResult: Sendable {
    let prompt: String
    let matchedRules: [String]
    let sliders: ExpressionSliders
}

struct SynthesisResult: Sendable {
    let wavURL: URL
    let elapsedSec: Double
    let audioDurationSec: Double
    let rtf: Double
    let vocoder: VocoderKind
}

private struct PromptToSlidersJSON: Decodable {
    let ok: Bool
    let prompt: String
    let matchedRules: [String]?
    let sliders: SliderPayload

    enum CodingKeys: String, CodingKey {
        case ok
        case prompt
        case matchedRules = "matched_rules"
        case sliders
    }
}

private struct CloneShellJSON: Decodable {
    struct ShellBody: Decodable {
        struct Fingerprint: Decodable {
            let f0MedianHz: Double
            let eIhFlatness: Double?
            let eIhTiltDbPerOct: Double?
            let eIhStatus: String?

            enum CodingKeys: String, CodingKey {
                case f0MedianHz = "f0_median_hz"
                case eIhFlatness = "e_ih_flatness"
                case eIhTiltDbPerOct = "e_ih_tilt_db_per_oct"
                case eIhStatus = "e_ih_status"
            }
        }

        struct BlendEntry: Decodable {
            let singerSlug: String
            let weight: Double

            enum CodingKeys: String, CodingKey {
                case singerSlug = "singer_slug"
                case weight
            }
        }

        let name: String
        let fingerprint: Fingerprint
        let singerBlend: [BlendEntry]?
        let sliders: SliderPayload?

        enum CodingKeys: String, CodingKey {
            case name
            case fingerprint
            case singerBlend = "singer_blend"
            case sliders
        }
    }

    let ok: Bool
    let sourceWav: String
    let out: String
    let elapsedMs: Double
    let shell: ShellBody

    enum CodingKeys: String, CodingKey {
        case ok
        case sourceWav = "source_wav"
        case out
        case elapsedMs = "elapsed_ms"
        case shell
    }
}

// MARK: - Async Process Execution Actor

enum EngineBridgeError: LocalizedError {
    case binaryNotFound(String)
    case modelNotFound(String)
    case nonZeroExit(code: Int32, stderr: String)
    case invalidJSON(String)
    case ffiError(String)

    var errorDescription: String? {
        switch self {
        case .binaryNotFound(let path):
            return "Ursula CLI binary not found at \(path)"
        case .modelNotFound(let path):
            return "Model file not found at \(path)"
        case .nonZeroExit(let code, let stderr):
            let trimmed = stderr.trimmingCharacters(in: .whitespacesAndNewlines)
            return trimmed.isEmpty ? "ursula exited with status \(code)" : trimmed
        case .invalidJSON(let detail):
            return "Failed to parse ursula JSON output: \(detail)"
        case .ffiError(let detail):
            return "Ursula FFI error: \(detail)"
        }
    }
}

// MARK: - Native dlopen Zero-Reload FFI Actor

private struct FFISingOutcome: Sendable {
    let reloaded: Bool
    let usedEx: Bool
}

private actor UrsulaFFIActor {
    private static let statusOK: Int32 = 0
    private static let statusBufferTooSmall: Int32 = -7

    private typealias UrsulaVersionFn = @convention(c) () -> UnsafePointer<CChar>?
    private typealias UrsulaEngineCreateFn = @convention(c) (
        UnsafePointer<CChar>?,
        UnsafePointer<CChar>?,
        UnsafeMutablePointer<CChar>?,
        size_t
    ) -> OpaquePointer?
    private typealias UrsulaEngineDestroyFn = @convention(c) (OpaquePointer?) -> Void
    private typealias UrsulaEngineSingWavFn = @convention(c) (
        OpaquePointer?,
        UInt32,
        UnsafePointer<CChar>?,
        UnsafePointer<CChar>?,
        Float,
        Float,
        Float,
        Float,
        UnsafePointer<CChar>?,
        UnsafePointer<CChar>?,
        UnsafePointer<CChar>?,
        UnsafePointer<CChar>?,
        UnsafeMutablePointer<CChar>?,
        size_t
    ) -> Int32
    private typealias UrsulaEngineSingWavExFn = @convention(c) (
        OpaquePointer?,
        UInt32,
        UnsafePointer<CChar>?,
        UnsafePointer<CChar>?,
        Float,
        Float,
        Float,
        Float,
        Float,
        Float,
        Float,
        Float,
        UnsafePointer<CChar>?,
        UnsafePointer<CChar>?,
        UnsafePointer<CChar>?,
        UnsafePointer<CChar>?,
        UnsafeMutablePointer<CChar>?,
        size_t
    ) -> Int32
    private typealias UrsulaCloneShellJsonFn = @convention(c) (
        UnsafePointer<CChar>?,
        UnsafePointer<CChar>?,
        UnsafePointer<CChar>?,
        UnsafeMutablePointer<CChar>?,
        size_t
    ) -> Int32
    private typealias UrsulaPromptToSlidersJsonFn = @convention(c) (
        UnsafePointer<CChar>?,
        UnsafeMutablePointer<CChar>?,
        size_t
    ) -> Int32

    private struct EngineKey: Equatable {
        let flowPath: String
        let vocoderPath: String
    }

    private struct SendableRawPointer: @unchecked Sendable {
        let raw: UnsafeMutableRawPointer
    }

    private struct SendableOpaquePointer: @unchecked Sendable {
        let raw: OpaquePointer
    }

    private let repoRoot: URL
    private var didAttemptLoad: Bool = false
    private var dylibHandle: SendableRawPointer?
    private var loadedDylibPath: String?

    private var fnVersion: UrsulaVersionFn?
    private var fnCreate: UrsulaEngineCreateFn?
    private var fnDestroy: UrsulaEngineDestroyFn?
    private var fnSingWav: UrsulaEngineSingWavFn?
    private var fnSingWavEx: UrsulaEngineSingWavExFn?
    private var fnCloneShellJson: UrsulaCloneShellJsonFn?
    private var fnPromptToSlidersJson: UrsulaPromptToSlidersJsonFn?

    private var cachedKey: EngineKey?
    private var cachedEngine: SendableOpaquePointer?

    init(repoRoot: URL) {
        self.repoRoot = repoRoot
    }

    deinit {
        if let engine = cachedEngine?.raw, let destroy = fnDestroy {
            destroy(engine)
        }
        if let handle = dylibHandle?.raw {
            dlclose(handle)
        }
    }

    private func ensureLoaded() -> Bool {
        if dylibHandle != nil {
            return true
        }
        if didAttemptLoad {
            return false
        }
        didAttemptLoad = true

        let candidates: [URL] = [
            Bundle.main.bundleURL.appendingPathComponent("Contents/Frameworks/libursula_engine.dylib"),
            repoRoot.appendingPathComponent("crates/ursula-engine/target/release/libursula_engine.dylib")
        ]

        let fm = FileManager.default
        for url in candidates {
            let path = url.path
            guard fm.fileExists(atPath: path) else { continue }
            guard let handle = dlopen(path, RTLD_NOW | RTLD_LOCAL) else { continue }

            guard let symVersion = dlsym(handle, "ursula_version"),
                  let symCreate = dlsym(handle, "ursula_engine_create"),
                  let symDestroy = dlsym(handle, "ursula_engine_destroy"),
                  let symSingWav = dlsym(handle, "ursula_engine_sing_wav"),
                  let symCloneShell = dlsym(handle, "ursula_clone_shell_json"),
                  let symPrompt = dlsym(handle, "ursula_prompt_to_sliders_json")
            else {
                dlclose(handle)
                continue
            }

            self.dylibHandle = SendableRawPointer(raw: handle)
            self.loadedDylibPath = path
            self.fnVersion = unsafeBitCast(symVersion, to: UrsulaVersionFn.self)
            self.fnCreate = unsafeBitCast(symCreate, to: UrsulaEngineCreateFn.self)
            self.fnDestroy = unsafeBitCast(symDestroy, to: UrsulaEngineDestroyFn.self)
            self.fnSingWav = unsafeBitCast(symSingWav, to: UrsulaEngineSingWavFn.self)
            self.fnCloneShellJson = unsafeBitCast(symCloneShell, to: UrsulaCloneShellJsonFn.self)
            self.fnPromptToSlidersJson = unsafeBitCast(symPrompt, to: UrsulaPromptToSlidersJsonFn.self)

            if let symSingWavEx = dlsym(handle, "ursula_engine_sing_wav_ex") {
                self.fnSingWavEx = unsafeBitCast(symSingWavEx, to: UrsulaEngineSingWavExFn.self)
            }
            return true
        }
        return false
    }

    func canSingInProcess(sliders: ExpressionSliders, doubleTrack: Bool) -> Bool {
        guard !doubleTrack, ensureLoaded() else { return false }
        if fnSingWavEx != nil {
            return true
        }
        return sliders.hasNeutralExtendedSliders
    }

    private func ensureEngine(flowPath: String, vocoderPath: String) throws -> (OpaquePointer, Bool) {
        let key = EngineKey(flowPath: flowPath, vocoderPath: vocoderPath)
        if cachedKey == key, let existing = cachedEngine?.raw {
            return (existing, false)
        }

        if let old = cachedEngine?.raw {
            fnDestroy?(old)
            cachedEngine = nil
            cachedKey = nil
        }

        guard let create = fnCreate else {
            throw EngineBridgeError.ffiError("ursula_engine_create symbol unavailable")
        }

        var errBuf = [CChar](repeating: 0, count: 1024)
        let handle: OpaquePointer? = flowPath.withCString { flowPtr in
            vocoderPath.withCString { vocPtr in
                errBuf.withUnsafeMutableBufferPointer { errPtr in
                    create(flowPtr, vocPtr, errPtr.baseAddress, errPtr.count)
                }
            }
        }

        guard let validHandle = handle else {
            let msg = Self.decodeCString(errBuf)
            throw EngineBridgeError.ffiError(msg.isEmpty ? "failed to create resident engine handle" : msg)
        }

        cachedEngine = SendableOpaquePointer(raw: validHandle)
        cachedKey = key
        return (validHandle, true)
    }

    func singWav(
        flowPath: String,
        vocoderPath: String,
        singerID: UInt32,
        lyrics: String,
        midiCSV: String,
        tempo: Float,
        sliders: ExpressionSliders,
        cleanStudio: Float,
        shellPath: String?,
        presetID: String?,
        prompt: String?,
        outWavPath: String,
        doubleTrack: Bool
    ) throws -> FFISingOutcome? {
        guard canSingInProcess(sliders: sliders, doubleTrack: doubleTrack) else {
            return nil
        }

        let (engine, reloaded) = try ensureEngine(flowPath: flowPath, vocoderPath: vocoderPath)
        var errBuf = [CChar](repeating: 0, count: 1024)

        let usedEx: Bool
        let status: Int32

        if let singEx = fnSingWavEx {
            usedEx = true
            status = lyrics.withCString { lyricsPtr in
                midiCSV.withCString { midiPtr in
                    Self.withOptionalCString(shellPath) { shellPtr in
                        Self.withOptionalCString(presetID) { presetPtr in
                            Self.withOptionalCString(prompt) { promptPtr in
                                outWavPath.withCString { outPtr in
                                    errBuf.withUnsafeMutableBufferPointer { errPtr in
                                        singEx(
                                            engine,
                                            singerID,
                                            lyricsPtr,
                                            midiPtr,
                                            tempo,
                                            Float(sliders.breath),
                                            Float(sliders.tension),
                                            Float(sliders.chest),
                                            Float(sliders.air),
                                            Float(sliders.brightness),
                                            Float(sliders.fry),
                                            cleanStudio,
                                            shellPtr,
                                            presetPtr,
                                            promptPtr,
                                            outPtr,
                                            errPtr.baseAddress,
                                            errPtr.count
                                        )
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } else if let sing = fnSingWav {
            usedEx = false
            status = lyrics.withCString { lyricsPtr in
                midiCSV.withCString { midiPtr in
                    Self.withOptionalCString(shellPath) { shellPtr in
                        Self.withOptionalCString(presetID) { presetPtr in
                            Self.withOptionalCString(prompt) { promptPtr in
                                outWavPath.withCString { outPtr in
                                    errBuf.withUnsafeMutableBufferPointer { errPtr in
                                        sing(
                                            engine,
                                            singerID,
                                            lyricsPtr,
                                            midiPtr,
                                            tempo,
                                            Float(sliders.breath),
                                            Float(sliders.tension),
                                            cleanStudio,
                                            shellPtr,
                                            presetPtr,
                                            promptPtr,
                                            outPtr,
                                            errPtr.baseAddress,
                                            errPtr.count
                                        )
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } else {
            return nil
        }

        guard status == Self.statusOK else {
            let msg = Self.decodeCString(errBuf)
            throw EngineBridgeError.ffiError(msg.isEmpty ? "synthesis failed (code \(status))" : msg)
        }
        return FFISingOutcome(reloaded: reloaded, usedEx: usedEx)
    }

    func cloneShellJSON(wavPath: String, name: String?, outShellPath: String) throws -> Data? {
        guard ensureLoaded(), let cloneFn = fnCloneShellJson else {
            return nil
        }

        for capacity in [65_536, 524_288] {
            var jsonBuf = [CChar](repeating: 0, count: capacity)
            let status: Int32 = wavPath.withCString { wavPtr in
                Self.withOptionalCString(name) { namePtr in
                    outShellPath.withCString { outPtr in
                        jsonBuf.withUnsafeMutableBufferPointer { bufPtr in
                            cloneFn(wavPtr, namePtr, outPtr, bufPtr.baseAddress, bufPtr.count)
                        }
                    }
                }
            }
            if status == Self.statusBufferTooSmall {
                continue
            }
            let jsonString = Self.decodeCString(jsonBuf)
            guard status == Self.statusOK else {
                throw EngineBridgeError.ffiError(
                    jsonString.isEmpty ? "clone_shell failed (code \(status))" : jsonString
                )
            }
            guard let data = jsonString.data(using: .utf8) else {
                throw EngineBridgeError.invalidJSON("non-UTF8 clone shell JSON from FFI")
            }
            return data
        }

        throw EngineBridgeError.ffiError("clone_shell JSON exceeded 512 KiB buffer")
    }

    func promptToSlidersJSON(prompt: String) throws -> Data? {
        guard ensureLoaded(), let promptFn = fnPromptToSlidersJson else {
            return nil
        }

        for capacity in [16_384, 131_072] {
            var jsonBuf = [CChar](repeating: 0, count: capacity)
            let status: Int32 = prompt.withCString { promptPtr in
                jsonBuf.withUnsafeMutableBufferPointer { bufPtr in
                    promptFn(promptPtr, bufPtr.baseAddress, bufPtr.count)
                }
            }
            if status == Self.statusBufferTooSmall {
                continue
            }
            let jsonString = Self.decodeCString(jsonBuf)
            guard status == Self.statusOK else {
                throw EngineBridgeError.ffiError(
                    jsonString.isEmpty ? "prompt_to_sliders failed (code \(status))" : jsonString
                )
            }
            guard let data = jsonString.data(using: .utf8) else {
                throw EngineBridgeError.invalidJSON("non-UTF8 prompt JSON from FFI")
            }
            return data
        }

        throw EngineBridgeError.ffiError("prompt_to_sliders JSON exceeded 128 KiB buffer")
    }

    private static func withOptionalCString<R>(
        _ string: String?,
        _ body: (UnsafePointer<CChar>?) throws -> R
    ) rethrows -> R {
        if let string, !string.isEmpty {
            return try string.withCString(body)
        }
        return try body(nil)
    }

    private static func decodeCString(_ buffer: [CChar]) -> String {
        let utf8Bytes = buffer.prefix(while: { $0 != 0 }).map { UInt8(bitPattern: $0) }
        return String(decoding: utf8Bytes, as: UTF8.self)
    }
}

private struct ProcessOutput: Sendable {
    let exitCode: Int32
    let stdout: Data
    let stderr: Data
}

private actor ProcessExecutor {
    func run(executableURL: URL, arguments: [String], currentDirectoryURL: URL) async throws -> ProcessOutput {
        try await withCheckedThrowingContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                let process = Process()
                process.executableURL = executableURL
                process.arguments = arguments
                process.currentDirectoryURL = currentDirectoryURL

                let outPipe = Pipe()
                let errPipe = Pipe()
                process.standardOutput = outPipe
                process.standardError = errPipe

                do {
                    try process.run()
                } catch {
                    continuation.resume(throwing: error)
                    return
                }

                // Drain both pipes concurrently to prevent buffer deadlocks on large output.
                let group = DispatchGroup()
                nonisolated(unsafe) var outData = Data()
                nonisolated(unsafe) var errData = Data()

                group.enter()
                DispatchQueue.global(qos: .utility).async {
                    outData = outPipe.fileHandleForReading.readDataToEndOfFile()
                    group.leave()
                }

                group.enter()
                DispatchQueue.global(qos: .utility).async {
                    errData = errPipe.fileHandleForReading.readDataToEndOfFile()
                    group.leave()
                }

                process.waitUntilExit()
                group.wait()

                continuation.resume(
                    returning: ProcessOutput(
                        exitCode: process.terminationStatus,
                        stdout: outData,
                        stderr: errData
                    )
                )
            }
        }
    }
}

// MARK: - Main Engine Bridge

@MainActor
final class UrsulaEngineBridge: NSObject, ObservableObject, AVAudioPlayerDelegate {
    @Published private(set) var repoRoot: URL
    @Published private(set) var presets: [UrsulaPreset] = []
    @Published private(set) var voices: [UrsulaVoice] = []

    @Published var selectedPreset: UrsulaPreset?
    @Published var selectedVocoder: VocoderKind = .omniEcho
    @Published var sliders: ExpressionSliders = ExpressionSliders()
    @Published var activeShell: ClonedShellInfo?

    @Published private(set) var isSynthesizing: Bool = false
    @Published private(set) var isCloning: Bool = false
    @Published private(set) var isCompilingPrompt: Bool = false

    @Published private(set) var statusText: String = "READY · 48 kHz PURE RUST"
    @Published private(set) var lastRTF: Double?
    @Published private(set) var lastMatchedRules: [String] = []
    @Published private(set) var lastRenderedWAV: URL?
    @Published private(set) var errorBanner: String?

    // Live AVAudioPlayer transport & 60 Hz meter state
    @Published private(set) var isPlaying: Bool = false
    @Published private(set) var audioLevel: Double = 0.0
    @Published private(set) var currentTime: TimeInterval = 0.0
    @Published private(set) var duration: TimeInterval = 0.0

    private let executor = ProcessExecutor()
    private let ffi: UrsulaFFIActor
    private var audioPlayer: AVAudioPlayer?
    private var meterTimer: Timer?
    private var smoothedLevel: Double = 0.0

    override init() {
        let root = Self.discoverRepoRoot()
        self.repoRoot = root
        self.ffi = UrsulaFFIActor(repoRoot: root)
        super.init()
        loadManifests()
    }

    // MARK: - Discovery & Manifest Loading

    static func discoverRepoRoot() -> URL {
        let fm = FileManager.default
        let marker = "models/presets/ursula_presets_v1.json"

        var candidates: [URL] = []
        var cursor = URL(fileURLWithPath: fm.currentDirectoryPath, isDirectory: true)
        for _ in 0..<8 {
            candidates.append(cursor)
            let parent = cursor.deletingLastPathComponent()
            if parent.path == cursor.path { break }
            cursor = parent
        }

        if let exeURL = Bundle.main.executableURL {
            var exeCursor = exeURL.deletingLastPathComponent()
            for _ in 0..<8 {
                candidates.append(exeCursor)
                let parent = exeCursor.deletingLastPathComponent()
                if parent.path == exeCursor.path { break }
                exeCursor = parent
            }
        }

        candidates.append(URL(fileURLWithPath: "/Users/xmacbookm5/Projects/ursula", isDirectory: true))

        for dir in candidates {
            if fm.fileExists(atPath: dir.appendingPathComponent(marker).path) {
                return dir
            }
        }
        return URL(fileURLWithPath: "/Users/xmacbookm5/Projects/ursula", isDirectory: true)
    }

    var binaryURL: URL {
        repoRoot.appendingPathComponent("crates/ursula-engine/target/release/ursula")
    }

    var presetsFileURL: URL {
        repoRoot.appendingPathComponent("models/presets/ursula_presets_v1.json")
    }

    var voicesFileURL: URL {
        repoRoot.appendingPathComponent("models/voices.json")
    }

    func loadManifests() {
        let decoder = JSONDecoder()

        if let data = try? Data(contentsOf: presetsFileURL),
           let decoded = try? decoder.decode(PresetsFile.self, from: data) {
            self.presets = decoded.presets
            if let defaultPreset = decoded.presets.first(where: { $0.id == "02_velvet_alto" }) ?? decoded.presets.first {
                selectPreset(defaultPreset)
            }
        } else {
            self.errorBanner = "Could not load presets at \(presetsFileURL.path)"
        }

        if let data = try? Data(contentsOf: voicesFileURL),
           let decoded = try? decoder.decode(VoicesFile.self, from: data) {
            self.voices = decoded.voices
        }
    }

    func selectPreset(_ preset: UrsulaPreset) {
        selectedPreset = preset
        var next = ExpressionSliders()
        next.apply(from: preset.sliders)
        sliders = next
        statusText = "\(preset.name.uppercased()) · \(preset.displayName)"
        errorBanner = nil
    }

    func clearShell() {
        activeShell = nil
        statusText = "SHELL CLEARED · PRESET ACTIVE"
    }

    // MARK: - Synthesize 48 kHz WAV

    @discardableResult
    func synthesize(
        lyrics: String,
        midiCSV: String,
        prompt: String = "",
        doubleTrack: Bool = false
    ) async -> SynthesisResult? {
        guard !isSynthesizing else { return nil }

        let trimmedLyrics = lyrics.trimmingCharacters(in: .whitespacesAndNewlines)
        let trimmedMidi = midiCSV.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedLyrics.isEmpty, !trimmedMidi.isEmpty else {
            errorBanner = "Please enter both lyrics and MIDI notes (e.g. 60,64,67,72)."
            return nil
        }

        let fm = FileManager.default
        let preset = selectedPreset
        let voiceID = preset?.voiceID ?? 0
        let flowModelName = preset?.modelFile ?? (voiceID >= 22 ? "ursula_flow2_29.bin" : "ursula_flow2_22.bin")
        let flowURL = repoRoot.appendingPathComponent("models/\(flowModelName)")
        let vocoderURL = repoRoot.appendingPathComponent(selectedVocoder.modelRelativePath)

        guard fm.fileExists(atPath: flowURL.path) else {
            errorBanner = EngineBridgeError.modelNotFound(flowURL.path).localizedDescription
            return nil
        }
        guard fm.fileExists(atPath: vocoderURL.path) else {
            errorBanner = EngineBridgeError.modelNotFound(vocoderURL.path).localizedDescription
            return nil
        }

        let outDir = fm.temporaryDirectory.appendingPathComponent("ursula-glass-renders", isDirectory: true)
        try? fm.createDirectory(at: outDir, withIntermediateDirectories: true)
        let outWAV = outDir.appendingPathComponent("ursula_\(Int(Date().timeIntervalSince1970 * 1000)).wav")
        let trimmedPrompt = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        let activeSliders = sliders
        let activePresetID = activeShell == nil ? preset?.id : nil
        let activeShellPath = activeShell?.shellPath

        let willUseFFI = await ffi.canSingInProcess(sliders: activeSliders, doubleTrack: doubleTrack)
        if !willUseFFI {
            guard fm.isExecutableFile(atPath: binaryURL.path) else {
                errorBanner = EngineBridgeError.binaryNotFound(binaryURL.path).localizedDescription
                return nil
            }
        }

        isSynthesizing = true
        errorBanner = nil
        statusText = willUseFFI
            ? "RENDERING · \(selectedVocoder.shortLabel) · FFI…"
            : "RENDERING · \(selectedVocoder.shortLabel)…"

        let start = CFAbsoluteTimeGetCurrent()
        do {
            var usedFFI = false
            if willUseFFI,
               let _ = try await ffi.singWav(
                   flowPath: flowURL.path,
                   vocoderPath: vocoderURL.path,
                   singerID: UInt32(max(voiceID, 0)),
                   lyrics: trimmedLyrics,
                   midiCSV: trimmedMidi,
                   tempo: 120.0,
                   sliders: activeSliders,
                   cleanStudio: 1.0,
                   shellPath: activeShellPath,
                   presetID: activePresetID,
                   prompt: trimmedPrompt.isEmpty ? nil : trimmedPrompt,
                   outWavPath: outWAV.path,
                   doubleTrack: doubleTrack
               ) {
                usedFFI = true
            } else {
                guard fm.isExecutableFile(atPath: binaryURL.path) else {
                    throw EngineBridgeError.binaryNotFound(binaryURL.path)
                }

                let posix = Locale(identifier: "en_US_POSIX")
                let fmt3: (Double) -> String = { String(format: "%.3f", locale: posix, $0) }

                var args: [String] = [
                    "sing",
                    flowURL.path,
                    vocoderURL.path,
                    String(voiceID),
                    trimmedLyrics,
                    trimmedMidi,
                    outWAV.path,
                    "--breath", fmt3(activeSliders.breath),
                    "--tension", fmt3(activeSliders.tension),
                    "--chest", fmt3(activeSliders.chest),
                    "--air", fmt3(activeSliders.air),
                    "--brightness", fmt3(activeSliders.brightness),
                    "--fry", fmt3(activeSliders.fry),
                    "--clean-studio", "1.0",
                    "--refine-steps", "0",
                    "--wav-format", "pcm16",
                    "--presets-file", presetsFileURL.path
                ]

                if let activePresetID {
                    args.append(contentsOf: ["--preset", activePresetID])
                }

                if !trimmedPrompt.isEmpty {
                    args.append(contentsOf: ["--prompt", trimmedPrompt])
                }

                if let activeShellPath {
                    args.append(contentsOf: ["--shell", activeShellPath])
                }

                if doubleTrack {
                    args.append("--double-track")
                }

                let output = try await executor.run(
                    executableURL: binaryURL,
                    arguments: args,
                    currentDirectoryURL: repoRoot
                )

                guard output.exitCode == 0 else {
                    let errStr = String(data: output.stderr, encoding: .utf8) ?? ""
                    throw EngineBridgeError.nonZeroExit(code: output.exitCode, stderr: errStr)
                }
            }

            let elapsed = CFAbsoluteTimeGetCurrent() - start
            let audioDuration = try loadAndPlay(url: outWAV)
            let rtf = audioDuration > 0.001 ? elapsed / audioDuration : 0.0

            self.lastRenderedWAV = outWAV
            self.lastRTF = rtf
            if usedFFI {
                self.statusText = String(format: "%.2fx RTF · %@ · FFI · 0ms reload", rtf, selectedVocoder.shortLabel)
            } else {
                self.statusText = String(format: "%.2fx RTF · %@ · %.2fs", rtf, selectedVocoder.shortLabel, audioDuration)
            }
            self.isSynthesizing = false

            return SynthesisResult(
                wavURL: outWAV,
                elapsedSec: elapsed,
                audioDurationSec: audioDuration,
                rtf: rtf,
                vocoder: selectedVocoder
            )
        } catch {
            self.isSynthesizing = false
            self.errorBanner = error.localizedDescription
            self.statusText = "RENDER FAILED"
            return nil
        }
    }

    // MARK: - 6 ms URSHELL1 Voice Cloner

    @discardableResult
    func cloneShell(wavURL: URL, name: String? = nil) async -> ClonedShellInfo? {
        guard !isCloning else { return nil }

        let fm = FileManager.default
        let shellDir = fm.temporaryDirectory.appendingPathComponent("ursula-glass-shells", isDirectory: true)
        try? fm.createDirectory(at: shellDir, withIntermediateDirectories: true)

        let rawLabel = (name?.trimmingCharacters(in: .whitespacesAndNewlines)).flatMap { $0.isEmpty ? nil : $0 }
            ?? wavURL.deletingPathExtension().lastPathComponent
        let safeStem = rawLabel.replacingOccurrences(of: "[^A-Za-z0-9_-]", with: "_", options: .regularExpression)
        let outShell = shellDir.appendingPathComponent("\(safeStem)_\(Int(Date().timeIntervalSince1970)).shell")

        isCloning = true
        errorBanner = nil
        statusText = "CLONING URSHELL1…"

        let start = CFAbsoluteTimeGetCurrent()
        do {
            let shellBody: CloneShellJSON.ShellBody
            let resolvedOutPath: String
            let resolvedSourceWav: String
            let elapsedMs: Double
            let usedFFI: Bool

            if let ffiData = try await ffi.cloneShellJSON(
                wavPath: wavURL.path,
                name: rawLabel,
                outShellPath: outShell.path
            ) {
                shellBody = try JSONDecoder().decode(CloneShellJSON.ShellBody.self, from: ffiData)
                resolvedOutPath = outShell.path
                resolvedSourceWav = wavURL.path
                elapsedMs = (CFAbsoluteTimeGetCurrent() - start) * 1000.0
                usedFFI = true
            } else {
                guard fm.isExecutableFile(atPath: binaryURL.path) else {
                    throw EngineBridgeError.binaryNotFound(binaryURL.path)
                }

                let args = [
                    "clone-shell",
                    wavURL.path,
                    "--out", outShell.path,
                    "--name", rawLabel,
                    "--json"
                ]

                let output = try await executor.run(
                    executableURL: binaryURL,
                    arguments: args,
                    currentDirectoryURL: repoRoot
                )

                guard output.exitCode == 0 else {
                    let errStr = String(data: output.stderr, encoding: .utf8) ?? ""
                    throw EngineBridgeError.nonZeroExit(code: output.exitCode, stderr: errStr)
                }

                let decoded = try JSONDecoder().decode(CloneShellJSON.self, from: output.stdout)
                shellBody = decoded.shell
                resolvedOutPath = decoded.out
                resolvedSourceWav = decoded.sourceWav
                elapsedMs = decoded.elapsedMs
                usedFFI = false
            }

            let fp = shellBody.fingerprint
            let eIhStatus = fp.eIhStatus ?? Self.classifyEIh(
                flatness: fp.eIhFlatness,
                tiltDbPerOct: fp.eIhTiltDbPerOct
            )

            let blendDesc: String
            if let blend = shellBody.singerBlend, !blend.isEmpty {
                blendDesc = blend.prefix(2).map {
                    String(format: "%@ %.0f%%", $0.singerSlug, $0.weight * 100.0)
                }.joined(separator: " + ")
            } else {
                blendDesc = "Auto-Calibrated"
            }

            var calibratedSliders = sliders
            if let sp = shellBody.sliders {
                calibratedSliders.apply(from: sp)
            }

            let info = ClonedShellInfo(
                name: shellBody.name,
                shellPath: resolvedOutPath,
                sourceWavPath: resolvedSourceWav,
                f0MedianHz: fp.f0MedianHz,
                eIhStatus: eIhStatus,
                elapsedMs: elapsedMs,
                blendSummary: blendDesc,
                sliders: calibratedSliders
            )

            self.activeShell = info
            self.sliders = calibratedSliders
            self.isCloning = false
            let suffix = usedFFI ? " · FFI" : ""
            self.statusText = String(format: "URSHELL1 '%@' · %.1f ms · F0 %.0f Hz%@", info.name, info.elapsedMs, info.f0MedianHz, suffix)
            return info
        } catch {
            self.isCloning = false
            self.errorBanner = error.localizedDescription
            self.statusText = "CLONE FAILED"
            return nil
        }
    }

    private static func classifyEIh(flatness: Double?, tiltDbPerOct: Double?) -> String {
        guard let flatness, let tilt = tiltDbPerOct else { return "UNVOICED" }
        if flatness < 0.04 && tilt < -14.0 {
            return "VACUUM_VOID"
        }
        if flatness > 0.65 && tilt > -2.0 {
            return "WHITE_HISS_OVERSHOOT"
        }
        return "CLEAN"
    }

    // MARK: - Natural Language Prompt -> Sliders

    @discardableResult
    func compilePrompt(_ prompt: String) async -> PromptCompileResult? {
        let trimmed = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !isCompilingPrompt else { return nil }

        let fm = FileManager.default
        isCompilingPrompt = true
        errorBanner = nil

        do {
            let decoded: PromptToSlidersJSON
            let usedFFI: Bool

            if let ffiData = try await ffi.promptToSlidersJSON(prompt: trimmed) {
                decoded = try JSONDecoder().decode(PromptToSlidersJSON.self, from: ffiData)
                usedFFI = true
            } else {
                guard fm.isExecutableFile(atPath: binaryURL.path) else {
                    throw EngineBridgeError.binaryNotFound(binaryURL.path)
                }

                var args = [
                    "prompt-to-sliders",
                    trimmed,
                    "--file", presetsFileURL.path,
                    "--json"
                ]
                if let presetID = selectedPreset?.id {
                    args.append(contentsOf: ["--preset", presetID])
                }

                let output = try await executor.run(
                    executableURL: binaryURL,
                    arguments: args,
                    currentDirectoryURL: repoRoot
                )

                guard output.exitCode == 0 else {
                    let errStr = String(data: output.stderr, encoding: .utf8) ?? ""
                    throw EngineBridgeError.nonZeroExit(code: output.exitCode, stderr: errStr)
                }

                decoded = try JSONDecoder().decode(PromptToSlidersJSON.self, from: output.stdout)
                usedFFI = false
            }

            var updated = sliders
            updated.apply(from: decoded.sliders)

            let rules = decoded.matchedRules ?? []
            self.sliders = updated
            self.lastMatchedRules = rules
            self.isCompilingPrompt = false
            let prefix = usedFFI ? "FFI · " : ""
            self.statusText = rules.isEmpty
                ? "\(prefix)PROMPT APPLIED"
                : "\(prefix)PROMPT → \(rules.prefix(4).joined(separator: ", ").uppercased())"

            return PromptCompileResult(
                prompt: decoded.prompt,
                matchedRules: rules,
                sliders: updated
            )
        } catch {
            self.isCompilingPrompt = false
            self.errorBanner = error.localizedDescription
            return nil
        }
    }

    // MARK: - AVAudioPlayer & 60 Hz Live Metering

    @discardableResult
    func loadAndPlay(url: URL) throws -> TimeInterval {
        stopPlayback()
        let player = try AVAudioPlayer(contentsOf: url)
        player.delegate = self
        player.isMeteringEnabled = true
        player.prepareToPlay()
        self.audioPlayer = player
        self.duration = player.duration
        self.currentTime = 0
        player.play()
        self.isPlaying = true
        startMeterTimer()
        return player.duration
    }

    func togglePlayPause() {
        guard let player = audioPlayer else { return }
        if player.isPlaying {
            player.pause()
            isPlaying = false
            stopMeterTimer(resetLevel: true)
        } else {
            if player.currentTime >= player.duration - 0.02 {
                player.currentTime = 0
            }
            player.play()
            isPlaying = true
            startMeterTimer()
        }
    }

    func stopPlayback() {
        audioPlayer?.stop()
        audioPlayer?.currentTime = 0
        isPlaying = false
        currentTime = 0
        stopMeterTimer(resetLevel: true)
    }

    func seek(to fraction: Double) {
        guard let player = audioPlayer, player.duration > 0 else { return }
        let clamped = min(max(fraction, 0.0), 1.0)
        player.currentTime = clamped * player.duration
        currentTime = player.currentTime
    }

    private func startMeterTimer() {
        stopMeterTimer(resetLevel: false)
        let timer = Timer(timeInterval: 1.0 / 60.0, repeats: true) { [weak self] _ in
            Task { @MainActor [weak self] in
                self?.sampleAudioMeter()
            }
        }
        RunLoop.main.add(timer, forMode: .common)
        self.meterTimer = timer
    }

    private func stopMeterTimer(resetLevel: Bool) {
        meterTimer?.invalidate()
        meterTimer = nil
        if resetLevel {
            smoothedLevel = 0.0
            audioLevel = 0.0
        }
    }

    private func sampleAudioMeter() {
        guard let player = audioPlayer, player.isPlaying else {
            isPlaying = false
            smoothedLevel *= 0.82
            audioLevel = smoothedLevel < 0.005 ? 0.0 : smoothedLevel
            if audioLevel == 0.0 {
                stopMeterTimer(resetLevel: true)
            }
            return
        }

        player.updateMeters()
        let powerDb = Double(player.averagePower(forChannel: 0)) // typically -60 ... 0 dB
        let normalized = min(max((powerDb + 54.0) / 50.0, 0.0), 1.0)
        // Fast attack, smooth liquid decay
        if normalized > smoothedLevel {
            smoothedLevel = smoothedLevel * 0.45 + normalized * 0.55
        } else {
            smoothedLevel = smoothedLevel * 0.84 + normalized * 0.16
        }
        self.audioLevel = smoothedLevel
        self.currentTime = player.currentTime
    }

    nonisolated func audioPlayerDidFinishPlaying(_ player: AVAudioPlayer, successfully flag: Bool) {
        Task { @MainActor [weak self] in
            guard let self else { return }
            self.isPlaying = false
            self.currentTime = self.duration
            self.stopMeterTimer(resetLevel: true)
        }
    }
}
