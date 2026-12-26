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
        case .omniEcho: return "VOXVOC02-OMNI-SUPER-v2 · 93.7/100 · 8/8 CLEAN"
        case .p3WavLM: return "VOXVOC02-P3 WavLM"
        case .vocos01: return "VOXVOC01"
        }
    }

    var shortLabel: String {
        switch self {
        case .omniEcho: return "OMNI-SUPER-v2"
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

// MARK: - Physics Acoustics Sculpt Selection

enum PhysicsPreset: String, CaseIterable, Identifiable, Sendable {
    case neutral = "neutral"
    case vocalSilk = "vocal_silk"
    case operaticRing = "operatic_ring"
    case breathyIntimate = "breathy_intimate"

    var id: String { rawValue }

    var displayLabel: String {
        switch self {
        case .neutral: return "Neutral"
        case .vocalSilk: return "Vocal Silk"
        case .operaticRing: return "Operatic Ring"
        case .breathyIntimate: return "Breathy Intimate"
        }
    }

    var shortLabel: String {
        switch self {
        case .neutral: return "NEUTRAL"
        case .vocalSilk: return "VOCAL SILK"
        case .operaticRing: return "OPERATIC RING"
        case .breathyIntimate: return "BREATHY"
        }
    }
}

// MARK: - Physical Carrier Mode Selection

enum CarrierMode: String, CaseIterable, Identifiable, Sendable {
    case modelDefault = "default"
    case lf = "lf"
    case brass = "brass"
    case bowed = "bowed"
    case reed = "reed"
    case flat = "flat"

    var id: String { rawValue }

    var pillLabel: String {
        switch self {
        case .modelDefault: return "STD"
        case .lf: return "LF"
        case .brass: return "BRASS"
        case .bowed: return "BOWED"
        case .reed: return "REED"
        case .flat: return "FLAT"
        }
    }

    var displayLabel: String {
        switch self {
        case .modelDefault: return "Standard (Model Default)"
        case .lf: return "LF Glottal"
        case .brass: return "Brass"
        case .bowed: return "Bowed"
        case .reed: return "Reed"
        case .flat: return "Flat"
        }
    }

    static let uiPills: [CarrierMode] = [.modelDefault, .lf, .brass, .bowed, .reed]
}

// MARK: - Live PCM Acoustic Quality Report (`ursula_verify_pcm_json`)

struct PCMQualityReport: Decodable, Sendable, Equatable {
    let ok: Bool
    let sampleRate: Int
    let channels: Int
    let durationSec: Double
    let peakLinear: Double
    let peakDbfs: Double
    let rmsDbfs: Double
    let clippedSamples: Int
    let medianF0Hz: Double
    let echogramEIhDb: Double
    let echogramVoidScore: Double
    let echogramStatus: String
    let eIhFlatness: Double?
    let eIhTiltDbPerOct: Double?

    enum CodingKeys: String, CodingKey {
        case ok
        case sampleRate = "sample_rate"
        case channels
        case durationSec = "duration_sec"
        case peakLinear = "peak_linear"
        case peakDbfs = "peak_dbfs"
        case rmsDbfs = "rms_dbfs"
        case clippedSamples = "clipped_samples"
        case medianF0Hz = "median_f0_hz"
        case echogramEIhDb = "echogram_e_ih_db"
        case echogramVoidScore = "echogram_void_score"
        case echogramStatus = "echogram_status"
        case eIhFlatness = "e_ih_flatness"
        case eIhTiltDbPerOct = "e_ih_tilt_db_per_oct"
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.ok = try c.decode(Bool.self, forKey: .ok)
        self.sampleRate = Self.decodeFlexibleInt(c, forKey: .sampleRate)
        self.channels = Self.decodeFlexibleInt(c, forKey: .channels)
        self.durationSec = try c.decode(Double.self, forKey: .durationSec)
        self.peakLinear = try c.decode(Double.self, forKey: .peakLinear)
        self.peakDbfs = try c.decode(Double.self, forKey: .peakDbfs)
        self.rmsDbfs = try c.decode(Double.self, forKey: .rmsDbfs)
        self.clippedSamples = Self.decodeFlexibleInt(c, forKey: .clippedSamples)
        self.medianF0Hz = try c.decode(Double.self, forKey: .medianF0Hz)
        self.echogramEIhDb = try c.decode(Double.self, forKey: .echogramEIhDb)
        self.echogramVoidScore = try c.decode(Double.self, forKey: .echogramVoidScore)
        self.echogramStatus = try c.decode(String.self, forKey: .echogramStatus)
        self.eIhFlatness = try c.decodeIfPresent(Double.self, forKey: .eIhFlatness)
        self.eIhTiltDbPerOct = try c.decodeIfPresent(Double.self, forKey: .eIhTiltDbPerOct)
    }

    private static func decodeFlexibleInt(
        _ container: KeyedDecodingContainer<CodingKeys>,
        forKey key: CodingKeys
    ) -> Int {
        if let intVal = try? container.decode(Int.self, forKey: key) {
            return intVal
        }
        if let dblVal = try? container.decode(Double.self, forKey: key), dblVal.isFinite {
            return Int(dblVal.rounded())
        }
        return 0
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
    let wavURL: URL?
    let elapsedSec: Double
    let audioDurationSec: Double
    let rtf: Double
    let vocoder: VocoderKind
    let usedPCMStream: Bool
}

struct OscoreImportResult: Sendable {
    let title: String
    let trackName: String
    let lyrics: String
    let midiCSV: String
    let noteCount: Int
    let bpm: Double?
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
    case exportError(String)
    case oscoreError(String)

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
        case .exportError(let detail):
            return "WAV export failed: \(detail)"
        case .oscoreError(let detail):
            return "OpenSing .oscore import failed: \(detail)"
        }
    }
}

// MARK: - Native dlopen Zero-Reload FFI Actor

private struct FFISingOutcome: Sendable {
    let reloaded: Bool
    let usedEx: Bool
}

private struct FFIPcmPayload: Sendable {
    let interleaved: [Float]
    let frameCount: Int
    let sampleRate: Double
    let channelCount: Int
    let reloaded: Bool
    let physicsSculpted: Bool
    let usedDirectNoteAPI: Bool
    let usedV2API: Bool
    let quality: PCMQualityReport?
}

private actor UrsulaFFIActor {
    private static let statusOK: Int32 = 0
    private static let statusBufferTooSmall: Int32 = -7
    private static let maxCachedHandles: Int = 3
    private static let synthOptionsSize: size_t = 160
    private static let modeSingLyrics: UInt32 = 0
    private static let modePlayNote: UInt32 = 2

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
    private typealias UrsulaEngineSingPcmFn = @convention(c) (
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
        UInt64,
        Int32,
        Int32,
        UnsafePointer<CChar>?,
        UnsafePointer<CChar>?,
        UnsafePointer<CChar>?,
        UnsafeMutableRawPointer?,
        UnsafeMutablePointer<CChar>?,
        size_t
    ) -> Int32
    private typealias UrsulaEngineFreePcmFn = @convention(c) (UnsafeMutableRawPointer?) -> Void
    private typealias UrsulaPhysicsSculptPcmFn = @convention(c) (
        UnsafeMutablePointer<Float>?,
        size_t,
        UInt32,
        UInt32,
        UnsafePointer<CChar>?,
        UnsafeMutablePointer<CChar>?,
        size_t
    ) -> Int32
    private typealias UrsulaEnginePlayNotePcmFn = @convention(c) (
        OpaquePointer?,
        UInt32,
        UnsafePointer<CChar>?,
        Float,
        Float,
        Float,
        Float,
        Float,
        Float,
        Float,
        Float,
        Float,
        UInt64,
        Int32,
        Int32,
        UnsafePointer<CChar>?,
        UnsafePointer<CChar>?,
        UnsafePointer<CChar>?,
        UnsafeMutableRawPointer?,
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
    private typealias UrsulaEngineSynthesizePcmV2Fn = @convention(c) (
        OpaquePointer?,
        UnsafeRawPointer?,
        UnsafeMutableRawPointer?,
        UnsafeMutablePointer<CChar>?,
        size_t
    ) -> Int32
    private typealias UrsulaVerifyPcmJsonFn = @convention(c) (
        UnsafePointer<Float>?,
        size_t,
        UInt32,
        UInt32,
        UnsafeMutablePointer<CChar>?,
        size_t
    ) -> Int32

    private struct EngineKey: Hashable {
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
    private var fnSingPcm: UrsulaEngineSingPcmFn?
    private var fnFreePcm: UrsulaEngineFreePcmFn?
    private var fnPhysicsSculptPcm: UrsulaPhysicsSculptPcmFn?
    private var fnPlayNotePcm: UrsulaEnginePlayNotePcmFn?
    private var fnCloneShellJson: UrsulaCloneShellJsonFn?
    private var fnPromptToSlidersJson: UrsulaPromptToSlidersJsonFn?
    private var fnSynthesizePcmV2: UrsulaEngineSynthesizePcmV2Fn?
    private var fnVerifyPcmJson: UrsulaVerifyPcmJsonFn?

    // Bounded LRU multi-model handle cache for 0 ms A/B vocoder switching.
    private var cachedEngines: [EngineKey: SendableOpaquePointer] = [:]
    private var cacheLRUOrder: [EngineKey] = []

    init(repoRoot: URL) {
        self.repoRoot = repoRoot
    }

    deinit {
        if let destroy = fnDestroy {
            for entry in cachedEngines.values {
                destroy(entry.raw)
            }
        }
        cachedEngines.removeAll()
        cacheLRUOrder.removeAll()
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
            if let symSingPcm = dlsym(handle, "ursula_engine_sing_pcm"),
               let symFreePcm = dlsym(handle, "ursula_engine_free_pcm") {
                self.fnSingPcm = unsafeBitCast(symSingPcm, to: UrsulaEngineSingPcmFn.self)
                self.fnFreePcm = unsafeBitCast(symFreePcm, to: UrsulaEngineFreePcmFn.self)
            }
            if let symPhysicsSculpt = dlsym(handle, "ursula_physics_sculpt_pcm") {
                self.fnPhysicsSculptPcm = unsafeBitCast(symPhysicsSculpt, to: UrsulaPhysicsSculptPcmFn.self)
            }
            if let symPlayNotePcm = dlsym(handle, "ursula_engine_play_note_pcm") {
                self.fnPlayNotePcm = unsafeBitCast(symPlayNotePcm, to: UrsulaEnginePlayNotePcmFn.self)
            }
            if let symSynthesizeV2 = dlsym(handle, "ursula_engine_synthesize_pcm_v2") {
                self.fnSynthesizePcmV2 = unsafeBitCast(symSynthesizeV2, to: UrsulaEngineSynthesizePcmV2Fn.self)
            }
            if let symVerifyPcm = dlsym(handle, "ursula_verify_pcm_json") {
                self.fnVerifyPcmJson = unsafeBitCast(symVerifyPcm, to: UrsulaVerifyPcmJsonFn.self)
            }
            return true
        }
        return false
    }

    func canSingPcmInProcess(physicsPreset: PhysicsPreset) -> Bool {
        guard ensureLoaded(), fnFreePcm != nil else { return false }
        if fnSynthesizePcmV2 != nil {
            return true
        }
        guard fnSingPcm != nil else { return false }
        if physicsPreset == .neutral {
            return true
        }
        return fnPhysicsSculptPcm != nil
    }

    func canPlayNoteInProcess() -> Bool {
        guard ensureLoaded(), fnFreePcm != nil else { return false }
        return fnSynthesizePcmV2 != nil || fnPlayNotePcm != nil || fnSingPcm != nil
    }

    func canSingInProcess(
        sliders: ExpressionSliders,
        doubleTrack: Bool,
        physicsPreset: PhysicsPreset,
        carrierMode: CarrierMode = .modelDefault,
        phaseModNoise: Bool = false
    ) -> Bool {
        guard physicsPreset == .neutral,
              carrierMode == .modelDefault,
              !phaseModNoise,
              !doubleTrack,
              ensureLoaded() else { return false }
        if fnSingWavEx != nil {
            return true
        }
        return sliders.hasNeutralExtendedSliders
    }

    private func touchCacheKey(_ key: EngineKey) {
        if let idx = cacheLRUOrder.firstIndex(of: key) {
            cacheLRUOrder.remove(at: idx)
        }
        cacheLRUOrder.append(key)
    }

    private func ensureEngine(flowPath: String, vocoderPath: String) throws -> (OpaquePointer, Bool) {
        let key = EngineKey(flowPath: flowPath, vocoderPath: vocoderPath)
        if let existing = cachedEngines[key]?.raw {
            touchCacheKey(key)
            return (existing, false)
        }

        if cachedEngines.count >= Self.maxCachedHandles, let oldestKey = cacheLRUOrder.first {
            cacheLRUOrder.removeFirst()
            if let evicted = cachedEngines.removeValue(forKey: oldestKey)?.raw {
                fnDestroy?(evicted)
            }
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

        cachedEngines[key] = SendableOpaquePointer(raw: validHandle)
        touchCacheKey(key)
        return (validHandle, true)
    }

    private func verifyPcmPointer(
        samplesPtr: UnsafePointer<Float>,
        sampleCount: Int,
        sampleRate: UInt32,
        channels: UInt32
    ) -> PCMQualityReport? {
        guard let verifyFn = fnVerifyPcmJson, sampleCount > 0, sampleRate > 0 else {
            return nil
        }
        for capacity in [4096, 16_384] {
            var jsonBuf = [CChar](repeating: 0, count: capacity)
            let status: Int32 = jsonBuf.withUnsafeMutableBufferPointer { bufPtr in
                verifyFn(
                    samplesPtr,
                    sampleCount,
                    sampleRate,
                    channels,
                    bufPtr.baseAddress,
                    bufPtr.count
                )
            }
            if status == Self.statusBufferTooSmall {
                continue
            }
            guard status == Self.statusOK else {
                return nil
            }
            let jsonStr = Self.decodeCString(jsonBuf)
            guard let data = jsonStr.data(using: .utf8),
                  let report = try? JSONDecoder().decode(PCMQualityReport.self, from: data),
                  report.ok else {
                return nil
            }
            return report
        }
        return nil
    }

    private func synthesizePcmV2(
        flowPath: String,
        vocoderPath: String,
        mode: UInt32,
        singerID: UInt32,
        lyrics: String?,
        midiCSV: String?,
        phonemesScore: String?,
        vowel: String?,
        lang: String?,
        tempo: Float,
        midiNote: Float,
        durSec: Float,
        sliders: ExpressionSliders,
        cleanStudio: Float,
        seed: UInt64,
        doubleTrack: Bool,
        refineSteps: Int32,
        phaseModNoise: Bool,
        carrierMode: CarrierMode,
        physicsPreset: PhysicsPreset,
        shellPath: String?,
        presetID: String?,
        prompt: String?
    ) throws -> FFIPcmPayload? {
        guard ensureLoaded(),
              let synthesizeV2 = fnSynthesizePcmV2,
              let freePcm = fnFreePcm else {
            return nil
        }

        let (engine, reloaded) = try ensureEngine(flowPath: flowPath, vocoderPath: vocoderPath)
        var errBuf = [CChar](repeating: 0, count: 1024)

        // Exact 160-byte C ABI layout of UrsulaSynthOptions (alignof = 8, 0 implicit padding).
        let optsRaw = UnsafeMutableRawPointer.allocate(byteCount: Int(Self.synthOptionsSize), alignment: 8)
        optsRaw.initializeMemory(as: UInt8.self, repeating: 0, count: Int(Self.synthOptionsSize))
        defer { optsRaw.deallocate() }

        let pcmRaw = UnsafeMutableRawPointer.allocate(byteCount: 24, alignment: 8)
        pcmRaw.initializeMemory(as: UInt8.self, repeating: 0, count: 24)
        defer {
            freePcm(pcmRaw)
            pcmRaw.deallocate()
        }

        let carrierString: String? = carrierMode.rawValue
        let physicsString: String? = physicsPreset == .neutral ? nil : physicsPreset.rawValue

        var allocatedCStrings: [UnsafeMutablePointer<CChar>] = []
        allocatedCStrings.reserveCapacity(10)
        defer {
            for ptr in allocatedCStrings {
                free(ptr)
            }
        }
        func dupOptionalCString(_ value: String?) -> UnsafePointer<CChar>? {
            guard let value, !value.isEmpty else { return nil }
            guard let dup = strdup(value) else { return nil }
            allocatedCStrings.append(dup)
            return UnsafePointer(dup)
        }

        optsRaw.storeBytes(of: Self.synthOptionsSize, toByteOffset: 0, as: size_t.self)
        optsRaw.storeBytes(of: mode, toByteOffset: 8, as: UInt32.self)
        optsRaw.storeBytes(of: singerID, toByteOffset: 12, as: UInt32.self)
        optsRaw.storeBytes(of: dupOptionalCString(lyrics), toByteOffset: 16, as: UnsafePointer<CChar>?.self)
        optsRaw.storeBytes(of: dupOptionalCString(midiCSV), toByteOffset: 24, as: UnsafePointer<CChar>?.self)
        optsRaw.storeBytes(of: dupOptionalCString(phonemesScore), toByteOffset: 32, as: UnsafePointer<CChar>?.self)
        optsRaw.storeBytes(of: dupOptionalCString(vowel), toByteOffset: 40, as: UnsafePointer<CChar>?.self)
        optsRaw.storeBytes(of: dupOptionalCString(lang), toByteOffset: 48, as: UnsafePointer<CChar>?.self)
        optsRaw.storeBytes(of: tempo, toByteOffset: 56, as: Float.self)
        optsRaw.storeBytes(of: midiNote, toByteOffset: 60, as: Float.self)
        optsRaw.storeBytes(of: durSec, toByteOffset: 64, as: Float.self)
        optsRaw.storeBytes(of: Float(sliders.breath), toByteOffset: 68, as: Float.self)
        optsRaw.storeBytes(of: Float(sliders.tension), toByteOffset: 72, as: Float.self)
        optsRaw.storeBytes(of: cleanStudio, toByteOffset: 76, as: Float.self)
        optsRaw.storeBytes(of: Float(sliders.chest), toByteOffset: 80, as: Float.self)
        optsRaw.storeBytes(of: Float(sliders.air), toByteOffset: 84, as: Float.self)
        optsRaw.storeBytes(of: Float(sliders.brightness), toByteOffset: 88, as: Float.self)
        optsRaw.storeBytes(of: Float(sliders.fry), toByteOffset: 92, as: Float.self)
        optsRaw.storeBytes(of: seed, toByteOffset: 96, as: UInt64.self)
        optsRaw.storeBytes(of: Int32(doubleTrack ? 1 : 0), toByteOffset: 104, as: Int32.self)
        optsRaw.storeBytes(of: refineSteps, toByteOffset: 108, as: Int32.self)
        optsRaw.storeBytes(of: Int32(phaseModNoise ? 1 : 0), toByteOffset: 112, as: Int32.self)
        optsRaw.storeBytes(of: Int32(0), toByteOffset: 116, as: Int32.self)
        optsRaw.storeBytes(of: dupOptionalCString(carrierString), toByteOffset: 120, as: UnsafePointer<CChar>?.self)
        optsRaw.storeBytes(of: dupOptionalCString(physicsString), toByteOffset: 128, as: UnsafePointer<CChar>?.self)
        optsRaw.storeBytes(of: dupOptionalCString(shellPath), toByteOffset: 136, as: UnsafePointer<CChar>?.self)
        optsRaw.storeBytes(of: dupOptionalCString(presetID), toByteOffset: 144, as: UnsafePointer<CChar>?.self)
        optsRaw.storeBytes(of: dupOptionalCString(prompt), toByteOffset: 152, as: UnsafePointer<CChar>?.self)

        let status: Int32 = errBuf.withUnsafeMutableBufferPointer { errPtr in
            synthesizeV2(engine, optsRaw, pcmRaw, errPtr.baseAddress, errPtr.count)
        }

        guard status == Self.statusOK else {
            let msg = Self.decodeCString(errBuf)
            throw EngineBridgeError.ffiError(msg.isEmpty ? "PCM v2 synthesis failed (code \(status))" : msg)
        }

        let samplesPtr = pcmRaw.load(fromByteOffset: 0, as: UnsafeMutablePointer<Float>?.self)
        let sampleCount = pcmRaw.load(fromByteOffset: 8, as: size_t.self)
        let sampleRateU32 = pcmRaw.load(fromByteOffset: 16, as: UInt32.self)
        let channelsU32 = pcmRaw.load(fromByteOffset: 20, as: UInt32.self)

        let channelCount = Int(channelsU32)
        let sampleRate = Double(sampleRateU32)
        guard let samplesPtr,
              sampleCount > 0,
              sampleRate > 0,
              channelCount == 1 || channelCount == 2 else {
            throw EngineBridgeError.ffiError("ursula_engine_synthesize_pcm_v2 returned an empty or invalid PCM buffer")
        }

        let frameCount = sampleCount / channelCount
        guard frameCount > 0 else {
            throw EngineBridgeError.ffiError("ursula_engine_synthesize_pcm_v2 returned zero audio frames")
        }

        let usableCount = frameCount * channelCount
        let quality = verifyPcmPointer(
            samplesPtr: UnsafePointer(samplesPtr),
            sampleCount: usableCount,
            sampleRate: sampleRateU32,
            channels: channelsU32
        )
        let copied = Array(UnsafeBufferPointer(start: samplesPtr, count: usableCount))

        return FFIPcmPayload(
            interleaved: copied,
            frameCount: frameCount,
            sampleRate: sampleRate,
            channelCount: channelCount,
            reloaded: reloaded,
            physicsSculpted: physicsPreset != .neutral,
            usedDirectNoteAPI: mode == Self.modePlayNote,
            usedV2API: true,
            quality: quality
        )
    }

    func singPcm(
        flowPath: String,
        vocoderPath: String,
        singerID: UInt32,
        lyrics: String,
        midiCSV: String,
        tempo: Float,
        sliders: ExpressionSliders,
        cleanStudio: Float,
        seed: UInt64,
        doubleTrack: Bool,
        refineSteps: Int32,
        phaseModNoise: Bool,
        carrierMode: CarrierMode,
        shellPath: String?,
        presetID: String?,
        prompt: String?,
        physicsPreset: PhysicsPreset
    ) throws -> FFIPcmPayload? {
        if let v2Payload = try synthesizePcmV2(
            flowPath: flowPath,
            vocoderPath: vocoderPath,
            mode: Self.modeSingLyrics,
            singerID: singerID,
            lyrics: lyrics,
            midiCSV: midiCSV,
            phonemesScore: nil,
            vowel: nil,
            lang: nil,
            tempo: tempo,
            midiNote: 60.0,
            durSec: 0.0,
            sliders: sliders,
            cleanStudio: cleanStudio,
            seed: seed,
            doubleTrack: doubleTrack,
            refineSteps: refineSteps,
            phaseModNoise: phaseModNoise,
            carrierMode: carrierMode,
            physicsPreset: physicsPreset,
            shellPath: shellPath,
            presetID: presetID,
            prompt: prompt
        ) {
            return v2Payload
        }

        guard canSingPcmInProcess(physicsPreset: physicsPreset),
              let singPcm = fnSingPcm,
              let freePcm = fnFreePcm else {
            return nil
        }

        let (engine, reloaded) = try ensureEngine(flowPath: flowPath, vocoderPath: vocoderPath)
        var errBuf = [CChar](repeating: 0, count: 1024)
        // Exact C ABI layout of UrsulaPcmBuffer:
        // offset 0:  float* samples (8 bytes)
        // offset 8:  size_t sample_count (8 bytes)
        // offset 16: uint32_t sample_rate (4 bytes)
        // offset 20: uint32_t channels (4 bytes)
        let pcmRaw = UnsafeMutableRawPointer.allocate(byteCount: 24, alignment: 8)
        pcmRaw.initializeMemory(as: UInt8.self, repeating: 0, count: 24)
        defer {
            freePcm(pcmRaw)
            pcmRaw.deallocate()
        }

        let status: Int32 = lyrics.withCString { lyricsPtr in
            midiCSV.withCString { midiPtr in
                Self.withOptionalCString(shellPath) { shellPtr in
                    Self.withOptionalCString(presetID) { presetPtr in
                        Self.withOptionalCString(prompt) { promptPtr in
                            errBuf.withUnsafeMutableBufferPointer { errPtr in
                                singPcm(
                                    engine,
                                    singerID,
                                    lyricsPtr,
                                    midiPtr,
                                    tempo,
                                    Float(sliders.breath),
                                    Float(sliders.tension),
                                    cleanStudio,
                                    Float(sliders.chest),
                                    Float(sliders.air),
                                    Float(sliders.brightness),
                                    Float(sliders.fry),
                                    seed,
                                    doubleTrack ? 1 : 0,
                                    refineSteps,
                                    shellPtr,
                                    presetPtr,
                                    promptPtr,
                                    pcmRaw,
                                    errPtr.baseAddress,
                                    errPtr.count
                                )
                            }
                        }
                    }
                }
            }
        }

        guard status == Self.statusOK else {
            let msg = Self.decodeCString(errBuf)
            throw EngineBridgeError.ffiError(msg.isEmpty ? "PCM synthesis failed (code \(status))" : msg)
        }

        let samplesPtr = pcmRaw.load(fromByteOffset: 0, as: UnsafeMutablePointer<Float>?.self)
        let sampleCount = pcmRaw.load(fromByteOffset: 8, as: size_t.self)
        let sampleRateU32 = pcmRaw.load(fromByteOffset: 16, as: UInt32.self)
        let channelsU32 = pcmRaw.load(fromByteOffset: 20, as: UInt32.self)

        let channelCount = Int(channelsU32)
        let sampleRate = Double(sampleRateU32)
        guard let samplesPtr,
              sampleCount > 0,
              sampleRate > 0,
              channelCount == 1 || channelCount == 2 else {
            throw EngineBridgeError.ffiError("ursula_engine_sing_pcm returned an empty or invalid PCM buffer")
        }

        let frameCount = sampleCount / channelCount
        guard frameCount > 0 else {
            throw EngineBridgeError.ffiError("ursula_engine_sing_pcm returned zero audio frames")
        }

        let usableCount = frameCount * channelCount
        var didSculpt = false
        if physicsPreset != .neutral {
            guard let sculptFn = fnPhysicsSculptPcm else {
                return nil
            }
            var sculptErrBuf = [CChar](repeating: 0, count: 1024)
            let sculptStatus: Int32 = physicsPreset.rawValue.withCString { presetPtr in
                sculptErrBuf.withUnsafeMutableBufferPointer { errPtr in
                    sculptFn(
                        samplesPtr,
                        usableCount,
                        sampleRateU32,
                        channelsU32,
                        presetPtr,
                        errPtr.baseAddress,
                        errPtr.count
                    )
                }
            }
            guard sculptStatus == Self.statusOK else {
                let msg = Self.decodeCString(sculptErrBuf)
                throw EngineBridgeError.ffiError(
                    msg.isEmpty ? "physics sculpt failed (code \(sculptStatus))" : msg
                )
            }
            didSculpt = true
        }

        let quality = verifyPcmPointer(
            samplesPtr: UnsafePointer(samplesPtr),
            sampleCount: usableCount,
            sampleRate: sampleRateU32,
            channels: channelsU32
        )
        let copied = Array(UnsafeBufferPointer(start: samplesPtr, count: usableCount))
        return FFIPcmPayload(
            interleaved: copied,
            frameCount: frameCount,
            sampleRate: sampleRate,
            channelCount: channelCount,
            reloaded: reloaded,
            physicsSculpted: didSculpt,
            usedDirectNoteAPI: false,
            usedV2API: false,
            quality: quality
        )
    }

    func playNotePcm(
        flowPath: String,
        vocoderPath: String,
        singerID: UInt32,
        vowel: String,
        midi: Int,
        durSec: Float,
        sliders: ExpressionSliders,
        cleanStudio: Float,
        seed: UInt64,
        doubleTrack: Bool,
        refineSteps: Int32,
        phaseModNoise: Bool,
        carrierMode: CarrierMode,
        shellPath: String?,
        presetID: String?,
        prompt: String?,
        physicsPreset: PhysicsPreset
    ) throws -> FFIPcmPayload? {
        guard ensureLoaded(), let freePcm = fnFreePcm else {
            return nil
        }

        let activeVowel = UrsulaEngineBridge.normalizePlayNotePhoneme(vowel)

        if let v2Payload = try synthesizePcmV2(
            flowPath: flowPath,
            vocoderPath: vocoderPath,
            mode: Self.modePlayNote,
            singerID: singerID,
            lyrics: nil,
            midiCSV: nil,
            phonemesScore: nil,
            vowel: activeVowel,
            lang: nil,
            tempo: 120.0,
            midiNote: Float(midi),
            durSec: durSec,
            sliders: sliders,
            cleanStudio: cleanStudio,
            seed: seed,
            doubleTrack: doubleTrack,
            refineSteps: refineSteps,
            phaseModNoise: phaseModNoise,
            carrierMode: carrierMode,
            physicsPreset: physicsPreset,
            shellPath: shellPath,
            presetID: presetID,
            prompt: prompt
        ) {
            return v2Payload
        }

        if let playNote = fnPlayNotePcm {
            let (engine, reloaded) = try ensureEngine(flowPath: flowPath, vocoderPath: vocoderPath)
            var errBuf = [CChar](repeating: 0, count: 1024)
            let pcmRaw = UnsafeMutableRawPointer.allocate(byteCount: 24, alignment: 8)
            pcmRaw.initializeMemory(as: UInt8.self, repeating: 0, count: 24)
            defer {
                freePcm(pcmRaw)
                pcmRaw.deallocate()
            }

            let status: Int32 = activeVowel.withCString { vowelPtr in
                Self.withOptionalCString(shellPath) { shellPtr in
                    Self.withOptionalCString(presetID) { presetPtr in
                        Self.withOptionalCString(prompt) { promptPtr in
                            errBuf.withUnsafeMutableBufferPointer { errPtr in
                                playNote(
                                    engine,
                                    singerID,
                                    vowelPtr,
                                    Float(midi),
                                    durSec,
                                    Float(sliders.breath),
                                    Float(sliders.tension),
                                    cleanStudio,
                                    Float(sliders.chest),
                                    Float(sliders.air),
                                    Float(sliders.brightness),
                                    Float(sliders.fry),
                                    seed,
                                    doubleTrack ? 1 : 0,
                                    refineSteps,
                                    shellPtr,
                                    presetPtr,
                                    promptPtr,
                                    pcmRaw,
                                    errPtr.baseAddress,
                                    errPtr.count
                                )
                            }
                        }
                    }
                }
            }

            guard status == Self.statusOK else {
                let msg = Self.decodeCString(errBuf)
                throw EngineBridgeError.ffiError(msg.isEmpty ? "Live note synthesis failed (code \(status))" : msg)
            }

            let samplesPtr = pcmRaw.load(fromByteOffset: 0, as: UnsafeMutablePointer<Float>?.self)
            let sampleCount = pcmRaw.load(fromByteOffset: 8, as: size_t.self)
            let sampleRateU32 = pcmRaw.load(fromByteOffset: 16, as: UInt32.self)
            let channelsU32 = pcmRaw.load(fromByteOffset: 20, as: UInt32.self)

            let channelCount = Int(channelsU32)
            let sampleRate = Double(sampleRateU32)
            guard let samplesPtr,
                  sampleCount > 0,
                  sampleRate > 0,
                  channelCount == 1 || channelCount == 2 else {
                throw EngineBridgeError.ffiError("ursula_engine_play_note_pcm returned an empty or invalid PCM buffer")
            }

            let frameCount = sampleCount / channelCount
            guard frameCount > 0 else {
                throw EngineBridgeError.ffiError("ursula_engine_play_note_pcm returned zero audio frames")
            }

            let usableCount = frameCount * channelCount
            var didSculpt = false
            if physicsPreset != .neutral, let sculptFn = fnPhysicsSculptPcm {
                var sculptErrBuf = [CChar](repeating: 0, count: 1024)
                let sculptStatus: Int32 = physicsPreset.rawValue.withCString { presetPtr in
                    sculptErrBuf.withUnsafeMutableBufferPointer { errPtr in
                        sculptFn(
                            samplesPtr,
                            usableCount,
                            sampleRateU32,
                            channelsU32,
                            presetPtr,
                            errPtr.baseAddress,
                            errPtr.count
                        )
                    }
                }
                guard sculptStatus == Self.statusOK else {
                    let msg = Self.decodeCString(sculptErrBuf)
                    throw EngineBridgeError.ffiError(
                        msg.isEmpty ? "physics sculpt failed (code \(sculptStatus))" : msg
                    )
                }
                didSculpt = true
            }

            let quality = verifyPcmPointer(
                samplesPtr: UnsafePointer(samplesPtr),
                sampleCount: usableCount,
                sampleRate: sampleRateU32,
                channels: channelsU32
            )
            let copied = Array(UnsafeBufferPointer(start: samplesPtr, count: usableCount))
            return FFIPcmPayload(
                interleaved: copied,
                frameCount: frameCount,
                sampleRate: sampleRate,
                channelCount: channelCount,
                reloaded: reloaded,
                physicsSculpted: didSculpt,
                usedDirectNoteAPI: true,
                usedV2API: false,
                quality: quality
            )
        }

        // Fallback to 1-note singPcm when ursula_engine_play_note_pcm is not yet exported.
        let fallbackPhysics: PhysicsPreset = (physicsPreset != .neutral && fnPhysicsSculptPcm != nil) ? physicsPreset : .neutral
        return try singPcm(
            flowPath: flowPath,
            vocoderPath: vocoderPath,
            singerID: singerID,
            lyrics: activeVowel,
            midiCSV: String(midi),
            tempo: 120.0,
            sliders: sliders,
            cleanStudio: cleanStudio,
            seed: seed,
            doubleTrack: doubleTrack,
            refineSteps: refineSteps,
            phaseModNoise: phaseModNoise,
            carrierMode: carrierMode,
            shellPath: shellPath,
            presetID: presetID,
            prompt: prompt,
            physicsPreset: fallbackPhysics
        )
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
        doubleTrack: Bool,
        physicsPreset: PhysicsPreset
    ) throws -> FFISingOutcome? {
        guard canSingInProcess(sliders: sliders, doubleTrack: doubleTrack, physicsPreset: physicsPreset) else {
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

    private enum ActivePlaybackMode {
        case none
        case pcmEngine
        case wavPlayer
    }

    @Published var selectedPreset: UrsulaPreset?
    @Published var selectedVocoder: VocoderKind = .omniEcho
    @Published var selectedPhysics: PhysicsPreset = .neutral
    @Published var tempo: Double = 120.0
    @Published var selectedCarrier: CarrierMode = .modelDefault
    @Published var phaseModNoise: Bool = false
    @Published var sliders: ExpressionSliders = ExpressionSliders()
    @Published var activeShell: ClonedShellInfo?

    @Published private(set) var isSynthesizing: Bool = false
    @Published private(set) var isCloning: Bool = false
    @Published private(set) var isCompilingPrompt: Bool = false

    @Published private(set) var statusText: String = "READY · 48 kHz PURE RUST"
    @Published private(set) var lastRTF: Double?
    @Published private(set) var lastMatchedRules: [String] = []
    @Published private(set) var lastRenderedWAV: URL?
    @Published private(set) var hasPlayableAudio: Bool = false
    @Published private(set) var isDiskFreePCM: Bool = false
    @Published private(set) var errorBanner: String?
    @Published var lastQuality: PCMQualityReport?
    @Published var activeVoiceCount: Int = 0

    // Live AVAudioEngine / AVAudioPlayer transport & 60 Hz meter state
    @Published private(set) var isPlaying: Bool = false
    @Published private(set) var audioLevel: Double = 0.0
    @Published private(set) var currentTime: TimeInterval = 0.0
    @Published private(set) var duration: TimeInterval = 0.0

    private static let polyVoiceCount: Int = 8

    private let executor = ProcessExecutor()
    private let ffi: UrsulaFFIActor
    private var playbackMode: ActivePlaybackMode = .none
    private var audioPlayer: AVAudioPlayer?
    private let audioEngine = AVAudioEngine()
    private let playerNode = AVAudioPlayerNode()
    private var isPlayerNodeAttached: Bool = false
    private var connectedFormat: AVAudioFormat?
    private var currentPCMBuffer: AVAudioPCMBuffer?
    private var pcmBaseFrame: AVAudioFramePosition = 0
    private var pcmGeneration: UInt64 = 0
    private var pcmIsPaused: Bool = false
    private var pcmNeedsReschedule: Bool = false
    private var meterTimer: Timer?
    private var smoothedLevel: Double = 0.0

    // 8-voice round-robin polyphonic live playback pool attached once to mainMixerNode
    private let liveVoiceNodes: [AVAudioPlayerNode] = (0..<8).map { _ in AVAudioPlayerNode() }
    private var liveVoiceFormats: [AVAudioFormat?] = Array(repeating: nil, count: 8)
    private var liveVoiceGenerations: [UInt64] = Array(repeating: 0, count: 8)
    private var liveVoiceActive: [Bool] = Array(repeating: false, count: 8)
    private var liveVoiceBaseGains: [Float] = Array(repeating: 1.0, count: 8)
    private var liveVoiceBuffers: [AVAudioPCMBuffer?] = Array(repeating: nil, count: 8)
    private var liveVoiceNextSlot: Int = 0
    private var areLiveVoicesAttached: Bool = false
    private var liveStopEpoch: UInt64 = 0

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

        if let envRoot = ProcessInfo.processInfo.environment["URSULA_ROOT"], !envRoot.isEmpty {
            candidates.insert(URL(fileURLWithPath: envRoot, isDirectory: true), at: 0)
        }
        if let resURL = Bundle.main.resourceURL {
            candidates.append(resURL)
        }
        let homeURL = URL(fileURLWithPath: NSHomeDirectory(), isDirectory: true)
        candidates.append(homeURL.appendingPathComponent("Library/Application Support/Ursula", isDirectory: true))
        candidates.append(homeURL.appendingPathComponent("Projects/ursula", isDirectory: true))

        for dir in candidates {
            if fm.fileExists(atPath: dir.appendingPathComponent(marker).path) {
                return dir
            }
        }
        return URL(fileURLWithPath: fm.currentDirectoryPath, isDirectory: true)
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

    // MARK: - Synthesize 48 kHz Audio (Zero-Disk PCM FFI + WAV / CLI Fallbacks)

    @discardableResult
    func synthesize(
        lyrics: String,
        midiCSV: String,
        prompt: String = "",
        doubleTrack: Bool = false,
        seed: UInt64 = 0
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

        let trimmedPrompt = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        let activeSliders = sliders
        let activePresetID = activeShell == nil ? preset?.id : nil
        let activeShellPath = activeShell?.shellPath
        let activePhysics = selectedPhysics
        let activeTempo = Float(min(max(tempo, 40.0), 220.0))
        let activeCarrier = selectedCarrier
        let activePhaseMod = phaseModNoise

        let willUsePCM = await ffi.canSingPcmInProcess(physicsPreset: activePhysics)
        let willUseFFIWav: Bool
        if willUsePCM {
            willUseFFIWav = false
        } else {
            willUseFFIWav = await ffi.canSingInProcess(
                sliders: activeSliders,
                doubleTrack: doubleTrack,
                physicsPreset: activePhysics,
                carrierMode: activeCarrier,
                phaseModNoise: activePhaseMod
            )
        }
        if !willUsePCM && !willUseFFIWav {
            guard fm.isExecutableFile(atPath: binaryURL.path) else {
                errorBanner = EngineBridgeError.binaryNotFound(binaryURL.path).localizedDescription
                return nil
            }
        }

        isSynthesizing = true
        errorBanner = nil
        if willUsePCM {
            if activePhysics != .neutral {
                statusText = "RENDERING · \(selectedVocoder.shortLabel) · \(activePhysics.shortLabel) · FFI v2…"
            } else {
                statusText = "RENDERING · \(selectedVocoder.shortLabel) · FFI v2…"
            }
        } else if willUseFFIWav {
            statusText = "RENDERING · \(selectedVocoder.shortLabel) · FFI…"
        } else if activePhysics != .neutral {
            statusText = "RENDERING · \(selectedVocoder.shortLabel) · \(activePhysics.shortLabel)…"
        } else {
            statusText = "RENDERING · \(selectedVocoder.shortLabel)…"
        }

        let start = CFAbsoluteTimeGetCurrent()
        do {
            // 1. Primary path: Zero-disk in-RAM PCM v2 streaming (tempo, carrier, phase-mod, physics, prompt)
            if willUsePCM,
               let payload = try await ffi.singPcm(
                   flowPath: flowURL.path,
                   vocoderPath: vocoderURL.path,
                   singerID: UInt32(max(voiceID, 0)),
                   lyrics: trimmedLyrics,
                   midiCSV: trimmedMidi,
                   tempo: activeTempo,
                   sliders: activeSliders,
                   cleanStudio: 1.0,
                   seed: seed,
                   doubleTrack: doubleTrack,
                   refineSteps: 0,
                   phaseModNoise: activePhaseMod,
                   carrierMode: activeCarrier,
                   shellPath: activeShellPath,
                   presetID: activePresetID,
                   prompt: trimmedPrompt.isEmpty ? nil : trimmedPrompt,
                   physicsPreset: activePhysics
               ) {
                let elapsed = CFAbsoluteTimeGetCurrent() - start
                let audioDuration = try loadAndPlayPCM(payload: payload)
                let rtf = audioDuration > 0.001 ? elapsed / audioDuration : 0.0

                self.lastRenderedWAV = nil
                self.hasPlayableAudio = true
                self.isDiskFreePCM = true
                self.lastRTF = rtf
                if let quality = payload.quality {
                    self.lastQuality = quality
                }
                let apiTag = payload.usedV2API ? "FFI v2" : "FFI PCM"
                let carrierSuffix = activeCarrier != .modelDefault ? " · \(activeCarrier.pillLabel)" : ""
                if payload.physicsSculpted {
                    self.statusText = String(
                        format: "%.2fx RTF · %@ · %@%@ · %@ · 0ms disk-free",
                        rtf,
                        selectedVocoder.shortLabel,
                        activePhysics.shortLabel,
                        carrierSuffix,
                        apiTag
                    )
                } else {
                    self.statusText = String(
                        format: "%.2fx RTF · %@%@ · %@ · 0ms disk-free",
                        rtf,
                        selectedVocoder.shortLabel,
                        carrierSuffix,
                        apiTag
                    )
                }
                self.isSynthesizing = false

                return SynthesisResult(
                    wavURL: nil,
                    elapsedSec: elapsed,
                    audioDurationSec: audioDuration,
                    rtf: rtf,
                    vocoder: selectedVocoder,
                    usedPCMStream: true
                )
            }

            // 2. Fallback paths: ursula_engine_sing_wav_ex or CLI `ursula sing`
            let outDir = fm.temporaryDirectory.appendingPathComponent("ursula-glass-renders", isDirectory: true)
            try? fm.createDirectory(at: outDir, withIntermediateDirectories: true)
            let outWAV = outDir.appendingPathComponent("ursula_\(Int(Date().timeIntervalSince1970 * 1000)).wav")

            var usedFFIWav = false
            if willUseFFIWav,
               let _ = try await ffi.singWav(
                   flowPath: flowURL.path,
                   vocoderPath: vocoderURL.path,
                   singerID: UInt32(max(voiceID, 0)),
                   lyrics: trimmedLyrics,
                   midiCSV: trimmedMidi,
                   tempo: activeTempo,
                   sliders: activeSliders,
                   cleanStudio: 1.0,
                   shellPath: activeShellPath,
                   presetID: activePresetID,
                   prompt: trimmedPrompt.isEmpty ? nil : trimmedPrompt,
                   outWavPath: outWAV.path,
                   doubleTrack: doubleTrack,
                   physicsPreset: activePhysics
               ) {
                usedFFIWav = true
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
                    "--tempo", String(format: "%.1f", locale: posix, activeTempo),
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

                if activeCarrier != .modelDefault {
                    args.append(contentsOf: ["--carrier", activeCarrier.rawValue])
                }

                if activePhaseMod {
                    args.append("--phase-mod-noise")
                }

                if activePhysics != .neutral {
                    args.append(contentsOf: ["--physics", activePhysics.rawValue])
                }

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
            self.hasPlayableAudio = true
            self.isDiskFreePCM = false
            self.lastRTF = rtf
            if usedFFIWav {
                self.statusText = String(format: "%.2fx RTF · %@ · FFI · 0ms reload", rtf, selectedVocoder.shortLabel)
            } else if activePhysics != .neutral {
                self.statusText = String(format: "%.2fx RTF · %@ · %@ · %.2fs", rtf, selectedVocoder.shortLabel, activePhysics.shortLabel, audioDuration)
            } else {
                self.statusText = String(format: "%.2fx RTF · %@ · %.2fs", rtf, selectedVocoder.shortLabel, audioDuration)
            }
            self.isSynthesizing = false

            return SynthesisResult(
                wavURL: outWAV,
                elapsedSec: elapsed,
                audioDurationSec: audioDuration,
                rtf: rtf,
                vocoder: selectedVocoder,
                usedPCMStream: false
            )
        } catch {
            self.isSynthesizing = false
            self.errorBanner = error.localizedDescription
            self.statusText = "RENDER FAILED"
            return nil
        }
    }

    // MARK: - 8-Voice Polyphonic Live Keyboard / CoreMIDI Zero-Disk Note Audition

    func playLiveNote(midi: Int, vowel: String = "aa", velocity: Int = 100, prompt: String = "") {
        let clampedMidi = min(max(midi, 21), 108)
        let clampedVelocity = min(max(velocity, 1), 127)
        let activeVowel = UrsulaEngineBridge.normalizePlayNotePhoneme(vowel)

        let fm = FileManager.default
        let preset = selectedPreset
        let voiceID = preset?.voiceID ?? 0
        let flowModelName = preset?.modelFile ?? (voiceID >= 22 ? "ursula_flow2_29.bin" : "ursula_flow2_22.bin")
        let flowURL = repoRoot.appendingPathComponent("models/\(flowModelName)")
        let vocoderURL = repoRoot.appendingPathComponent(selectedVocoder.modelRelativePath)

        guard fm.fileExists(atPath: flowURL.path) else {
            errorBanner = EngineBridgeError.modelNotFound(flowURL.path).localizedDescription
            return
        }
        guard fm.fileExists(atPath: vocoderURL.path) else {
            errorBanner = EngineBridgeError.modelNotFound(vocoderURL.path).localizedDescription
            return
        }

        // Subtle MIDI velocity -> vocal tension modulation (centered around default mouse velocity 100).
        var noteSliders = sliders
        let velDelta = (Double(clampedVelocity) - 100.0) / 100.0
        noteSliders.tension = min(max(noteSliders.tension + velDelta * 0.22, -1.0), 1.0)

        let activePresetID = activeShell == nil ? preset?.id : nil
        let activeShellPath = activeShell?.shellPath
        let activePhysics = selectedPhysics
        let activeCarrier = selectedCarrier
        let activePhaseMod = phaseModNoise
        let trimmedPrompt = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        let vocoderShort = selectedVocoder.shortLabel
        let epoch = liveStopEpoch

        errorBanner = nil

        // Polyphonic: launch an independent Task without cancelling prior ringing notes!
        Task { [weak self] in
            guard let self else { return }
            let start = CFAbsoluteTimeGetCurrent()
            do {
                guard let payload = try await self.ffi.playNotePcm(
                    flowPath: flowURL.path,
                    vocoderPath: vocoderURL.path,
                    singerID: UInt32(max(voiceID, 0)),
                    vowel: activeVowel,
                    midi: clampedMidi,
                    durSec: 0.72,
                    sliders: noteSliders,
                    cleanStudio: 1.0,
                    seed: 0,
                    doubleTrack: false,
                    refineSteps: 0,
                    phaseModNoise: activePhaseMod,
                    carrierMode: activeCarrier,
                    shellPath: activeShellPath,
                    presetID: activePresetID,
                    prompt: trimmedPrompt.isEmpty ? nil : trimmedPrompt,
                    physicsPreset: activePhysics
                ) else {
                    guard self.liveStopEpoch == epoch else { return }
                    self.errorBanner = "Live note audition requires libursula_engine.dylib with PCM export."
                    return
                }

                guard self.liveStopEpoch == epoch else { return }
                let elapsedMs = (CFAbsoluteTimeGetCurrent() - start) * 1000.0
                _ = try self.playPolyLivePCM(payload: payload, velocity: clampedVelocity)
                self.lastRenderedWAV = nil
                self.hasPlayableAudio = true
                self.isDiskFreePCM = true
                if let quality = payload.quality {
                    self.lastQuality = quality
                }
                let noteLabel = Self.midiToNoteName(clampedMidi)
                let tag = payload.usedV2API ? "POLY v2" : (payload.usedDirectNoteAPI ? "LIVE NOTE" : "LIVE PCM")
                let physSuffix = payload.physicsSculpted ? " · \(activePhysics.shortLabel)" : ""
                let carrierSuffix = activeCarrier != .modelDefault ? " · \(activeCarrier.pillLabel)" : ""
                self.statusText = String(
                    format: "%@ · %@ (%d · v%d) · '%@' · %.0f ms · %@%@%@",
                    tag,
                    noteLabel,
                    clampedMidi,
                    clampedVelocity,
                    activeVowel,
                    elapsedMs,
                    vocoderShort,
                    carrierSuffix,
                    physSuffix
                )
            } catch {
                guard self.liveStopEpoch == epoch else { return }
                self.errorBanner = error.localizedDescription
                self.statusText = "LIVE NOTE FAILED"
            }
        }
    }

    // MARK: - Pure Swift 44-Byte RIFF PCM16 WAV Export

    @discardableResult
    func exportCurrentBufferToWAV(url: URL) throws -> Int {
        errorBanner = nil

        if let buffer = currentPCMBuffer, let channelData = buffer.floatChannelData {
            let frameCount = Int(buffer.frameLength)
            let channelCount = Int(buffer.format.channelCount)
            let sampleRate = UInt32(buffer.format.sampleRate.rounded())

            guard frameCount > 0, channelCount == 1 || channelCount == 2, sampleRate > 0 else {
                let err = EngineBridgeError.exportError("RAM PCM buffer is empty or has an unsupported format.")
                errorBanner = err.localizedDescription
                throw err
            }

            let bytesPerSample: UInt32 = 2
            let totalSamples = frameCount * channelCount
            let dataByteCount = UInt32(totalSamples) * bytesPerSample
            let riffChunkSize = UInt32(36) &+ dataByteCount
            let byteRate = sampleRate * UInt32(channelCount) * bytesPerSample
            let blockAlign = UInt16(channelCount) * UInt16(bytesPerSample)
            let bitsPerSample: UInt16 = 16

            var wavData = Data(capacity: 44 + Int(dataByteCount))
            // RIFF header (44 bytes)
            wavData.append(contentsOf: [0x52, 0x49, 0x46, 0x46]) // "RIFF"
            Self.appendLittleEndian(riffChunkSize, to: &wavData)
            wavData.append(contentsOf: [0x57, 0x41, 0x56, 0x45]) // "WAVE"
            wavData.append(contentsOf: [0x66, 0x6D, 0x74, 0x20]) // "fmt "
            Self.appendLittleEndian(UInt32(16), to: &wavData)    // Subchunk1Size (PCM)
            Self.appendLittleEndian(UInt16(1), to: &wavData)     // AudioFormat = 1 (PCM)
            Self.appendLittleEndian(UInt16(channelCount), to: &wavData)
            Self.appendLittleEndian(sampleRate, to: &wavData)
            Self.appendLittleEndian(byteRate, to: &wavData)
            Self.appendLittleEndian(blockAlign, to: &wavData)
            Self.appendLittleEndian(bitsPerSample, to: &wavData)
            wavData.append(contentsOf: [0x64, 0x61, 0x74, 0x61]) // "data"
            Self.appendLittleEndian(dataByteCount, to: &wavData)

            // Interleaved signed 16-bit PCM payload
            var pcm16 = [Int16](repeating: 0, count: totalSamples)
            var outIdx = 0
            for frame in 0..<frameCount {
                for ch in 0..<channelCount {
                    let s = channelData[ch][frame]
                    let clamped: Float
                    if s.isFinite {
                        clamped = min(max(s, -1.0), 1.0)
                    } else {
                        clamped = 0.0
                    }
                    let scaled = clamped >= 0 ? clamped * 32767.0 : clamped * 32768.0
                    pcm16[outIdx] = Int16(scaled.rounded()).littleEndian
                    outIdx += 1
                }
            }
            pcm16.withUnsafeBytes { rawBytes in
                wavData.append(contentsOf: rawBytes)
            }

            do {
                try wavData.write(to: url, options: .atomic)
            } catch {
                let wrapped = EngineBridgeError.exportError(error.localizedDescription)
                errorBanner = wrapped.localizedDescription
                throw wrapped
            }

            statusText = String(
                format: "EXPORTED WAV · %@ (%.1f KB)",
                url.lastPathComponent,
                Double(wavData.count) / 1024.0
            )
            return wavData.count
        }

        if let existingWAV = lastRenderedWAV {
            let fm = FileManager.default
            guard fm.fileExists(atPath: existingWAV.path) else {
                let err = EngineBridgeError.exportError("Rendered WAV file no longer exists on disk.")
                errorBanner = err.localizedDescription
                throw err
            }
            do {
                if existingWAV.standardizedFileURL != url.standardizedFileURL {
                    if fm.fileExists(atPath: url.path) {
                        try fm.removeItem(at: url)
                    }
                    try fm.copyItem(at: existingWAV, to: url)
                }
                let attrs = try fm.attributesOfItem(atPath: url.path)
                let size = (attrs[.size] as? Int) ?? 0
                statusText = String(
                    format: "EXPORTED WAV · %@ (%.1f KB)",
                    url.lastPathComponent,
                    Double(size) / 1024.0
                )
                return size
            } catch {
                let wrapped = EngineBridgeError.exportError(error.localizedDescription)
                errorBanner = wrapped.localizedDescription
                throw wrapped
            }
        }

        let err = EngineBridgeError.exportError("No synthesized audio buffer available to export.")
        errorBanner = err.localizedDescription
        throw err
    }

    /// Maps friendly vowel labels (`ee`, `oh`, `oo`, `la`) to Ursula's canonical 42-phoneme ARPAbet.
    nonisolated static func normalizePlayNotePhoneme(_ raw: String) -> String {
        let clean = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        switch clean {
        case "": return "aa"
        case "ee": return "iy"
        case "oh": return "ow"
        case "oo": return "uw"
        case "la": return "l aa"
        default: return clean
        }
    }

    // MARK: - OpenSing .oscore YAML / JSON Importer

    func importOscoreFile(url: URL) throws -> OscoreImportResult {
        errorBanner = nil
        let rawText: String
        do {
            rawText = try String(contentsOf: url, encoding: .utf8)
        } catch {
            let wrapped = EngineBridgeError.oscoreError("Could not read file: \(error.localizedDescription)")
            errorBanner = wrapped.localizedDescription
            throw wrapped
        }

        let cleanText = rawText.hasPrefix("\u{FEFF}") ? String(rawText.dropFirst()) : rawText
        let trimmed = cleanText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            let err = EngineBridgeError.oscoreError("Score file is empty.")
            errorBanner = err.localizedDescription
            throw err
        }

        do {
            let result: OscoreImportResult
            if trimmed.hasPrefix("{") {
                result = try Self.parseJSONOscore(text: trimmed, fallbackTitle: url.deletingPathExtension().lastPathComponent)
            } else {
                result = try Self.parseYAMLOscore(text: cleanText, fallbackTitle: url.deletingPathExtension().lastPathComponent)
            }
            if let bpm = result.bpm {
                statusText = String(
                    format: "LOADED .OSCORE · %@ (%d NOTES · %.0f BPM)",
                    result.title.uppercased(),
                    result.noteCount,
                    bpm
                )
            } else {
                statusText = "LOADED .OSCORE · \(result.title.uppercased()) (\(result.noteCount) NOTES)"
            }
            return result
        } catch {
            errorBanner = error.localizedDescription
            throw error
        }
    }

    private static func parseJSONOscore(text: String, fallbackTitle: String) throws -> OscoreImportResult {
        guard let data = text.data(using: .utf8),
              let root = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw EngineBridgeError.oscoreError("Invalid JSON structure in .oscore file.")
        }

        let title = (root["title"] as? String).flatMap { $0.isEmpty ? nil : $0 } ?? fallbackTitle
        let bpm = (root["bpm"] as? NSNumber)?.doubleValue

        var selectedTrackName = "lead"
        var extracted: [(midi: Int, lyric: String)] = []

        if let tracks = root["tracks"] as? [[String: Any]] {
            // Prefer track named "lead" if it has notes; otherwise first track with notes.
            let orderedTracks = tracks.sorted { lhs, rhs in
                let lLead = ((lhs["name"] as? String)?.lowercased() == "lead")
                let rLead = ((rhs["name"] as? String)?.lowercased() == "lead")
                if lLead != rLead { return lLead }
                return false
            }

            for track in orderedTracks {
                let notes = extractJSONTrackNotes(track)
                if !notes.isEmpty {
                    selectedTrackName = (track["name"] as? String) ?? "lead"
                    extracted = notes
                    break
                }
            }
        }

        if extracted.isEmpty, let rootNotes = root["notes"] as? [Any] {
            extracted = extractJSONNoteArray(rootNotes)
        }

        return try buildOscoreResult(title: title, trackName: selectedTrackName, notes: extracted, bpm: bpm)
    }

    private static func extractJSONTrackNotes(_ track: [String: Any]) -> [(midi: Int, lyric: String)] {
        var out: [(midi: Int, lyric: String)] = []
        if let phrases = track["phrases"] as? [[String: Any]] {
            for phrase in phrases {
                if let notes = phrase["notes"] as? [Any] {
                    out.append(contentsOf: extractJSONNoteArray(notes))
                }
            }
        }
        if out.isEmpty, let notes = track["notes"] as? [Any] {
            out.append(contentsOf: extractJSONNoteArray(notes))
        }
        return out
    }

    private static func extractJSONNoteArray(_ items: [Any]) -> [(midi: Int, lyric: String)] {
        var out: [(midi: Int, lyric: String)] = []
        for item in items {
            if let arr = item as? [Any], arr.count >= 4 {
                let pitchVal = arr[2]
                let lyricVal = arr[3]
                if let midi = parsePitchValue(pitchVal) {
                    let lyric = (lyricVal as? String) ?? "\(lyricVal)"
                    out.append((midi: midi, lyric: lyric))
                }
            } else if let dict = item as? [String: Any] {
                let pitchVal = dict["pitch"] ?? dict["midi"] ?? dict["note"]
                let lyric = (dict["lyric"] as? String) ?? (dict["text"] as? String) ?? ""
                if let pitchVal, let midi = parsePitchValue(pitchVal) {
                    out.append((midi: midi, lyric: lyric))
                }
            }
        }
        return out
    }

    private static func parseYAMLOscore(text: String, fallbackTitle: String) throws -> OscoreImportResult {
        var title = fallbackTitle
        var bpm: Double?
        var currentTrackName = "lead"
        var selectedTrackName = "lead"
        var trackCount = 0
        var inTracks = false
        var trackIndent = -1
        var notes: [(midi: Int, lyric: String)] = []

        // State for dict-style YAML notes (`- beat: ... / pitch: ... / lyric: ...`)
        var pendingPitch: Int?
        var pendingLyric: String?
        var insideDictNote = false

        func flushPendingDictNote() {
            if let midi = pendingPitch {
                notes.append((midi: midi, lyric: pendingLyric ?? ""))
            }
            pendingPitch = nil
            pendingLyric = nil
            insideDictNote = false
        }

        let lines = text.components(separatedBy: .newlines)
        for rawLine in lines {
            let cleaned = stripYAMLComment(rawLine)
            let trimmed = cleaned.trimmingCharacters(in: .whitespaces)
            if trimmed.isEmpty { continue }

            let indent = rawLine.prefix(while: { $0 == " " }).count

            if indent == 0 {
                if trimmed.hasPrefix("title:") {
                    let v = unquoteYAML(String(trimmed.dropFirst("title:".count)))
                    if !v.isEmpty { title = v }
                    continue
                }
                if trimmed.hasPrefix("bpm:") {
                    let v = unquoteYAML(String(trimmed.dropFirst("bpm:".count)))
                    bpm = Double(v)
                    continue
                }
                if trimmed == "tracks:" {
                    inTracks = true
                    continue
                }
                if inTracks && !trimmed.hasPrefix("-") {
                    flushPendingDictNote()
                    inTracks = false
                }
            }

            if inTracks && trimmed.hasPrefix("- name:") {
                if trackIndent == -1 || indent <= trackIndent {
                    flushPendingDictNote()
                    if !notes.isEmpty {
                        // Stop after the first populated track so derived/harmony tracks aren't merged in.
                        break
                    }
                    trackIndent = indent
                    trackCount += 1
                    currentTrackName = unquoteYAML(String(trimmed.dropFirst("- name:".count)))
                    selectedTrackName = currentTrackName.isEmpty ? "track_\(trackCount)" : currentTrackName
                    continue
                }
            }

            // Inline array-style note: `- [0.0, 0.5, "A4", "mid"]` or `- [0.0, 0.5, F#4, "-"]`
            if trimmed.hasPrefix("- [") || trimmed.hasPrefix("-[") {
                flushPendingDictNote()
                if let openIdx = trimmed.firstIndex(of: "["),
                   let closeIdx = trimmed.lastIndex(of: "]"),
                   openIdx < closeIdx {
                    let inner = String(trimmed[trimmed.index(after: openIdx)..<closeIdx])
                    let fields = splitYAMLFlowSequence(inner)
                    if fields.count >= 4 {
                        let pitchToken = unquoteYAML(fields[2])
                        let lyricToken = unquoteYAML(fields[3])
                        if let midi = parsePitchString(pitchToken) {
                            notes.append((midi: midi, lyric: lyricToken))
                        }
                    }
                }
                continue
            }

            // Dict-style note entry starting with `- beat:` / `- pitch:` / `- midi:` / `- lyric:`
            if trimmed.hasPrefix("- ") {
                let afterDash = trimmed.dropFirst(2).trimmingCharacters(in: .whitespaces)
                if afterDash.hasPrefix("beat:") || afterDash.hasPrefix("pitch:") || afterDash.hasPrefix("midi:") || afterDash.hasPrefix("lyric:") {
                    flushPendingDictNote()
                    insideDictNote = true
                    applyDictNoteField(afterDash, pendingPitch: &pendingPitch, pendingLyric: &pendingLyric)
                    continue
                } else {
                    flushPendingDictNote()
                }
            } else if insideDictNote {
                applyDictNoteField(trimmed, pendingPitch: &pendingPitch, pendingLyric: &pendingLyric)
            }
        }

        flushPendingDictNote()
        return try buildOscoreResult(title: title, trackName: selectedTrackName, notes: notes, bpm: bpm)
    }

    private static func applyDictNoteField(
        _ fieldLine: String,
        pendingPitch: inout Int?,
        pendingLyric: inout String?
    ) {
        guard let colonIdx = fieldLine.firstIndex(of: ":") else { return }
        let key = fieldLine[..<colonIdx].trimmingCharacters(in: .whitespaces).lowercased()
        let rawVal = String(fieldLine[fieldLine.index(after: colonIdx)...])
        let val = unquoteYAML(rawVal)
        switch key {
        case "pitch", "midi", "note":
            if let midi = parsePitchString(val) {
                pendingPitch = midi
            }
        case "lyric", "text":
            pendingLyric = val
        default:
            break
        }
    }

    private static func buildOscoreResult(
        title: String,
        trackName: String,
        notes: [(midi: Int, lyric: String)],
        bpm: Double?
    ) throws -> OscoreImportResult {
        guard !notes.isEmpty else {
            throw EngineBridgeError.oscoreError("No notes with valid pitches found in .oscore file.")
        }

        let continueSet: Set<String> = ["-", "+", "—", "ー", ""]
        let midiCSV = notes.map { String($0.midi) }.joined(separator: ",")
        let lyricTokens = notes
            .map { $0.lyric.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !continueSet.contains($0) }
        let lyrics = lyricTokens.isEmpty ? "aa" : lyricTokens.joined(separator: " ")

        return OscoreImportResult(
            title: title,
            trackName: trackName,
            lyrics: lyrics,
            midiCSV: midiCSV,
            noteCount: notes.count,
            bpm: bpm
        )
    }

    private static func stripYAMLComment(_ line: String) -> String {
        var inSingle = false
        var inDouble = false
        var escaped = false
        var prevWasSpaceOrStart = true
        var result = ""
        result.reserveCapacity(line.count)

        for ch in line {
            if escaped {
                result.append(ch)
                escaped = false
                prevWasSpaceOrStart = false
                continue
            }
            if inDouble && ch == "\\" {
                result.append(ch)
                escaped = true
                prevWasSpaceOrStart = false
                continue
            }
            if !inDouble && ch == "'" {
                inSingle.toggle()
                result.append(ch)
                prevWasSpaceOrStart = false
                continue
            }
            if !inSingle && ch == "\"" {
                inDouble.toggle()
                result.append(ch)
                prevWasSpaceOrStart = false
                continue
            }
            // Only treat '#' as a YAML comment when outside quotes AND preceded by whitespace (preserves unquoted F#4).
            if !inSingle && !inDouble && ch == "#" && prevWasSpaceOrStart {
                break
            }
            result.append(ch)
            prevWasSpaceOrStart = (ch == " " || ch == "\t")
        }
        return result
    }

    private static func splitYAMLFlowSequence(_ inner: String) -> [String] {
        var fields: [String] = []
        var current = ""
        var inSingle = false
        var inDouble = false
        var escaped = false
        var braceDepth = 0
        var bracketDepth = 0

        for ch in inner {
            if escaped {
                current.append(ch)
                escaped = false
                continue
            }
            if inDouble && ch == "\\" {
                current.append(ch)
                escaped = true
                continue
            }
            if !inDouble && ch == "'" {
                inSingle.toggle()
                current.append(ch)
                continue
            }
            if !inSingle && ch == "\"" {
                inDouble.toggle()
                current.append(ch)
                continue
            }
            if !inSingle && !inDouble {
                if ch == "{" { braceDepth += 1 }
                else if ch == "}" { braceDepth = max(0, braceDepth - 1) }
                else if ch == "[" { bracketDepth += 1 }
                else if ch == "]" { bracketDepth = max(0, bracketDepth - 1) }
                else if ch == "," && braceDepth == 0 && bracketDepth == 0 {
                    fields.append(current.trimmingCharacters(in: .whitespaces))
                    current = ""
                    continue
                }
            }
            current.append(ch)
        }
        let tail = current.trimmingCharacters(in: .whitespaces)
        if !tail.isEmpty {
            fields.append(tail)
        }
        return fields
    }

    private static func unquoteYAML(_ raw: String) -> String {
        let s = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if s.count >= 2 && ((s.hasPrefix("\"") && s.hasSuffix("\"")) || (s.hasPrefix("'") && s.hasSuffix("'"))) {
            return String(s.dropFirst().dropLast())
        }
        return s
    }

    private static func parsePitchValue(_ value: Any) -> Int? {
        if let num = value as? NSNumber {
            let midi = num.intValue
            return (0...127).contains(midi) ? midi : nil
        }
        if let str = value as? String {
            return parsePitchString(str)
        }
        return nil
    }

    static func parsePitchString(_ raw: String) -> Int? {
        let s = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if let direct = Int(s), (0...127).contains(direct) {
            return direct
        }
        let bytes = Array(s.utf8)
        guard bytes.count >= 2 else { return nil }
        let letter = Character(UnicodeScalar(bytes[0])).uppercased()
        let base: Int
        switch letter {
        case "C": base = 0
        case "D": base = 2
        case "E": base = 4
        case "F": base = 5
        case "G": base = 7
        case "A": base = 9
        case "B": base = 11
        default: return nil
        }
        var idx = 1
        var accidental = 0
        if idx < bytes.count {
            if bytes[idx] == UInt8(ascii: "#") {
                accidental = 1
                idx += 1
            } else if bytes[idx] == UInt8(ascii: "b") {
                accidental = -1
                idx += 1
            }
        }
        guard idx < bytes.count,
              let octStr = String(bytes: bytes[idx...], encoding: .utf8),
              let octave = Int(octStr) else {
            return nil
        }
        let midi = (octave + 1) * 12 + base + accidental
        return (0...127).contains(midi) ? midi : nil
    }

    static func midiToNoteName(_ midi: Int) -> String {
        let names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
        let clamped = min(max(midi, 0), 127)
        let octave = (clamped / 12) - 1
        let pc = clamped % 12
        return "\(names[pc])\(octave)"
    }

    private static func appendLittleEndian<T: FixedWidthInteger>(_ value: T, to data: inout Data) {
        var le = value.littleEndian
        withUnsafeBytes(of: &le) { bytes in
            data.append(contentsOf: bytes)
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

    // MARK: - Zero-Disk AVAudioEngine PCM, 8-Voice Polyphonic Pool & 60 Hz Metering

    private func ensureLiveVoicePoolAttached(sampleRate: Double) throws -> AVAudioFormat {
        guard let stereoFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: sampleRate,
            channels: 2,
            interleaved: false
        ) else {
            throw EngineBridgeError.ffiError("failed to create stereo AVAudioFormat for \(Int(sampleRate)) Hz")
        }

        if !areLiveVoicesAttached {
            for idx in 0..<Self.polyVoiceCount {
                let node = liveVoiceNodes[idx]
                audioEngine.attach(node)
                audioEngine.connect(node, to: audioEngine.mainMixerNode, format: stereoFormat)
                liveVoiceFormats[idx] = stereoFormat
            }
            areLiveVoicesAttached = true
        }
        return stereoFormat
    }

    private func makeStereoPCMBuffer(from payload: FFIPcmPayload, format: AVAudioFormat) throws -> AVAudioPCMBuffer {
        guard let buffer = AVAudioPCMBuffer(
            pcmFormat: format,
            frameCapacity: AVAudioFrameCount(payload.frameCount)
        ), let channelData = buffer.floatChannelData else {
            throw EngineBridgeError.ffiError("failed to allocate stereo AVAudioPCMBuffer (\(payload.frameCount) frames)")
        }

        let chCount = payload.channelCount
        let frameCount = payload.frameCount
        payload.interleaved.withUnsafeBufferPointer { srcPtr in
            guard let src = srcPtr.baseAddress else { return }
            if chCount == 1 {
                channelData[0].update(from: src, count: frameCount)
                channelData[1].update(from: src, count: frameCount)
            } else {
                let dstL = channelData[0]
                let dstR = channelData[1]
                for frame in 0..<frameCount {
                    dstL[frame] = src[frame * chCount]
                    dstR[frame] = src[frame * chCount + 1]
                }
            }
        }
        buffer.frameLength = AVAudioFrameCount(frameCount)
        return buffer
    }

    private func allocateLiveVoiceSlot() -> Int {
        for offset in 0..<Self.polyVoiceCount {
            let idx = (liveVoiceNextSlot + offset) % Self.polyVoiceCount
            if !liveVoiceActive[idx] {
                liveVoiceNextSlot = (idx + 1) % Self.polyVoiceCount
                return idx
            }
        }
        let stolen = liveVoiceNextSlot
        liveVoiceNextSlot = (stolen + 1) % Self.polyVoiceCount
        return stolen
    }

    private func rebalanceLiveVoiceGains() {
        let activeCount = liveVoiceActive.reduce(0) { $0 + ($1 ? 1 : 0) }
        self.activeVoiceCount = activeCount
        let n = max(activeCount, 1)
        // Smooth headroom normalization so up to 8 simultaneous chord voices never clip mainMixerNode.
        let polyScale: Float = n == 1 ? 1.0 : Float(1.0 / pow(Double(n), 0.62))
        for idx in 0..<Self.polyVoiceCount where liveVoiceActive[idx] {
            liveVoiceNodes[idx].volume = min(max(liveVoiceBaseGains[idx] * polyScale, 0.05), 1.0)
        }
    }

    @discardableResult
    private func playPolyLivePCM(payload: FFIPcmPayload, velocity: Int) throws -> TimeInterval {
        if let wavPlayer = audioPlayer, wavPlayer.isPlaying {
            wavPlayer.stop()
        }

        let stereoFormat = try ensureLiveVoicePoolAttached(sampleRate: payload.sampleRate)
        let buffer = try makeStereoPCMBuffer(from: payload, format: stereoFormat)

        let slot = allocateLiveVoiceSlot()
        let node = liveVoiceNodes[slot]
        if liveVoiceFormats[slot]?.sampleRate != stereoFormat.sampleRate {
            node.stop()
            audioEngine.disconnectNodeOutput(node)
            audioEngine.connect(node, to: audioEngine.mainMixerNode, format: stereoFormat)
            liveVoiceFormats[slot] = stereoFormat
        }

        liveVoiceGenerations[slot] &+= 1
        let gen = liveVoiceGenerations[slot]
        node.stop()

        let clampedVel = min(max(velocity, 1), 127)
        let velNorm = Double(clampedVel) / 127.0
        let baseGain = Float(0.28 + 0.72 * pow(velNorm, 0.75))

        try ensureAudioEngineRunning()

        liveVoiceBaseGains[slot] = baseGain
        liveVoiceBuffers[slot] = buffer
        liveVoiceActive[slot] = true
        rebalanceLiveVoiceGains()

        node.scheduleBuffer(
            buffer,
            at: nil,
            options: [],
            completionCallbackType: .dataPlayedBack
        ) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self, self.liveVoiceGenerations[slot] == gen else { return }
                self.liveVoiceActive[slot] = false
                self.liveVoiceBuffers[slot] = nil
                self.rebalanceLiveVoiceGains()
                if !self.isPlaying && self.activeVoiceCount == 0 {
                    self.decayOrStopMeter()
                }
            }
        }

        node.play()

        if !isPlaying {
            self.currentPCMBuffer = buffer
            self.playbackMode = .pcmEngine
            self.duration = Double(payload.frameCount) / payload.sampleRate
            self.currentTime = 0
            self.pcmBaseFrame = 0
            self.pcmIsPaused = false
            self.pcmNeedsReschedule = true
        }

        ensureMeterTimerRunning()
        return Double(payload.frameCount) / payload.sampleRate
    }

    private func stopAllLiveVoices() {
        liveStopEpoch &+= 1
        for idx in 0..<Self.polyVoiceCount {
            liveVoiceGenerations[idx] &+= 1
            if areLiveVoicesAttached {
                liveVoiceNodes[idx].stop()
            }
            liveVoiceActive[idx] = false
            liveVoiceBuffers[idx] = nil
        }
        activeVoiceCount = 0
    }

    @discardableResult
    private func loadAndPlayPCM(payload: FFIPcmPayload) throws -> TimeInterval {
        stopPlayback()
        audioPlayer = nil

        guard let format = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: payload.sampleRate,
            channels: AVAudioChannelCount(payload.channelCount),
            interleaved: false
        ) else {
            throw EngineBridgeError.ffiError("failed to create AVAudioFormat for \(Int(payload.sampleRate)) Hz / \(payload.channelCount)ch")
        }

        guard let buffer = AVAudioPCMBuffer(
            pcmFormat: format,
            frameCapacity: AVAudioFrameCount(payload.frameCount)
        ), let channelData = buffer.floatChannelData else {
            throw EngineBridgeError.ffiError("failed to allocate AVAudioPCMBuffer (\(payload.frameCount) frames)")
        }

        let chCount = payload.channelCount
        let frameCount = payload.frameCount
        payload.interleaved.withUnsafeBufferPointer { srcPtr in
            guard let src = srcPtr.baseAddress else { return }
            if chCount == 1 {
                channelData[0].update(from: src, count: frameCount)
            } else {
                for ch in 0..<chCount {
                    let dst = channelData[ch]
                    for frame in 0..<frameCount {
                        dst[frame] = src[frame * chCount + ch]
                    }
                }
            }
        }
        buffer.frameLength = AVAudioFrameCount(frameCount)

        ensurePlayerNodeConnected(format: format)

        self.currentPCMBuffer = buffer
        self.playbackMode = .pcmEngine
        self.duration = Double(frameCount) / payload.sampleRate
        self.currentTime = 0
        self.pcmBaseFrame = 0
        self.pcmIsPaused = false
        self.pcmNeedsReschedule = false

        try scheduleAndPlayPCM(fromFrame: 0, autoPlay: true)
        return self.duration
    }

    private func ensureAudioEngineRunning() throws {
        if !audioEngine.isRunning {
            audioEngine.prepare()
            try audioEngine.start()
        }
    }

    private func makePCMSlice(from startFrame: AVAudioFramePosition) -> AVAudioPCMBuffer? {
        guard let source = currentPCMBuffer, let srcData = source.floatChannelData else {
            return nil
        }
        let totalFrames = AVAudioFramePosition(source.frameLength)
        let clampedStart = min(max(startFrame, 0), max(totalFrames - 1, 0))
        if clampedStart == 0 {
            return source
        }
        let remaining = Int(totalFrames - clampedStart)
        guard remaining > 0,
              let slice = AVAudioPCMBuffer(pcmFormat: source.format, frameCapacity: AVAudioFrameCount(remaining)),
              let dstData = slice.floatChannelData else {
            return nil
        }
        let chCount = Int(source.format.channelCount)
        let offset = Int(clampedStart)
        for ch in 0..<chCount {
            dstData[ch].update(from: srcData[ch].advanced(by: offset), count: remaining)
        }
        slice.frameLength = AVAudioFrameCount(remaining)
        return slice
    }

    private func ensurePlayerNodeConnected(format: AVAudioFormat) {
        if !isPlayerNodeAttached {
            audioEngine.attach(playerNode)
            isPlayerNodeAttached = true
        }
        if connectedFormat?.sampleRate != format.sampleRate || connectedFormat?.channelCount != format.channelCount {
            playerNode.stop()
            audioEngine.disconnectNodeOutput(playerNode)
            audioEngine.connect(playerNode, to: audioEngine.mainMixerNode, format: format)
            connectedFormat = format
        }
    }

    private func scheduleAndPlayPCM(fromFrame startFrame: AVAudioFramePosition, autoPlay: Bool) throws {
        guard let buffer = currentPCMBuffer else { return }
        ensurePlayerNodeConnected(format: buffer.format)
        let sampleRate = buffer.format.sampleRate
        let totalFrames = AVAudioFramePosition(buffer.frameLength)
        let clampedStart = min(max(startFrame, 0), max(totalFrames - 1, 0))
        guard let scheduled = makePCMSlice(from: clampedStart) else { return }

        pcmGeneration &+= 1
        let gen = pcmGeneration
        playerNode.stop()
        pcmBaseFrame = clampedStart
        currentTime = sampleRate > 0 ? Double(clampedStart) / sampleRate : 0

        try ensureAudioEngineRunning()

        playerNode.scheduleBuffer(
            scheduled,
            at: nil,
            options: [],
            completionCallbackType: .dataPlayedBack
        ) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self, self.pcmGeneration == gen, self.playbackMode == .pcmEngine else { return }
                self.isPlaying = false
                self.pcmIsPaused = false
                self.pcmNeedsReschedule = true
                self.pcmBaseFrame = 0
                self.currentTime = self.duration
                self.stopMeterTimer(resetLevel: true)
            }
        }

        if autoPlay {
            playerNode.play()
            self.pcmIsPaused = false
            self.pcmNeedsReschedule = false
            self.isPlaying = true
            startMeterTimer()
        } else {
            self.pcmIsPaused = false
            self.pcmNeedsReschedule = false
            self.isPlaying = false
            stopMeterTimer(resetLevel: true)
        }
    }

    private func currentPCMFrame() -> AVAudioFramePosition {
        guard let buffer = currentPCMBuffer else { return 0 }
        let totalFrames = AVAudioFramePosition(buffer.frameLength)
        guard let nodeTime = playerNode.lastRenderTime,
              let playerTime = playerNode.playerTime(forNodeTime: nodeTime) else {
            return min(max(pcmBaseFrame, 0), totalFrames)
        }
        return min(max(pcmBaseFrame + max(playerTime.sampleTime, 0), 0), totalFrames)
    }

    private func computePCMLevel(buffer: AVAudioPCMBuffer, atFrame centerFrame: AVAudioFramePosition) -> Double {
        guard let channelData = buffer.floatChannelData else {
            return 0.0
        }
        let totalFrames = Int(buffer.frameLength)
        guard totalFrames > 0 else { return 0.0 }
        let chCount = Int(buffer.format.channelCount)
        let windowFrames = min(max(Int(buffer.format.sampleRate * 0.025), 256), 2048)
        let start = min(max(Int(centerFrame) - windowFrames / 4, 0), max(totalFrames - 1, 0))
        let end = min(start + windowFrames, totalFrames)
        let count = end - start
        guard count > 0 else { return 0.0 }

        var sumSq: Double = 0.0
        for ch in 0..<chCount {
            let ptr = channelData[ch]
            for idx in start..<end {
                let s = Double(ptr[idx])
                sumSq += s * s
            }
        }
        let rms = sqrt(sumSq / Double(count * chCount))
        let db = 20.0 * log10(max(rms, 1e-6))
        return min(max((db + 54.0) / 50.0, 0.0), 1.0)
    }

    @discardableResult
    func loadAndPlay(url: URL) throws -> TimeInterval {
        stopPlayback()
        currentPCMBuffer = nil
        let player = try AVAudioPlayer(contentsOf: url)
        player.delegate = self
        player.isMeteringEnabled = true
        player.prepareToPlay()
        self.audioPlayer = player
        self.playbackMode = .wavPlayer
        self.duration = player.duration
        self.currentTime = 0
        player.play()
        self.isPlaying = true
        startMeterTimer()
        return player.duration
    }

    func togglePlayPause() {
        switch playbackMode {
        case .pcmEngine:
            guard currentPCMBuffer != nil else { return }
            if isPlaying {
                let frame = currentPCMFrame()
                if let sr = currentPCMBuffer?.format.sampleRate, sr > 0 {
                    currentTime = Double(frame) / sr
                }
                playerNode.pause()
                isPlaying = false
                pcmIsPaused = true
                stopMeterTimer(resetLevel: true)
            } else if pcmIsPaused {
                do {
                    try ensureAudioEngineRunning()
                    playerNode.play()
                    pcmIsPaused = false
                    isPlaying = true
                    startMeterTimer()
                } catch {
                    errorBanner = "Audio engine failed to resume: \(error.localizedDescription)"
                }
            } else {
                let startFrame = pcmNeedsReschedule ? 0 : pcmBaseFrame
                do {
                    try scheduleAndPlayPCM(fromFrame: startFrame, autoPlay: true)
                } catch {
                    errorBanner = "Audio engine failed to play: \(error.localizedDescription)"
                }
            }
        case .wavPlayer:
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
        case .none:
            break
        }
    }

    func stopPlayback() {
        stopAllLiveVoices()
        switch playbackMode {
        case .pcmEngine:
            pcmGeneration &+= 1
            if isPlayerNodeAttached {
                playerNode.stop()
            }
            pcmBaseFrame = 0
            pcmIsPaused = false
            pcmNeedsReschedule = false
        case .wavPlayer:
            audioPlayer?.stop()
            audioPlayer?.currentTime = 0
        case .none:
            if isPlayerNodeAttached {
                pcmGeneration &+= 1
                playerNode.stop()
            }
            audioPlayer?.stop()
            audioPlayer?.currentTime = 0
        }
        isPlaying = false
        currentTime = 0
        stopMeterTimer(resetLevel: true)
    }

    func seek(to fraction: Double) {
        let clamped = min(max(fraction, 0.0), 1.0)
        switch playbackMode {
        case .pcmEngine:
            guard let buffer = currentPCMBuffer else { return }
            let targetFrame = AVAudioFramePosition(clamped * Double(buffer.frameLength))
            let resume = isPlaying
            do {
                try scheduleAndPlayPCM(fromFrame: targetFrame, autoPlay: resume)
            } catch {
                errorBanner = "Audio seek failed: \(error.localizedDescription)"
            }
        case .wavPlayer:
            guard let player = audioPlayer, player.duration > 0 else { return }
            player.currentTime = clamped * player.duration
            currentTime = player.currentTime
        case .none:
            break
        }
    }

    private func ensureMeterTimerRunning() {
        if meterTimer == nil {
            startMeterTimer()
        }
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
        var combinedLevel: Double = 0.0
        var hasActiveAudio = false

        switch playbackMode {
        case .pcmEngine:
            if isPlaying, let buffer = currentPCMBuffer {
                hasActiveAudio = true
                let frame = currentPCMFrame()
                let sr = buffer.format.sampleRate
                if sr > 0 {
                    self.currentTime = min(Double(frame) / sr, self.duration)
                }
                combinedLevel = max(combinedLevel, computePCMLevel(buffer: buffer, atFrame: frame))
            }
        case .wavPlayer:
            if let player = audioPlayer, player.isPlaying {
                hasActiveAudio = true
                player.updateMeters()
                let powerDb = Double(player.averagePower(forChannel: 0)) // typically -60 ... 0 dB
                let wavLevel = min(max((powerDb + 54.0) / 50.0, 0.0), 1.0)
                combinedLevel = max(combinedLevel, wavLevel)
                self.currentTime = player.currentTime
            } else if isPlaying {
                isPlaying = false
            }
        case .none:
            break
        }

        if activeVoiceCount > 0 {
            var polySumSq: Double = 0.0
            for idx in 0..<Self.polyVoiceCount where liveVoiceActive[idx] {
                guard let buf = liveVoiceBuffers[idx] else { continue }
                hasActiveAudio = true
                let node = liveVoiceNodes[idx]
                let frame: AVAudioFramePosition
                if let nodeTime = node.lastRenderTime,
                   let playerTime = node.playerTime(forNodeTime: nodeTime) {
                    frame = min(max(playerTime.sampleTime, 0), AVAudioFramePosition(buf.frameLength))
                } else {
                    frame = 0
                }
                let voiceLevel = computePCMLevel(buffer: buf, atFrame: frame) * Double(node.volume)
                polySumSq += voiceLevel * voiceLevel
            }
            combinedLevel = max(combinedLevel, min(sqrt(polySumSq), 1.0))
        }

        guard hasActiveAudio else {
            decayOrStopMeter()
            return
        }

        // Fast attack, smooth liquid decay
        if combinedLevel > smoothedLevel {
            smoothedLevel = smoothedLevel * 0.45 + combinedLevel * 0.55
        } else {
            smoothedLevel = smoothedLevel * 0.84 + combinedLevel * 0.16
        }
        self.audioLevel = smoothedLevel
    }

    private func decayOrStopMeter() {
        smoothedLevel *= 0.82
        audioLevel = smoothedLevel < 0.005 ? 0.0 : smoothedLevel
        if audioLevel == 0.0 {
            stopMeterTimer(resetLevel: true)
        }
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
