import CoreMIDI
import SwiftUI

// MARK: - Lightweight CoreMIDI Hardware Input Receiver

private final class CoreMIDIReceiver: @unchecked Sendable {
    private let lock = NSLock()
    private var clientRef: MIDIClientRef = 0
    private var inputPortRef: MIDIPortRef = 0
    private var connectedSources: Set<MIDIEndpointRef> = []

    private var onNoteOn: (@Sendable (Int, Int) -> Void)?
    private var onNoteOff: (@Sendable (Int) -> Void)?
    private var onSourcesChanged: (@Sendable (Int, Bool) -> Void)?

    func start(
        onNoteOn: @escaping @Sendable (Int, Int) -> Void,
        onNoteOff: @escaping @Sendable (Int) -> Void,
        onSourcesChanged: @escaping @Sendable (Int, Bool) -> Void
    ) {
        lock.lock()
        guard clientRef == 0 else {
            lock.unlock()
            return
        }
        self.onNoteOn = onNoteOn
        self.onNoteOff = onNoteOff
        self.onSourcesChanged = onSourcesChanged

        var client: MIDIClientRef = 0
        let clientStatus = MIDIClientCreateWithBlock("UrsulaGlassMIDI" as CFString, &client) { [weak self] notificationPtr in
            let msgID = notificationPtr.pointee.messageID
            if msgID == .msgSetupChanged || msgID == .msgObjectAdded || msgID == .msgObjectRemoved {
                self?.reconnectAllSources()
            }
        }

        guard clientStatus == noErr, client != 0 else {
            lock.unlock()
            onSourcesChanged(0, false)
            return
        }

        var port: MIDIPortRef = 0
        let portStatus = MIDIInputPortCreateWithProtocol(
            client,
            "UrsulaGlassMIDIIn" as CFString,
            ._1_0,
            &port
        ) { [weak self] eventListPtr, _ in
            self?.handleEventList(eventListPtr)
        }

        guard portStatus == noErr, port != 0 else {
            MIDIClientDispose(client)
            lock.unlock()
            onSourcesChanged(0, false)
            return
        }

        self.clientRef = client
        self.inputPortRef = port
        lock.unlock()

        reconnectAllSources()
    }

    func reconnectAllSources() {
        lock.lock()
        let port = inputPortRef
        let callback = onSourcesChanged
        guard port != 0 else {
            lock.unlock()
            return
        }

        let sourceCount = MIDIGetNumberOfSources()
        var activeEndpoints = Set<MIDIEndpointRef>()
        activeEndpoints.reserveCapacity(sourceCount)

        for idx in 0..<sourceCount {
            let endpoint = MIDIGetSource(idx)
            guard endpoint != 0 else { continue }
            activeEndpoints.insert(endpoint)
            if !connectedSources.contains(endpoint) {
                let status = MIDIPortConnectSource(port, endpoint, nil)
                if status == noErr {
                    connectedSources.insert(endpoint)
                }
            }
        }

        let stale = connectedSources.subtracting(activeEndpoints)
        for endpoint in stale {
            MIDIPortDisconnectSource(port, endpoint)
            connectedSources.remove(endpoint)
        }

        let count = activeEndpoints.count
        lock.unlock()
        callback?(count, true)
    }

    private func handleEventList(_ eventListPtr: UnsafePointer<MIDIEventList>) {
        lock.lock()
        let noteOn = onNoteOn
        let noteOff = onNoteOff
        lock.unlock()

        guard noteOn != nil || noteOff != nil else { return }

        let numPackets = Int(eventListPtr.pointee.numPackets)
        guard numPackets > 0,
              let packetOffset = MemoryLayout<MIDIEventList>.offset(of: \.packet),
              let wordCountOffset = MemoryLayout<MIDIEventPacket>.offset(of: \.wordCount),
              let wordsOffset = MemoryLayout<MIDIEventPacket>.offset(of: \.words) else {
            return
        }

        var packetRaw = UnsafeRawPointer(eventListPtr).advanced(by: packetOffset)
        let wordStride = MemoryLayout<UInt32>.stride

        for _ in 0..<numPackets {
            let rawWordCount = Int(
                packetRaw.loadUnaligned(fromByteOffset: wordCountOffset, as: UInt32.self)
            )
            let wordCount = min(rawWordCount, 64)
            var idx = 0
            while idx < wordCount {
                let word = packetRaw.loadUnaligned(
                    fromByteOffset: wordsOffset + idx * wordStride,
                    as: UInt32.self
                )
                let messageType = (word >> 28) & 0x0F
                switch messageType {
                case 0x2:
                    // MIDI 1.0 Channel Voice Message (32-bit UMP)
                    let status = (word >> 16) & 0xFF
                    let command = status & 0xF0
                    let note = Int((word >> 8) & 0x7F)
                    let velocity = Int(word & 0x7F)
                    if command == 0x90 && velocity > 0 {
                        noteOn?(note, min(max(velocity, 1), 127))
                    } else if command == 0x80 || (command == 0x90 && velocity == 0) {
                        noteOff?(note)
                    }
                    idx += 1
                case 0x4:
                    // MIDI 2.0 Channel Voice Message (64-bit UMP)
                    if idx + 1 < wordCount {
                        let word2 = packetRaw.loadUnaligned(
                            fromByteOffset: wordsOffset + (idx + 1) * wordStride,
                            as: UInt32.self
                        )
                        let status = (word >> 16) & 0xFF
                        let command = status & 0xF0
                        let note = Int((word >> 8) & 0x7F)
                        let velocity16 = Int((word2 >> 16) & 0xFFFF)
                        if command == 0x90 && velocity16 > 0 {
                            let velocity7 = min(max(velocity16 >> 9, 1), 127)
                            noteOn?(note, velocity7)
                        } else if command == 0x80 || (command == 0x90 && velocity16 == 0) {
                            noteOff?(note)
                        }
                    }
                    idx += 2
                case 0x3, 0x8, 0x9, 0xA:
                    idx += 2
                case 0x5, 0xD, 0xF:
                    idx += 4
                default:
                    idx += 1
                }
            }
            // Advance by exact variable-length packet size (`&pkt->words[pkt->wordCount]`)
            // using raw bytes to avoid OOB tuple copies and misaligned typed-pointer UB.
            packetRaw = packetRaw.advanced(by: wordsOffset + rawWordCount * wordStride)
        }
    }

    func stop() {
        lock.lock()
        let port = inputPortRef
        let client = clientRef
        let sources = connectedSources
        connectedSources.removeAll()
        inputPortRef = 0
        clientRef = 0
        onNoteOn = nil
        onNoteOff = nil
        onSourcesChanged = nil
        lock.unlock()

        if port != 0 {
            for endpoint in sources {
                MIDIPortDisconnectSource(port, endpoint)
            }
            MIDIPortDispose(port)
        }
        if client != 0 {
            MIDIClientDispose(client)
        }
    }

    deinit {
        stop()
    }
}

// MARK: - MainActor CoreMIDI State Controller

@MainActor
final class CoreMIDIKeyboardState: ObservableObject {
    @Published private(set) var isReady: Bool = false
    @Published private(set) var sourceCount: Int = 0
    @Published private(set) var activeMidiNotes: Set<Int> = []
    @Published private(set) var lastTriggeredMidi: Int?
    @Published private(set) var lastTriggeredVelocity: Int?

    var onNoteOn: ((Int, Int) -> Void)?

    private let receiver = CoreMIDIReceiver()

    init() {
        receiver.start(
            onNoteOn: { [weak self] midi, velocity in
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    self.activeMidiNotes.insert(midi)
                    self.lastTriggeredMidi = midi
                    self.lastTriggeredVelocity = velocity
                    self.onNoteOn?(midi, velocity)
                }
            },
            onNoteOff: { [weak self] midi in
                Task { @MainActor [weak self] in
                    self?.activeMidiNotes.remove(midi)
                }
            },
            onSourcesChanged: { [weak self] count, ready in
                Task { @MainActor [weak self] in
                    self?.sourceCount = count
                    self?.isReady = ready
                }
            }
        )
    }
}

// MARK: - Interactive 2-Octave Dark Liquid Glass Piano Strip (C3 = 48 .. C5 = 72)

struct PianoKeyboardView: View {
    let onNoteOn: (Int, String, Int) -> Void

    @StateObject private var midiState = CoreMIDIKeyboardState()
    @State private var selectedVowel: String = "aa"
    @State private var mouseActiveMidi: Int?
    @State private var flashMidi: Int?
    @State private var flashClearTask: Task<Void, Never>?

    private struct VowelOption: Identifiable, Equatable {
        let label: String
        let phoneme: String
        var id: String { label }
    }

    private let vowels: [VowelOption] = [
        VowelOption(label: "aa", phoneme: "aa"),
        VowelOption(label: "ee", phoneme: "iy"),
        VowelOption(label: "ih", phoneme: "ih"),
        VowelOption(label: "oh", phoneme: "ow"),
        VowelOption(label: "oo", phoneme: "uw"),
        VowelOption(label: "la", phoneme: "l aa")
    ]

    private struct WhiteKeySpec: Identifiable {
        let midi: Int
        let label: String?
        var id: Int { midi }
    }

    private struct BlackKeySpec: Identifiable {
        let midi: Int
        /// Fractional white-key index where this black key sits (between white index `slot - 1` and `slot`).
        let boundarySlot: CGFloat
        var id: Int { midi }
    }

    // 2 Octaves: C3 (48) .. C5 (72) inclusive -> 15 white keys, 10 black keys
    private static let whiteKeys: [WhiteKeySpec] = [
        WhiteKeySpec(midi: 48, label: "C3"),
        WhiteKeySpec(midi: 50, label: nil),
        WhiteKeySpec(midi: 52, label: nil),
        WhiteKeySpec(midi: 53, label: nil),
        WhiteKeySpec(midi: 55, label: nil),
        WhiteKeySpec(midi: 57, label: nil),
        WhiteKeySpec(midi: 59, label: nil),
        WhiteKeySpec(midi: 60, label: "C4"),
        WhiteKeySpec(midi: 62, label: nil),
        WhiteKeySpec(midi: 64, label: nil),
        WhiteKeySpec(midi: 65, label: nil),
        WhiteKeySpec(midi: 67, label: nil),
        WhiteKeySpec(midi: 69, label: nil),
        WhiteKeySpec(midi: 71, label: nil),
        WhiteKeySpec(midi: 72, label: "C5")
    ]

    private static let blackKeys: [BlackKeySpec] = [
        BlackKeySpec(midi: 49, boundarySlot: 1),
        BlackKeySpec(midi: 51, boundarySlot: 2),
        BlackKeySpec(midi: 54, boundarySlot: 4),
        BlackKeySpec(midi: 56, boundarySlot: 5),
        BlackKeySpec(midi: 58, boundarySlot: 6),
        BlackKeySpec(midi: 61, boundarySlot: 8),
        BlackKeySpec(midi: 63, boundarySlot: 9),
        BlackKeySpec(midi: 66, boundarySlot: 11),
        BlackKeySpec(midi: 68, boundarySlot: 12),
        BlackKeySpec(midi: 70, boundarySlot: 13)
    ]

    var body: some View {
        VStack(spacing: 8) {
            headerStrip
            keyboardStrip
                .frame(height: 68)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 9)
        .glassPanel(cornerRadius: 16)
        .onAppear {
            midiState.onNoteOn = { [self] midi, velocity in
                triggerKey(midi, velocity: velocity, fromHardwareMIDI: true)
            }
        }
        .onDisappear {
            midiState.onNoteOn = nil
            flashClearTask?.cancel()
        }
    }

    // MARK: - Header Strip (Title + Vowel Selector + CoreMIDI Status)

    private var headerStrip: some View {
        HStack(spacing: 10) {
            HStack(spacing: 6) {
                Image(systemName: "pianokeys")
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(Color(red: 0.42, green: 0.92, blue: 1.0))
                Text("LIVE GLASS KEYS · C3–C5")
                    .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                    .foregroundStyle(.white.opacity(0.60))

                if let lastMidi = mouseActiveMidi ?? flashMidi ?? midiState.lastTriggeredMidi {
                    Text("\(UrsulaEngineBridge.midiToNoteName(lastMidi)) · \(lastMidi)")
                        .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                        .foregroundStyle(Color(red: 0.42, green: 0.96, blue: 0.88))
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(Color.cyan.opacity(0.16), in: Capsule())
                        .overlay(Capsule().strokeBorder(Color.cyan.opacity(0.35), lineWidth: 0.8))
                }
            }

            Spacer(minLength: 6)

            // Vowel selector pills
            HStack(spacing: 3) {
                Text("VOWEL")
                    .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                    .foregroundStyle(.white.opacity(0.42))
                    .padding(.leading, 6)
                    .padding(.trailing, 3)

                ForEach(vowels) { option in
                    let isSelected = selectedVowel == option.label
                    Button {
                        withAnimation(.snappy(duration: 0.14)) {
                            selectedVowel = option.label
                        }
                    } label: {
                        Text(option.label)
                            .font(.system(size: 10, weight: isSelected ? .bold : .medium, design: .monospaced))
                            .foregroundStyle(isSelected ? .white : .white.opacity(0.58))
                            .padding(.horizontal, 8)
                            .padding(.vertical, 3.5)
                            .background(
                                Group {
                                    if isSelected {
                                        Capsule()
                                            .fill(
                                                LinearGradient(
                                                    colors: [
                                                        Color(red: 0.24, green: 0.68, blue: 0.95).opacity(0.58),
                                                        Color(red: 0.54, green: 0.34, blue: 0.92).opacity(0.52)
                                                    ],
                                                    startPoint: .leading,
                                                    endPoint: .trailing
                                                )
                                            )
                                            .overlay(Capsule().strokeBorder(.white.opacity(0.30), lineWidth: 0.9))
                                    } else {
                                        Capsule().fill(.clear)
                                    }
                                }
                            )
                    }
                    .buttonStyle(.plain)
                }
            }
            .padding(2.5)
            .background(.black.opacity(0.30), in: Capsule())
            .overlay(Capsule().strokeBorder(.white.opacity(0.11), lineWidth: 1))

            // CoreMIDI Live Status Pill
            HStack(spacing: 6) {
                Circle()
                    .fill(midiStatusDotColor)
                    .frame(width: 7, height: 7)
                    .shadow(color: midiStatusDotColor.opacity(0.75), radius: 4)
                Text(midiStatusLabel)
                    .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                    .foregroundStyle(.white.opacity(0.78))
                    .lineLimit(1)
            }
            .padding(.horizontal, 9)
            .padding(.vertical, 4)
            .background(.black.opacity(0.28), in: Capsule())
            .overlay(Capsule().strokeBorder(.white.opacity(0.12), lineWidth: 1))
        }
    }

    private var midiStatusDotColor: Color {
        if !midiState.isReady {
            return .orange
        }
        if !midiState.activeMidiNotes.isEmpty {
            return Color(red: 0.34, green: 0.95, blue: 1.0)
        }
        return Color(red: 0.32, green: 0.94, blue: 0.66)
    }

    private var midiStatusLabel: String {
        guard midiState.isReady else { return "CoreMIDI Offline" }
        if midiState.sourceCount == 0 {
            return "CoreMIDI Ready"
        }
        let plural = midiState.sourceCount == 1 ? "Source" : "Sources"
        return "CoreMIDI · \(midiState.sourceCount) \(plural)"
    }

    // MARK: - 2-Octave Frosted Glass Piano Strip

    private var keyboardStrip: some View {
        GeometryReader { geo in
            let whiteCount = CGFloat(Self.whiteKeys.count)
            let keyGap: CGFloat = 2.0
            let totalGap = keyGap * (whiteCount - 1)
            let whiteWidth = max(12, (geo.size.width - totalGap) / whiteCount)
            let whiteStride = whiteWidth + keyGap
            let blackWidth = max(10, whiteWidth * 0.62)
            let blackHeight = geo.size.height * 0.60

            ZStack(alignment: .topLeading) {
                // White frosted glass keys
                HStack(spacing: keyGap) {
                    ForEach(Self.whiteKeys) { key in
                        whiteKeyView(key)
                            .frame(width: whiteWidth, height: geo.size.height)
                    }
                }

                // Black obsidian glass keys positioned over white-key boundaries
                ForEach(Self.blackKeys) { key in
                    let centerX = key.boundarySlot * whiteStride - keyGap * 0.5
                    blackKeyView(key)
                        .frame(width: blackWidth, height: blackHeight)
                        .offset(x: centerX - blackWidth * 0.5, y: 0)
                }
            }
        }
    }

    private func isKeyActive(_ midi: Int) -> Bool {
        mouseActiveMidi == midi || flashMidi == midi || midiState.activeMidiNotes.contains(midi)
    }

    private func whiteKeyView(_ key: WhiteKeySpec) -> some View {
        let active = isKeyActive(key.midi)
        return ZStack(alignment: .bottom) {
            RoundedRectangle(cornerRadius: 6, style: .continuous)
                .fill(
                    active
                        ? LinearGradient(
                            colors: [
                                Color(red: 0.24, green: 0.80, blue: 0.98).opacity(0.75),
                                Color(red: 0.52, green: 0.40, blue: 0.96).opacity(0.62)
                            ],
                            startPoint: .top,
                            endPoint: .bottom
                        )
                        : LinearGradient(
                            colors: [
                                Color.white.opacity(0.16),
                                Color.white.opacity(0.08)
                            ],
                            startPoint: .top,
                            endPoint: .bottom
                        )
                )
                .overlay(
                    RoundedRectangle(cornerRadius: 6, style: .continuous)
                        .strokeBorder(
                            active ? Color(red: 0.48, green: 0.96, blue: 1.0).opacity(0.90) : Color.white.opacity(0.16),
                            lineWidth: active ? 1.2 : 0.8
                        )
                )
                .shadow(color: active ? Color.cyan.opacity(0.45) : .clear, radius: 8, y: 2)

            if let label = key.label {
                Text(label)
                    .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                    .foregroundStyle(active ? .white : .white.opacity(0.48))
                    .padding(.bottom, 4)
            }
        }
        .contentShape(Rectangle())
        .gesture(
            DragGesture(minimumDistance: 0)
                .onChanged { _ in
                    if mouseActiveMidi != key.midi {
                        mouseActiveMidi = key.midi
                        triggerKey(key.midi, velocity: 100, fromHardwareMIDI: false)
                    }
                }
                .onEnded { _ in
                    if mouseActiveMidi == key.midi {
                        mouseActiveMidi = nil
                    }
                }
        )
    }

    private func blackKeyView(_ key: BlackKeySpec) -> some View {
        let active = isKeyActive(key.midi)
        return RoundedRectangle(cornerRadius: 5, style: .continuous)
            .fill(
                active
                    ? LinearGradient(
                        colors: [
                            Color(red: 0.34, green: 0.92, blue: 1.0).opacity(0.90),
                            Color(red: 0.56, green: 0.36, blue: 0.98).opacity(0.86)
                        ],
                        startPoint: .top,
                        endPoint: .bottom
                    )
                    : LinearGradient(
                        colors: [
                            Color(red: 0.08, green: 0.10, blue: 0.16).opacity(0.96),
                            Color(red: 0.03, green: 0.04, blue: 0.07).opacity(0.98)
                        ],
                        startPoint: .top,
                        endPoint: .bottom
                    )
            )
            .overlay(
                RoundedRectangle(cornerRadius: 5, style: .continuous)
                    .strokeBorder(
                        active ? Color(red: 0.56, green: 0.98, blue: 1.0) : Color.white.opacity(0.22),
                        lineWidth: active ? 1.2 : 0.9
                    )
            )
            .shadow(color: active ? Color.cyan.opacity(0.55) : Color.black.opacity(0.55), radius: active ? 8 : 4, y: 2)
            .contentShape(Rectangle())
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { _ in
                        if mouseActiveMidi != key.midi {
                            mouseActiveMidi = key.midi
                            triggerKey(key.midi, velocity: 100, fromHardwareMIDI: false)
                        }
                    }
                    .onEnded { _ in
                        if mouseActiveMidi == key.midi {
                            mouseActiveMidi = nil
                        }
                    }
            )
    }

    private func triggerKey(_ midi: Int, velocity: Int, fromHardwareMIDI: Bool) {
        let clampedVelocity = min(max(velocity, 1), 127)
        flashMidi = midi
        flashClearTask?.cancel()
        flashClearTask = Task { @MainActor in
            try? await Task.sleep(for: .milliseconds(320))
            guard !Task.isCancelled else { return }
            if flashMidi == midi {
                flashMidi = nil
            }
        }
        let phoneme = vowels.first(where: { $0.label == selectedVowel })?.phoneme ?? "aa"
        onNoteOn(midi, phoneme, clampedVelocity)
        _ = fromHardwareMIDI
    }
}
