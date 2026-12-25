import AppKit
import SwiftUI
import UniformTypeIdentifiers

struct ContentView: View {
    @StateObject private var bridge = UrsulaEngineBridge()

    @State private var lyrics: String = "midnight sky glowing softly"
    @State private var midiCSV: String = "60,64,67,71,69,67"
    @State private var promptText: String = ""
    @State private var doubleTrack: Bool = false
    @State private var isDropTargeted: Bool = false

    private let quickPickIDs: [String] = [
        "02_velvet_alto",
        "03_glass_soprano",
        "01_pop_lead_silk",
        "04_smoky_baritone",
        "05_choir_silk",
        "11_whisper_intimate"
    ]

    var body: some View {
        ZStack {
            ambientLiquidBackdrop

            VStack(spacing: 14) {
                topBar

                HStack(spacing: 14) {
                    leftRail
                        .frame(width: 316)

                    centerStage
                }
            }
            .padding(16)
        }
        .frame(minWidth: 1180, minHeight: 760)
    }

    // MARK: - Ambient Liquid Glass Backdrop

    private var ambientLiquidBackdrop: some View {
        ZStack {
            LinearGradient(
                colors: [
                    Color(red: 0.042, green: 0.052, blue: 0.082),
                    Color(red: 0.025, green: 0.032, blue: 0.055),
                    Color(red: 0.045, green: 0.038, blue: 0.075)
                ],
                startPoint: .topLeading,
                endPoint: .bottomTrailing
            )
            .ignoresSafeArea()

            RadialGradient(
                colors: [Color(red: 0.16, green: 0.62, blue: 0.92).opacity(0.16), .clear],
                center: .topLeading,
                startRadius: 20,
                endRadius: 560
            )
            .ignoresSafeArea()

            RadialGradient(
                colors: [Color(red: 0.54, green: 0.28, blue: 0.94).opacity(0.14), .clear],
                center: .bottomTrailing,
                startRadius: 20,
                endRadius: 620
            )
            .ignoresSafeArea()
        }
    }

    // MARK: - Top Bar

    private var topBar: some View {
        HStack(spacing: 16) {
            // Brand mark
            HStack(spacing: 10) {
                ZStack {
                    Circle()
                        .fill(
                            LinearGradient(
                                colors: [Color(red: 0.30, green: 0.92, blue: 1.0), Color(red: 0.62, green: 0.40, blue: 1.0)],
                                startPoint: .topLeading,
                                endPoint: .bottomTrailing
                            )
                        )
                        .frame(width: 28, height: 28)
                        .shadow(color: Color.cyan.opacity(0.45), radius: 8)
                    Image(systemName: "waveform")
                        .font(.system(size: 13, weight: .bold))
                        .foregroundStyle(.black.opacity(0.85))
                }

                VStack(alignment: .leading, spacing: 1) {
                    HStack(spacing: 6) {
                        Text("URSULA")
                            .font(.system(size: 17, weight: .bold, design: .rounded))
                            .tracking(2.2)
                            .foregroundStyle(.white)
                        Text("LIQUID GLASS")
                            .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                            .foregroundStyle(Color(red: 0.56, green: 0.88, blue: 1.0))
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(.white.opacity(0.08), in: Capsule())
                    }
                    Text("\(bridge.presets.count) Presets · \(bridge.voices.count) Voices · 48 kHz Pure-Rust")
                        .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                        .foregroundStyle(.white.opacity(0.50))
                }
            }

            Spacer()

            // 3-Way Vocoder Picker
            HStack(spacing: 4) {
                ForEach(VocoderKind.allCases) { kind in
                    let isSelected = bridge.selectedVocoder == kind
                    Button {
                        withAnimation(.snappy(duration: 0.2)) {
                            bridge.selectedVocoder = kind
                        }
                    } label: {
                        Text(kind.displayLabel)
                            .font(.system(size: 11, weight: isSelected ? .semibold : .medium, design: .rounded))
                            .foregroundStyle(isSelected ? .white : .white.opacity(0.62))
                            .padding(.horizontal, 11)
                            .padding(.vertical, 6)
                            .background(
                                Group {
                                    if isSelected {
                                        Capsule()
                                            .fill(
                                                LinearGradient(
                                                    colors: [
                                                        Color(red: 0.24, green: 0.64, blue: 0.92).opacity(0.55),
                                                        Color(red: 0.50, green: 0.34, blue: 0.88).opacity(0.55)
                                                    ],
                                                    startPoint: .leading,
                                                    endPoint: .trailing
                                                )
                                            )
                                            .overlay(Capsule().strokeBorder(.white.opacity(0.28), lineWidth: 1))
                                    } else {
                                        Capsule().fill(.clear)
                                    }
                                }
                            )
                    }
                    .buttonStyle(.plain)
                }
            }
            .padding(4)
            .background(.black.opacity(0.32), in: Capsule())
            .overlay(Capsule().strokeBorder(.white.opacity(0.11), lineWidth: 1))

            Spacer()

            // Compact Studio I/O Toolbar Buttons (.oscore Import & .wav Export)
            HStack(spacing: 6) {
                Button {
                    openOscoreFilePicker()
                } label: {
                    HStack(spacing: 5) {
                        Image(systemName: "doc.text.magnifyingglass")
                            .font(.system(size: 10.5, weight: .semibold))
                        Text("Open .oscore")
                            .font(.system(size: 10.5, weight: .semibold, design: .rounded))
                    }
                    .foregroundStyle(.white.opacity(0.88))
                    .padding(.horizontal, 10)
                    .padding(.vertical, 6)
                    .background(.white.opacity(0.08), in: Capsule())
                    .overlay(Capsule().strokeBorder(.white.opacity(0.16), lineWidth: 1))
                }
                .buttonStyle(.plain)
                .help("Import lyrics and MIDI melody from an OpenSing .oscore YAML/JSON file")

                Button {
                    exportWavFilePicker()
                } label: {
                    HStack(spacing: 5) {
                        Image(systemName: "square.and.arrow.up")
                            .font(.system(size: 10.5, weight: .semibold))
                        Text("Export .wav")
                            .font(.system(size: 10.5, weight: .semibold, design: .rounded))
                    }
                    .foregroundStyle(bridge.hasPlayableAudio ? Color(red: 0.45, green: 0.96, blue: 0.88) : .white.opacity(0.38))
                    .padding(.horizontal, 10)
                    .padding(.vertical, 6)
                    .background(
                        bridge.hasPlayableAudio
                            ? Color(red: 0.14, green: 0.42, blue: 0.42).opacity(0.34)
                            : .white.opacity(0.04),
                        in: Capsule()
                    )
                    .overlay(
                        Capsule().strokeBorder(
                            bridge.hasPlayableAudio
                                ? Color(red: 0.40, green: 0.94, blue: 0.84).opacity(0.45)
                                : .white.opacity(0.09),
                            lineWidth: 1
                        )
                    )
                }
                .buttonStyle(.plain)
                .disabled(!bridge.hasPlayableAudio)
                .help("Export the current 48 kHz RAM PCM buffer or rendered audio to a 16-bit WAV file")
            }

            // Live RTF / Status Pill
            HStack(spacing: 8) {
                if bridge.isSynthesizing || bridge.isCloning {
                    ProgressView()
                        .controlSize(.small)
                        .tint(Color(red: 0.36, green: 0.94, blue: 1.0))
                } else {
                    Circle()
                        .fill(bridge.errorBanner == nil ? Color(red: 0.32, green: 0.94, blue: 0.66) : Color.red)
                        .frame(width: 8, height: 8)
                        .shadow(color: bridge.errorBanner == nil ? Color.green.opacity(0.7) : Color.red, radius: 5)
                }
                Text(bridge.statusText)
                    .font(.system(size: 11, weight: .semibold, design: .monospaced))
                    .foregroundStyle(.white.opacity(0.88))
                    .lineLimit(1)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 7)
            .background(.ultraThinMaterial.opacity(0.6), in: Capsule())
            .overlay(Capsule().strokeBorder(.white.opacity(0.14), lineWidth: 1))
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 11)
        .glassPanel(cornerRadius: 16)
    }

    // MARK: - Left Rail (Quick-Pick Chips + 18 Curated Presets + 6 ms URSHELL1 Dropzone)

    private var leftRail: some View {
        VStack(spacing: 12) {
            // 6 Glowing Quick-Pick Chips
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Text("QUICK ARCHETYPES")
                        .font(.system(size: 10, weight: .bold, design: .monospaced))
                        .foregroundStyle(.white.opacity(0.54))
                    Spacer()
                    Text("6 CHIPS")
                        .font(.system(size: 9.5, weight: .medium, design: .monospaced))
                        .foregroundStyle(Color(red: 0.45, green: 0.88, blue: 1.0).opacity(0.75))
                }

                let quickPresets = quickPickIDs.compactMap { id in
                    bridge.presets.first(where: { $0.id == id })
                }

                LazyVGrid(columns: [GridItem(.flexible(), spacing: 7), GridItem(.flexible(), spacing: 7)], spacing: 7) {
                    ForEach(quickPresets) { preset in
                        let selected = bridge.selectedPreset?.id == preset.id
                        Button {
                            withAnimation(.snappy(duration: 0.18)) {
                                bridge.selectPreset(preset)
                            }
                        } label: {
                            HStack(spacing: 6) {
                                Circle()
                                    .fill(selected ? Color(red: 0.34, green: 0.95, blue: 1.0) : Color(red: 0.62, green: 0.48, blue: 1.0).opacity(0.55))
                                    .frame(width: 6, height: 6)
                                Text(preset.name)
                                    .font(.system(size: 11, weight: .semibold, design: .rounded))
                                    .foregroundStyle(.white.opacity(selected ? 0.98 : 0.78))
                                    .lineLimit(1)
                                Spacer(minLength: 0)
                            }
                            .padding(.horizontal, 9)
                            .padding(.vertical, 7)
                            .background(
                                RoundedRectangle(cornerRadius: 10, style: .continuous)
                                    .fill(selected ? Color(red: 0.22, green: 0.56, blue: 0.82).opacity(0.35) : .white.opacity(0.05))
                            )
                            .overlay(
                                RoundedRectangle(cornerRadius: 10, style: .continuous)
                                    .strokeBorder(
                                        selected ? Color(red: 0.40, green: 0.90, blue: 1.0).opacity(0.75) : .white.opacity(0.10),
                                        lineWidth: 1
                                    )
                            )
                            .shadow(color: selected ? Color.cyan.opacity(0.28) : .clear, radius: 8)
                        }
                        .buttonStyle(.plain)
                    }
                }
            }
            .padding(12)
            .glassPanel(cornerRadius: 16)

            // 18 Curated Voice Presets grouped by category
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Text("VOICE PRESET VAULT")
                        .font(.system(size: 10, weight: .bold, design: .monospaced))
                        .foregroundStyle(.white.opacity(0.54))
                    Spacer()
                    Text("\(bridge.presets.count) CURATED")
                        .font(.system(size: 9.5, weight: .medium, design: .monospaced))
                        .foregroundStyle(.white.opacity(0.45))
                }
                .padding(.horizontal, 4)

                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 10) {
                        ForEach(UrsulaPreset.studioGroupOrder, id: \.self) { group in
                            let items = bridge.presets.filter { $0.studioGroup == group }
                            if !items.isEmpty {
                                VStack(alignment: .leading, spacing: 5) {
                                    Text(group)
                                        .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                                        .foregroundStyle(Color(red: 0.56, green: 0.80, blue: 1.0).opacity(0.68))
                                        .padding(.horizontal, 4)

                                    ForEach(items) { preset in
                                        presetRow(preset)
                                    }
                                }
                            }
                        }
                    }
                    .padding(.vertical, 2)
                }
            }
            .padding(12)
            .glassPanel(cornerRadius: 16)

            // Drag-and-Drop 6 ms URSHELL1 Voice Cloner
            voiceClonerDropzone
        }
    }

    private func presetRow(_ preset: UrsulaPreset) -> some View {
        let selected = bridge.selectedPreset?.id == preset.id
        return Button {
            withAnimation(.snappy(duration: 0.18)) {
                bridge.selectPreset(preset)
            }
        } label: {
            HStack(spacing: 8) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(preset.name)
                        .font(.system(size: 12, weight: .semibold, design: .rounded))
                        .foregroundStyle(.white.opacity(selected ? 1.0 : 0.86))
                        .lineLimit(1)
                    Text(preset.displayName)
                        .font(.system(size: 10, weight: .medium, design: .monospaced))
                        .foregroundStyle(.white.opacity(0.48))
                        .lineLimit(1)
                }

                Spacer()

                if let rangeLabel = preset.range?.label {
                    Text(rangeLabel)
                        .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                        .foregroundStyle(selected ? Color(red: 0.45, green: 0.94, blue: 1.0) : .white.opacity(0.55))
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2.5)
                        .background(.white.opacity(0.06), in: Capsule())
                }
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 7)
            .background(
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .fill(selected ? Color(red: 0.25, green: 0.52, blue: 0.86).opacity(0.28) : .white.opacity(0.03))
            )
            .overlay(
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .strokeBorder(selected ? Color(red: 0.42, green: 0.88, blue: 1.0).opacity(0.65) : .white.opacity(0.06), lineWidth: 1)
            )
        }
        .buttonStyle(.plain)
    }

    private var voiceClonerDropzone: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Label("6 ms URSHELL1 CLONER", systemImage: "sparkles")
                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                    .foregroundStyle(Color(red: 0.42, green: 0.96, blue: 0.84))
                Spacer()
                Button("Choose .WAV") {
                    openWavFilePicker()
                }
                .font(.system(size: 10.5, weight: .semibold, design: .rounded))
                .buttonStyle(.plain)
                .foregroundStyle(Color(red: 0.55, green: 0.90, blue: 1.0))
                .padding(.horizontal, 8)
                .padding(.vertical, 3.5)
                .background(.white.opacity(0.08), in: Capsule())
            }

            if let shell = bridge.activeShell {
                VStack(alignment: .leading, spacing: 5) {
                    HStack {
                        Text(shell.name)
                            .font(.system(size: 12, weight: .semibold, design: .rounded))
                            .foregroundStyle(.white)
                            .lineLimit(1)
                        Spacer()
                        Button("Clear") {
                            bridge.clearShell()
                        }
                        .font(.system(size: 10, weight: .medium))
                        .buttonStyle(.plain)
                        .foregroundStyle(.white.opacity(0.65))
                    }

                    HStack(spacing: 6) {
                        metricBadge(String(format: "F0 %.1f Hz", shell.f0MedianHz), tint: .cyan)
                        metricBadge(shell.eIhStatus, tint: shell.eIhStatus == "CLEAN" ? .green : .orange)
                        metricBadge(String(format: "%.1f ms", shell.elapsedMs), tint: .purple)
                    }

                    Text(shell.blendSummary)
                        .font(.system(size: 9.5, weight: .medium, design: .monospaced))
                        .foregroundStyle(.white.opacity(0.55))
                        .lineLimit(1)
                }
                .padding(9)
                .background(Color(red: 0.12, green: 0.36, blue: 0.38).opacity(0.28), in: RoundedRectangle(cornerRadius: 11, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 11, style: .continuous)
                        .strokeBorder(Color(red: 0.36, green: 0.94, blue: 0.78).opacity(0.45), lineWidth: 1)
                )
            } else {
                VStack(spacing: 5) {
                    Image(systemName: isDropTargeted ? "waveform.badge.plus" : "arrow.down.doc")
                        .font(.system(size: 18, weight: .medium))
                        .foregroundStyle(isDropTargeted ? Color(red: 0.36, green: 0.96, blue: 1.0) : .white.opacity(0.55))
                    Text(isDropTargeted ? "Release to extract URSHELL1" : "Drop a reference .WAV here")
                        .font(.system(size: 11.5, weight: .medium, design: .rounded))
                        .foregroundStyle(.white.opacity(0.80))
                    Text("Instant pure-Rust voice fingerprint & blend")
                        .font(.system(size: 9.5, weight: .regular, design: .monospaced))
                        .foregroundStyle(.white.opacity(0.42))
                }
                .frame(maxWidth: .infinity)
                .padding(.vertical, 12)
                .background(
                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                        .fill(isDropTargeted ? Color.cyan.opacity(0.16) : .black.opacity(0.24))
                )
                .overlay(
                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                        .strokeBorder(
                            isDropTargeted ? Color(red: 0.36, green: 0.96, blue: 1.0) : .white.opacity(0.16),
                            style: StrokeStyle(lineWidth: 1.2, dash: [5, 4])
                        )
                )
            }
        }
        .padding(12)
        .glassPanel(cornerRadius: 16)
        .onDrop(of: [UTType.fileURL], isTargeted: $isDropTargeted) { providers in
            handleWavDrop(providers: providers)
        }
    }

    private func metricBadge(_ text: String, tint: Color) -> some View {
        Text(text)
            .font(.system(size: 9, weight: .bold, design: .monospaced))
            .foregroundStyle(tint.opacity(0.95))
            .padding(.horizontal, 6)
            .padding(.vertical, 2.5)
            .background(tint.opacity(0.14), in: Capsule())
    }

    // MARK: - Center Stage

    private var centerStage: some View {
        VStack(spacing: 10) {
            // Hero Vocalist Stage
            VocalistStageView(
                audioLevel: bridge.audioLevel,
                isPlaying: bridge.isPlaying || bridge.activeVoiceCount > 0,
                isSynthesizing: bridge.isSynthesizing,
                sliders: bridge.sliders,
                activeTitle: bridge.selectedPreset?.name ?? "Ursula Voice",
                activeSubtitle: activeSubtitle,
                activeShell: bridge.activeShell
            )
            .frame(minHeight: 175, maxHeight: .infinity)

            // Error Banner (only when needed)
            if let err = bridge.errorBanner {
                HStack(spacing: 8) {
                    Image(systemName: "exclamationmark.triangle.fill")
                        .foregroundStyle(.orange)
                    Text(err)
                        .font(.system(size: 11, weight: .medium, design: .monospaced))
                        .foregroundStyle(.white.opacity(0.92))
                        .lineLimit(2)
                    Spacer()
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 8)
                .background(Color.red.opacity(0.24), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                .overlay(RoundedRectangle(cornerRadius: 10, style: .continuous).strokeBorder(Color.red.opacity(0.45), lineWidth: 1))
            }

            // Lyrics + MIDI CSV + Prompt-to-Sliders Bar
            VStack(spacing: 10) {
                HStack(spacing: 10) {
                    VStack(alignment: .leading, spacing: 4) {
                        Text("LYRICS")
                            .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                            .foregroundStyle(.white.opacity(0.52))
                        TextField("Enter lyrics…", text: $lyrics)
                            .textFieldStyle(.plain)
                            .font(.system(size: 13, weight: .medium, design: .rounded))
                            .padding(.horizontal, 11)
                            .padding(.vertical, 8)
                            .background(.black.opacity(0.32), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                            .overlay(RoundedRectangle(cornerRadius: 10, style: .continuous).strokeBorder(.white.opacity(0.11), lineWidth: 1))
                    }

                    VStack(alignment: .leading, spacing: 4) {
                        Text("MIDI NOTES (CSV)")
                            .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                            .foregroundStyle(.white.opacity(0.52))
                        TextField("60,64,67,71,69,67", text: $midiCSV)
                            .textFieldStyle(.plain)
                            .font(.system(size: 12.5, weight: .medium, design: .monospaced))
                            .padding(.horizontal, 11)
                            .padding(.vertical, 8)
                            .background(.black.opacity(0.32), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                            .overlay(RoundedRectangle(cornerRadius: 10, style: .continuous).strokeBorder(.white.opacity(0.11), lineWidth: 1))
                    }
                    .frame(width: 210)

                    tempoControl

                    VStack(alignment: .leading, spacing: 4) {
                        Text("STEREO")
                            .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                            .foregroundStyle(.white.opacity(0.52))
                        Toggle(isOn: $doubleTrack) {
                            Text("Double")
                                .font(.system(size: 11.5, weight: .semibold, design: .rounded))
                        }
                        .toggleStyle(.switch)
                        .controlSize(.small)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 6.5)
                        .background(.black.opacity(0.28), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                        .overlay(RoundedRectangle(cornerRadius: 10, style: .continuous).strokeBorder(.white.opacity(0.10), lineWidth: 1))
                    }
                }

                // Natural-language Prompt -> Sliders Bar
                HStack(spacing: 8) {
                    Image(systemName: "wand.and.stars")
                        .font(.system(size: 13))
                        .foregroundStyle(Color(red: 0.45, green: 0.90, blue: 1.0))

                    TextField("Describe timbre & expression (e.g. warm smoky jazz alto, soft breathy tails…)", text: $promptText)
                        .textFieldStyle(.plain)
                        .font(.system(size: 12.5, weight: .regular, design: .rounded))
                        .onSubmit {
                            Task { await bridge.compilePrompt(promptText) }
                        }

                    if !bridge.lastMatchedRules.isEmpty {
                        HStack(spacing: 4) {
                            ForEach(bridge.lastMatchedRules.prefix(4), id: \.self) { rule in
                                Text(rule)
                                    .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                                    .foregroundStyle(Color(red: 0.56, green: 0.92, blue: 1.0))
                                    .padding(.horizontal, 6)
                                    .padding(.vertical, 2.5)
                                    .background(Color.cyan.opacity(0.14), in: Capsule())
                            }
                        }
                    }

                    Button {
                        Task { await bridge.compilePrompt(promptText) }
                    } label: {
                        HStack(spacing: 5) {
                            if bridge.isCompilingPrompt {
                                ProgressView().controlSize(.mini)
                            }
                            Text("Prompt → Sliders")
                                .font(.system(size: 11.5, weight: .semibold, design: .rounded))
                        }
                        .foregroundStyle(.white)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 6.5)
                        .background(
                            LinearGradient(
                                colors: [Color(red: 0.25, green: 0.54, blue: 0.90), Color(red: 0.54, green: 0.34, blue: 0.92)],
                                startPoint: .leading,
                                endPoint: .trailing
                            ),
                            in: RoundedRectangle(cornerRadius: 9, style: .continuous)
                        )
                    }
                    .buttonStyle(.plain)
                }
                .padding(.horizontal, 11)
                .padding(.vertical, 7)
                .background(.black.opacity(0.32), in: RoundedRectangle(cornerRadius: 11, style: .continuous))
                .overlay(RoundedRectangle(cornerRadius: 11, style: .continuous).strokeBorder(.white.opacity(0.12), lineWidth: 1))
            }
            .padding(12)
            .glassPanel(cornerRadius: 16)

            // 6 Glass Expression Sliders (3 x 2 Grid) + Physics Acoustics Sculpt Selector
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 10) {
                    Text("GLASS EXPRESSION MATRIX")
                        .font(.system(size: 10, weight: .bold, design: .monospaced))
                        .foregroundStyle(.white.opacity(0.54))
                        .lineLimit(1)

                    Spacer(minLength: 6)

                    // Compact Dark Liquid Glass Physics Sculpt Selector
                    HStack(spacing: 3) {
                        Text("PHYSICS")
                            .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                            .foregroundStyle(.white.opacity(0.42))
                            .padding(.leading, 6)
                            .padding(.trailing, 3)

                        ForEach(PhysicsPreset.allCases) { preset in
                            let isSelected = bridge.selectedPhysics == preset
                            let accent = physicsAccent(for: preset)
                            Button {
                                withAnimation(.snappy(duration: 0.18)) {
                                    bridge.selectedPhysics = preset
                                }
                            } label: {
                                Text(preset.displayLabel)
                                    .font(.system(size: 10, weight: isSelected ? .semibold : .medium, design: .rounded))
                                    .foregroundStyle(isSelected ? .white : .white.opacity(0.58))
                                    .lineLimit(1)
                                    .padding(.horizontal, 8)
                                    .padding(.vertical, 4)
                                    .background(
                                        Group {
                                            if isSelected {
                                                Capsule()
                                                    .fill(
                                                        LinearGradient(
                                                            colors: [
                                                                accent.opacity(0.48),
                                                                Color(red: 0.42, green: 0.30, blue: 0.84).opacity(0.42)
                                                            ],
                                                            startPoint: .leading,
                                                            endPoint: .trailing
                                                        )
                                                    )
                                                    .overlay(Capsule().strokeBorder(accent.opacity(0.75), lineWidth: 1))
                                                    .shadow(color: accent.opacity(0.35), radius: 6)
                                            } else {
                                                Capsule().fill(.clear)
                                            }
                                        }
                                    )
                            }
                            .buttonStyle(.plain)
                        }
                    }
                    .padding(3)
                    .background(.black.opacity(0.30), in: Capsule())
                    .overlay(Capsule().strokeBorder(.white.opacity(0.11), lineWidth: 1))

                    Text("MODE: \(bridge.sliders.mode.uppercased())")
                        .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                        .foregroundStyle(Color(red: 0.56, green: 0.88, blue: 1.0).opacity(0.85))
                        .lineLimit(1)
                }

                carrierControlRow

                LazyVGrid(
                    columns: [
                        GridItem(.flexible(), spacing: 12),
                        GridItem(.flexible(), spacing: 12),
                        GridItem(.flexible(), spacing: 12)
                    ],
                    spacing: 10
                ) {
                    GlassExpressionSlider(
                        title: "BREATH",
                        value: $bridge.sliders.breath,
                        range: 0.0...1.0,
                        accent: Color(red: 0.32, green: 0.92, blue: 1.0),
                        format: { String(format: "%.0f%%", $0 * 100) }
                    )
                    GlassExpressionSlider(
                        title: "TENSION",
                        value: $bridge.sliders.tension,
                        range: -1.0...1.0,
                        accent: Color(red: 0.62, green: 0.48, blue: 1.0),
                        format: { String(format: "%+.0f%%", $0 * 100) }
                    )
                    GlassExpressionSlider(
                        title: "CHEST",
                        value: $bridge.sliders.chest,
                        range: -1.0...1.0,
                        accent: Color(red: 0.94, green: 0.52, blue: 0.68),
                        format: { String(format: "%+.0f%%", $0 * 100) }
                    )
                    GlassExpressionSlider(
                        title: "AIR",
                        value: $bridge.sliders.air,
                        range: 0.0...1.0,
                        accent: Color(red: 0.36, green: 0.96, blue: 0.82),
                        format: { String(format: "%.0f%%", $0 * 100) }
                    )
                    GlassExpressionSlider(
                        title: "BRIGHTNESS",
                        value: $bridge.sliders.brightness,
                        range: -1.0...1.0,
                        accent: Color(red: 0.98, green: 0.78, blue: 0.40),
                        format: { String(format: "%+.0f%%", $0 * 100) }
                    )
                    GlassExpressionSlider(
                        title: "FRY",
                        value: $bridge.sliders.fry,
                        range: 0.0...1.0,
                        accent: Color(red: 0.86, green: 0.44, blue: 0.98),
                        format: { String(format: "%.0f%%", $0 * 100) }
                    )
                }
            }
            .padding(12)
            .glassPanel(cornerRadius: 16)

            // Bottom Action & Transport Bar
            transportBar

            // Interactive 2-Octave Glass Piano + Live CoreMIDI 8-Voice Polyphonic Audition Strip
            PianoKeyboardView { midi, vowel, velocity in
                bridge.playLiveNote(midi: midi, vowel: vowel, velocity: velocity, prompt: promptText)
            }
        }
    }

    private var activeSubtitle: String {
        let singer = bridge.selectedPreset?.displayName ?? "Default Singer"
        let range = bridge.selectedPreset?.range?.label ?? "C4-B4"
        return "\(singer) · \(range) · \(bridge.selectedVocoder.shortLabel)"
    }

    // MARK: - Synthesize & Transport Bar

    private var transportBar: some View {
        VStack(spacing: 8) {
            HStack(spacing: 14) {
                // Primary Synthesize & Play (⌘↵)
                Button {
                    Task {
                        await bridge.synthesize(
                            lyrics: lyrics,
                            midiCSV: midiCSV,
                            prompt: promptText,
                            doubleTrack: doubleTrack
                        )
                    }
                } label: {
                    HStack(spacing: 8) {
                        if bridge.isSynthesizing {
                            ProgressView()
                                .controlSize(.small)
                                .tint(.white)
                        } else {
                            Image(systemName: "waveform.path.ecg")
                                .font(.system(size: 14, weight: .bold))
                        }
                        Text(bridge.isSynthesizing ? "Synthesizing…" : "Synthesize & Play")
                            .font(.system(size: 13.5, weight: .bold, design: .rounded))
                        Text("⌘↵")
                            .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(.black.opacity(0.24), in: RoundedRectangle(cornerRadius: 5, style: .continuous))
                    }
                    .foregroundStyle(.white)
                    .padding(.horizontal, 18)
                    .padding(.vertical, 10)
                    .background(
                        LinearGradient(
                            colors: [
                                Color(red: 0.18, green: 0.72, blue: 0.96),
                                Color(red: 0.48, green: 0.36, blue: 0.96)
                            ],
                            startPoint: .leading,
                            endPoint: .trailing
                        ),
                        in: RoundedRectangle(cornerRadius: 12, style: .continuous)
                    )
                    .overlay(
                        RoundedRectangle(cornerRadius: 12, style: .continuous)
                            .strokeBorder(.white.opacity(0.32), lineWidth: 1)
                    )
                    .shadow(color: Color.cyan.opacity(0.35), radius: 12, x: 0, y: 4)
                }
                .buttonStyle(.plain)
                .disabled(bridge.isSynthesizing)
                .keyboardShortcut(.return, modifiers: .command)

                // Play / Pause & Stop
                HStack(spacing: 6) {
                    Button {
                        bridge.togglePlayPause()
                    } label: {
                        Image(systemName: bridge.isPlaying ? "pause.fill" : "play.fill")
                            .font(.system(size: 13, weight: .semibold))
                            .frame(width: 34, height: 34)
                            .background(.white.opacity(0.08), in: Circle())
                            .overlay(Circle().strokeBorder(.white.opacity(0.14), lineWidth: 1))
                    }
                    .buttonStyle(.plain)
                    .disabled(!bridge.hasPlayableAudio)

                    Button {
                        bridge.stopPlayback()
                    } label: {
                        Image(systemName: "stop.fill")
                            .font(.system(size: 12, weight: .semibold))
                            .frame(width: 34, height: 34)
                            .background(.white.opacity(0.08), in: Circle())
                            .overlay(Circle().strokeBorder(.white.opacity(0.14), lineWidth: 1))
                    }
                    .buttonStyle(.plain)
                    .disabled(!bridge.hasPlayableAudio && bridge.activeVoiceCount == 0)
                }

                // Scrubber + Timecode
                VStack(spacing: 4) {
                    GeometryReader { geo in
                        let fraction = bridge.duration > 0 ? min(max(bridge.currentTime / bridge.duration, 0), 1) : 0
                        ZStack(alignment: .leading) {
                            Capsule()
                                .fill(.white.opacity(0.10))
                                .frame(height: 6)
                            Capsule()
                                .fill(
                                    LinearGradient(
                                        colors: [Color(red: 0.34, green: 0.94, blue: 1.0), Color(red: 0.62, green: 0.46, blue: 1.0)],
                                        startPoint: .leading,
                                        endPoint: .trailing
                                    )
                                )
                                .frame(width: max(6, geo.size.width * fraction), height: 6)
                        }
                        .frame(maxHeight: .infinity)
                        .contentShape(Rectangle())
                        .gesture(
                            DragGesture(minimumDistance: 0)
                                .onChanged { value in
                                    let f = value.location.x / max(geo.size.width, 1)
                                    bridge.seek(to: f)
                                }
                        )
                    }
                    .frame(height: 16)

                    HStack {
                        Text(formatTime(bridge.currentTime))
                        Spacer()
                        Text(formatTime(bridge.duration))
                    }
                    .font(.system(size: 9.5, weight: .medium, design: .monospaced))
                    .foregroundStyle(.white.opacity(0.50))
                }

                // Live 60 Hz mini level meter
                HStack(spacing: 3) {
                    ForEach(0..<10, id: \.self) { idx in
                        let threshold = Double(idx + 1) / 10.0
                        let active = bridge.audioLevel >= threshold * 0.88
                        RoundedRectangle(cornerRadius: 2)
                            .fill(
                                active
                                    ? (idx >= 8 ? Color.orange : Color(red: 0.34, green: 0.94, blue: 1.0))
                                    : Color.white.opacity(0.10)
                            )
                            .frame(width: 4, height: CGFloat(10 + idx * 2))
                    }
                }
                .padding(.horizontal, 8)

                if let wav = bridge.lastRenderedWAV {
                    Button {
                        NSWorkspace.shared.activateFileViewerSelecting([wav])
                    } label: {
                        Image(systemName: "folder")
                            .font(.system(size: 12, weight: .semibold))
                            .foregroundStyle(.white.opacity(0.8))
                            .frame(width: 34, height: 34)
                            .background(.white.opacity(0.08), in: Circle())
                            .overlay(Circle().strokeBorder(.white.opacity(0.14), lineWidth: 1))
                    }
                    .buttonStyle(.plain)
                    .help("Reveal rendered 48 kHz WAV in Finder")
                } else if bridge.isDiskFreePCM {
                    Text("RAM PCM")
                        .font(.system(size: 9, weight: .bold, design: .monospaced))
                        .foregroundStyle(Color(red: 0.36, green: 0.96, blue: 0.84))
                        .padding(.horizontal, 8)
                        .padding(.vertical, 5)
                        .background(Color(red: 0.14, green: 0.42, blue: 0.40).opacity(0.32), in: Capsule())
                        .overlay(Capsule().strokeBorder(Color(red: 0.36, green: 0.96, blue: 0.84).opacity(0.45), lineWidth: 1))
                        .help("Zero-disk in-RAM PCM streaming via AVAudioEngine")
                }
            }

            // Live ECHOGRAM Quality Badge + Active 8-Voice Polyphony Telemetry Strip
            if bridge.lastQuality != nil || bridge.activeVoiceCount > 0 {
                qualityTelemetryRow
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .glassPanel(cornerRadius: 16)
    }

    private var tempoControl: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("TEMPO")
                .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                .foregroundStyle(.white.opacity(0.52))
            HStack(spacing: 4) {
                Button {
                    bridge.tempo = max(40.0, (bridge.tempo - 2.0).rounded())
                } label: {
                    Image(systemName: "minus")
                        .font(.system(size: 10, weight: .bold))
                        .foregroundStyle(.white.opacity(0.78))
                        .frame(width: 20, height: 22)
                        .background(.white.opacity(0.07), in: RoundedRectangle(cornerRadius: 6, style: .continuous))
                }
                .buttonStyle(.plain)

                TextField(
                    "120",
                    value: Binding<Double>(
                        get: { bridge.tempo },
                        set: { bridge.tempo = min(max($0.rounded(), 40.0), 220.0) }
                    ),
                    format: .number.precision(.fractionLength(0))
                )
                .textFieldStyle(.plain)
                .multilineTextAlignment(.center)
                .font(.system(size: 12.5, weight: .bold, design: .monospaced))
                .foregroundStyle(Color(red: 0.45, green: 0.94, blue: 1.0))
                .frame(width: 38)

                Text("BPM")
                    .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                    .foregroundStyle(.white.opacity(0.45))

                Button {
                    bridge.tempo = min(220.0, (bridge.tempo + 2.0).rounded())
                } label: {
                    Image(systemName: "plus")
                        .font(.system(size: 10, weight: .bold))
                        .foregroundStyle(.white.opacity(0.78))
                        .frame(width: 20, height: 22)
                        .background(.white.opacity(0.07), in: RoundedRectangle(cornerRadius: 6, style: .continuous))
                }
                .buttonStyle(.plain)
            }
            .padding(.horizontal, 6)
            .padding(.vertical, 5)
            .background(.black.opacity(0.32), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: 10, style: .continuous).strokeBorder(.white.opacity(0.11), lineWidth: 1))
        }
        .help("Phrase synthesis tempo (40–220 BPM; auto-filled from .oscore import)")
    }

    private var carrierControlRow: some View {
        HStack(spacing: 8) {
            HStack(spacing: 3) {
                Text("CARRIER")
                    .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                    .foregroundStyle(.white.opacity(0.42))
                    .padding(.leading, 6)
                    .padding(.trailing, 3)

                ForEach(CarrierMode.uiPills) { mode in
                    carrierPillButton(mode)
                }
            }
            .padding(2.5)
            .background(.black.opacity(0.30), in: Capsule())
            .overlay(Capsule().strokeBorder(.white.opacity(0.11), lineWidth: 1))

            phaseModTogglePill

            Spacer(minLength: 4)

            Text(String(format: "%.0f BPM · %@", bridge.tempo, bridge.selectedCarrier.pillLabel))
                .font(.system(size: 9, weight: .semibold, design: .monospaced))
                .foregroundStyle(.white.opacity(0.46))
                .lineLimit(1)
        }
    }

    private func carrierPillButton(_ mode: CarrierMode) -> some View {
        let isSelected = bridge.selectedCarrier == mode
        let accent = carrierAccent(for: mode)
        return Button {
            withAnimation(.snappy(duration: 0.16)) {
                bridge.selectedCarrier = mode
            }
        } label: {
            Text(mode.pillLabel)
                .font(.system(size: 9.5, weight: isSelected ? .bold : .medium, design: .monospaced))
                .foregroundStyle(isSelected ? .white : .white.opacity(0.58))
                .lineLimit(1)
                .padding(.horizontal, 8)
                .padding(.vertical, 3.5)
                .background(
                    Group {
                        if isSelected {
                            Capsule()
                                .fill(
                                    LinearGradient(
                                        colors: [
                                            accent.opacity(0.52),
                                            Color(red: 0.44, green: 0.30, blue: 0.88).opacity(0.45)
                                        ],
                                        startPoint: .leading,
                                        endPoint: .trailing
                                    )
                                )
                                .overlay(Capsule().strokeBorder(accent.opacity(0.80), lineWidth: 0.9))
                                .shadow(color: accent.opacity(0.32), radius: 5)
                        } else {
                            Capsule().fill(.clear)
                        }
                    }
                )
        }
        .buttonStyle(.plain)
        .help("Physical excitation carrier: \(mode.displayLabel)")
    }

    private var phaseModTogglePill: some View {
        let active = bridge.phaseModNoise
        return Button {
            withAnimation(.snappy(duration: 0.16)) {
                bridge.phaseModNoise.toggle()
            }
        } label: {
            HStack(spacing: 5) {
                Circle()
                    .fill(active ? Color(red: 0.34, green: 0.96, blue: 0.84) : .white.opacity(0.28))
                    .frame(width: 6, height: 6)
                    .shadow(color: active ? Color.cyan.opacity(0.85) : .clear, radius: 4)
                Text("PHASE-MOD")
                    .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                    .foregroundStyle(active ? Color(red: 0.48, green: 0.98, blue: 0.90) : .white.opacity(0.56))
            }
            .padding(.horizontal, 9)
            .padding(.vertical, 4.5)
            .background(
                Capsule()
                    .fill(
                        active
                            ? Color(red: 0.14, green: 0.44, blue: 0.44).opacity(0.45)
                            : .black.opacity(0.28)
                    )
            )
            .overlay(
                Capsule().strokeBorder(
                    active
                        ? Color(red: 0.38, green: 0.96, blue: 0.86).opacity(0.75)
                        : .white.opacity(0.12),
                    lineWidth: 1
                )
            )
            .shadow(color: active ? Color.cyan.opacity(0.28) : .clear, radius: 6)
        }
        .buttonStyle(.plain)
        .help("Toggle FLAG_PHASE_MOD_NOISE in ursula_engine_synthesize_pcm_v2")
    }

    private var qualityTelemetryRow: some View {
        HStack(spacing: 10) {
            if let q = bridge.lastQuality {
                echogramBadge(q)
            }

            Spacer(minLength: 6)

            if bridge.activeVoiceCount > 0 {
                polyVoiceBadge(count: bridge.activeVoiceCount)
            }
        }
    }

    private func echogramBadge(_ q: PCMQualityReport) -> some View {
        let tint = echogramTint(for: q.echogramStatus)
        let f0Text = q.medianF0Hz > 1.0 ? String(format: "%.0f Hz", q.medianF0Hz) : "— Hz"
        let label = String(
            format: "E_ih %@ · %.0f/100 · %.1f dBFS · %@",
            q.echogramStatus,
            q.echogramVoidScore,
            q.peakDbfs,
            f0Text
        )
        let tooltip = String(
            format: "Live ursula_verify_pcm_json: RMS %.1f dBFS · E_ih %.1f dB · %.2fs @ %d Hz (%dch)",
            q.rmsDbfs,
            q.echogramEIhDb,
            q.durationSec,
            q.sampleRate,
            q.channels
        )
        return HStack(spacing: 6) {
            Circle()
                .fill(tint)
                .frame(width: 7, height: 7)
                .shadow(color: tint.opacity(0.8), radius: 4)
            Text(label)
                .font(.system(size: 10, weight: .bold, design: .monospaced))
                .foregroundStyle(tint.opacity(0.96))

            if q.clippedSamples > 0 {
                Text("CLIP \(q.clippedSamples)")
                    .font(.system(size: 9, weight: .bold, design: .monospaced))
                    .foregroundStyle(.orange)
                    .padding(.horizontal, 5)
                    .padding(.vertical, 1.5)
                    .background(Color.orange.opacity(0.18), in: Capsule())
            }
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 4)
        .background(tint.opacity(0.12), in: Capsule())
        .overlay(Capsule().strokeBorder(tint.opacity(0.38), lineWidth: 0.9))
        .help(tooltip)
    }

    private func polyVoiceBadge(count: Int) -> some View {
        HStack(spacing: 6) {
            HStack(spacing: 2.5) {
                ForEach(0..<8, id: \.self) { idx in
                    Circle()
                        .fill(
                            idx < count
                                ? Color(red: 0.38, green: 0.96, blue: 1.0)
                                : .white.opacity(0.16)
                        )
                        .frame(width: 4.5, height: 4.5)
                }
            }
            Text("POLY \(count)/8")
                .font(.system(size: 10, weight: .bold, design: .monospaced))
                .foregroundStyle(Color(red: 0.45, green: 0.96, blue: 1.0))
        }
        .padding(.horizontal, 9)
        .padding(.vertical, 4)
        .background(
            LinearGradient(
                colors: [
                    Color(red: 0.16, green: 0.46, blue: 0.64).opacity(0.40),
                    Color(red: 0.36, green: 0.24, blue: 0.66).opacity(0.36)
                ],
                startPoint: .leading,
                endPoint: .trailing
            ),
            in: Capsule()
        )
        .overlay(Capsule().strokeBorder(Color(red: 0.42, green: 0.94, blue: 1.0).opacity(0.55), lineWidth: 0.9))
        .shadow(color: Color.cyan.opacity(0.28), radius: 6)
    }

    // MARK: - Helpers

    private func carrierAccent(for mode: CarrierMode) -> Color {
        switch mode {
        case .modelDefault:
            return Color(red: 0.34, green: 0.86, blue: 1.0)
        case .lf:
            return Color(red: 0.36, green: 0.96, blue: 0.80)
        case .brass:
            return Color(red: 0.98, green: 0.74, blue: 0.34)
        case .bowed:
            return Color(red: 0.84, green: 0.50, blue: 1.0)
        case .reed:
            return Color(red: 0.96, green: 0.52, blue: 0.64)
        case .flat:
            return Color(red: 0.70, green: 0.80, blue: 0.92)
        }
    }

    private func echogramTint(for status: String) -> Color {
        switch status {
        case "CLEAN":
            return Color(red: 0.34, green: 0.96, blue: 0.72)
        case "UNVOICED":
            return Color(red: 0.56, green: 0.84, blue: 1.0)
        default:
            return Color(red: 1.0, green: 0.62, blue: 0.32)
        }
    }

    private func physicsAccent(for preset: PhysicsPreset) -> Color {
        switch preset {
        case .neutral:
            return Color(red: 0.32, green: 0.82, blue: 1.0)
        case .vocalSilk:
            return Color(red: 0.36, green: 0.96, blue: 0.82)
        case .operaticRing:
            return Color(red: 0.98, green: 0.72, blue: 0.34)
        case .breathyIntimate:
            return Color(red: 0.88, green: 0.48, blue: 0.98)
        }
    }

    private func formatTime(_ seconds: TimeInterval) -> String {
        let total = max(0, Int(seconds.rounded(.down)))
        return String(format: "%02d:%02d", total / 60, total % 60)
    }

    private func openOscoreFilePicker() {
        let panel = NSOpenPanel()
        panel.title = "Open OpenSing .oscore File"
        var allowed: [UTType] = [.json, .yaml]
        if let oscoreType = UTType(filenameExtension: "oscore") {
            allowed.insert(oscoreType, at: 0)
        }
        panel.allowedContentTypes = allowed
        panel.allowsMultipleSelection = false
        panel.canChooseDirectories = false
        if panel.runModal() == .OK, let url = panel.url {
            if let imported = try? bridge.importOscoreFile(url: url) {
                lyrics = imported.lyrics
                midiCSV = imported.midiCSV
                if let bpm = imported.bpm {
                    bridge.tempo = min(max(bpm.rounded(), 40.0), 220.0)
                }
            }
        }
    }

    private func exportWavFilePicker() {
        let panel = NSSavePanel()
        panel.title = "Export 48 kHz PCM16 WAV"
        panel.allowedContentTypes = [UTType.wav]
        let slug = bridge.selectedPreset?.voiceSlug ?? "ursula"
        panel.nameFieldStringValue = "ursula_\(slug).wav"
        panel.canCreateDirectories = true
        if panel.runModal() == .OK, let url = panel.url {
            _ = try? bridge.exportCurrentBufferToWAV(url: url)
        }
    }

    private func openWavFilePicker() {
        let panel = NSOpenPanel()
        panel.title = "Select Reference WAV for URSHELL1 Voice Cloning"
        panel.allowedContentTypes = [UTType.wav]
        panel.allowsMultipleSelection = false
        panel.canChooseDirectories = false
        if panel.runModal() == .OK, let url = panel.url {
            Task {
                await bridge.cloneShell(wavURL: url)
            }
        }
    }

    private func handleWavDrop(providers: [NSItemProvider]) -> Bool {
        guard let provider = providers.first(where: { $0.hasItemConformingToTypeIdentifier(UTType.fileURL.identifier) }) else {
            return false
        }
        provider.loadItem(forTypeIdentifier: UTType.fileURL.identifier, options: nil) { item, _ in
            let url: URL?
            if let data = item as? Data {
                url = URL(dataRepresentation: data, relativeTo: nil)
            } else if let direct = item as? URL {
                url = direct
            } else {
                url = nil
            }
            guard let url, url.pathExtension.lowercased() == "wav" else { return }
            Task { @MainActor in
                await bridge.cloneShell(wavURL: url)
            }
        }
        return true
    }
}

// MARK: - Glass Expression Slider

private struct GlassExpressionSlider: View {
    let title: String
    @Binding var value: Double
    let range: ClosedRange<Double>
    let accent: Color
    let format: (Double) -> String

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(title)
                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                    .foregroundStyle(.white.opacity(0.68))
                Spacer()
                Text(format(value))
                    .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                    .foregroundStyle(accent)
            }

            Slider(value: $value, in: range)
                .tint(accent)
                .controlSize(.small)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 8)
        .background(.black.opacity(0.24), in: RoundedRectangle(cornerRadius: 11, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 11, style: .continuous)
                .strokeBorder(.white.opacity(0.09), lineWidth: 1)
        )
    }
}

// MARK: - Glass Panel Modifier

extension View {
    func glassPanel(cornerRadius: CGFloat = 16) -> some View {
        self
            .background(.ultraThinMaterial.opacity(0.76), in: RoundedRectangle(cornerRadius: cornerRadius, style: .continuous))
            .background(
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .fill(Color(red: 0.06, green: 0.075, blue: 0.12).opacity(0.55))
            )
            .overlay(
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .strokeBorder(
                        LinearGradient(
                            colors: [.white.opacity(0.20), .white.opacity(0.06)],
                            startPoint: .topLeading,
                            endPoint: .bottomTrailing
                        ),
                        lineWidth: 1
                    )
            )
    }
}
