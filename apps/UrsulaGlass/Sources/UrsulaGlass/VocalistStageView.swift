import SwiftUI

/// Dark Liquid Glass vocal resonance stage featuring a bespoke vector female vocalist silhouette,
/// glowing cyan/violet formant rings, and reactive mouth/throat harmonic ribbons driven by live `audioLevel`.
struct VocalistStageView: View {
    let audioLevel: Double
    let isPlaying: Bool
    let isSynthesizing: Bool
    let sliders: ExpressionSliders
    let activeTitle: String
    let activeSubtitle: String
    let activeShell: ClonedShellInfo?

    var body: some View {
        ZStack {
            // Frosted dark liquid-glass stage backdrop
            RoundedRectangle(cornerRadius: 20, style: .continuous)
                .fill(
                    LinearGradient(
                        colors: [
                            Color(red: 0.055, green: 0.072, blue: 0.115).opacity(0.88),
                            Color(red: 0.035, green: 0.044, blue: 0.078).opacity(0.94)
                        ],
                        startPoint: .topLeading,
                        endPoint: .bottomTrailing
                    )
                )
                .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 20, style: .continuous))

            TimelineView(.animation(minimumInterval: 1.0 / 60.0)) { timeline in
                let t = timeline.date.timeIntervalSinceReferenceDate
                Canvas { context, size in
                    drawAcousticGrid(in: &context, size: size)
                    drawFormantRings(in: &context, size: size, time: t)
                    drawHarmonicRibbons(in: &context, size: size, time: t)
                    drawVocalistSilhouette(in: &context, size: size, time: t)
                    drawMouthResonanceAura(in: &context, size: size, time: t)
                }
            }
            .clipShape(RoundedRectangle(cornerRadius: 20, style: .continuous))

            // Top HUD overlay
            VStack {
                HStack(alignment: .top) {
                    VStack(alignment: .leading, spacing: 3) {
                        Text(activeTitle)
                            .font(.system(size: 15, weight: .semibold, design: .rounded))
                            .foregroundStyle(.white.opacity(0.95))
                        Text(activeSubtitle)
                            .font(.system(size: 11, weight: .medium, design: .monospaced))
                            .foregroundStyle(Color(red: 0.56, green: 0.85, blue: 0.98).opacity(0.85))
                    }
                    .padding(.horizontal, 12)
                    .padding(.vertical, 8)
                    .background(.ultraThinMaterial.opacity(0.65), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: 12, style: .continuous)
                            .strokeBorder(.white.opacity(0.12), lineWidth: 1)
                    )

                    Spacer()

                    HStack(spacing: 8) {
                        if let shell = activeShell {
                            HStack(spacing: 6) {
                                Circle()
                                    .fill(Color(red: 0.36, green: 0.94, blue: 0.78))
                                    .frame(width: 7, height: 7)
                                Text("URSHELL1 · \(shell.name)")
                                    .font(.system(size: 11, weight: .semibold, design: .monospaced))
                                    .foregroundStyle(.white.opacity(0.92))
                            }
                            .padding(.horizontal, 10)
                            .padding(.vertical, 6)
                            .background(Color(red: 0.14, green: 0.42, blue: 0.44).opacity(0.42), in: Capsule())
                            .overlay(Capsule().strokeBorder(Color(red: 0.36, green: 0.94, blue: 0.78).opacity(0.45), lineWidth: 1))
                        }

                        // Live vocal energy pill
                        HStack(spacing: 6) {
                            Circle()
                                .fill(isSynthesizing ? Color.orange : (isPlaying ? Color(red: 0.35, green: 0.92, blue: 1.0) : Color.white.opacity(0.35)))
                                .frame(width: 7, height: 7)
                                .shadow(color: isPlaying ? Color.cyan : .clear, radius: 6)
                            Text(isSynthesizing ? "SYNTHESIZING" : (isPlaying ? String(format: "LEVEL %02d%%", Int(audioLevel * 100)) : "IDLE"))
                                .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                                .foregroundStyle(.white.opacity(0.82))
                        }
                        .padding(.horizontal, 10)
                        .padding(.vertical, 6)
                        .background(.black.opacity(0.38), in: Capsule())
                        .overlay(Capsule().strokeBorder(.white.opacity(0.12), lineWidth: 1))
                    }
                }

                Spacer()

                // Frequency axis markers along bottom edge
                HStack {
                    ForEach(["20 Hz", "250 Hz", "1 kHz", "2 kHz", "5 kHz", "10 kHz", "20 kHz"], id: \.self) { label in
                        Text(label)
                            .font(.system(size: 9.5, weight: .medium, design: .monospaced))
                            .foregroundStyle(.white.opacity(0.34))
                        if label != "20 kHz" {
                            Spacer()
                        }
                    }
                }
                .padding(.horizontal, 14)
                .padding(.bottom, 6)
            }
            .padding(14)
        }
        .overlay(
            RoundedRectangle(cornerRadius: 20, style: .continuous)
                .strokeBorder(
                    LinearGradient(
                        colors: [
                            Color.white.opacity(0.24),
                            Color(red: 0.35, green: 0.78, blue: 1.0).opacity(0.18),
                            Color(red: 0.65, green: 0.42, blue: 1.0).opacity(0.16),
                            Color.white.opacity(0.06)
                        ],
                        startPoint: .topLeading,
                        endPoint: .bottomTrailing
                    ),
                    lineWidth: 1.1
                )
        )
        .shadow(color: .black.opacity(0.45), radius: 22, x: 0, y: 12)
    }

    // MARK: - Canvas Drawing Layers

    private func drawAcousticGrid(in context: inout GraphicsContext, size: CGSize) {
        let cols = 12
        let rows = 6
        var grid = Path()
        for c in 1..<cols {
            let x = size.width * CGFloat(c) / CGFloat(cols)
            grid.move(to: CGPoint(x: x, y: 14))
            grid.addLine(to: CGPoint(x: x, y: size.height - 24))
        }
        for r in 1..<rows {
            let y = size.height * CGFloat(r) / CGFloat(rows)
            grid.move(to: CGPoint(x: 14, y: y))
            grid.addLine(to: CGPoint(x: size.width - 14, y: y))
        }
        context.stroke(grid, with: .color(.white.opacity(0.045)), lineWidth: 0.75)
    }

    private func drawFormantRings(in context: inout GraphicsContext, size: CGSize, time: TimeInterval) {
        let headCenter = CGPoint(x: size.width * 0.34, y: size.height * 0.46)
        let energy = isSynthesizing ? (0.35 + 0.15 * sin(time * 5.0)) : max(audioLevel, 0.06 + 0.03 * sin(time * 1.8))
        let brightnessShift = sliders.brightness * 12.0
        let baseRadius = min(size.width, size.height) * 0.24

        let ringConfigs: [(scale: CGFloat, color: Color, phase: Double, width: CGFloat)] = [
            (0.74, Color(red: 0.25, green: 0.90, blue: 1.0), 0.0, 1.5),
            (1.02, Color(red: 0.56, green: 0.46, blue: 1.0), 1.4, 1.3),
            (1.32, Color(red: 0.34, green: 0.80, blue: 0.98), 2.7, 1.0),
            (1.62, Color(red: 0.78, green: 0.48, blue: 0.96), 4.1, 0.8)
        ]

        for ring in ringConfigs {
            let pulse = 1.0 + energy * 0.16 * (0.7 + 0.3 * sin(time * 3.8 + ring.phase))
            let r = baseRadius * ring.scale * CGFloat(pulse) + CGFloat(brightnessShift * 0.4)
            let rect = CGRect(x: headCenter.x - r, y: headCenter.y - r, width: r * 2, height: r * 2)
            let alpha = 0.14 + energy * 0.34
            context.stroke(
                Path(ellipseIn: rect),
                with: .color(ring.color.opacity(alpha)),
                lineWidth: ring.width + CGFloat(energy * 1.4)
            )
        }

        // Soft ambient radial halo behind vocalist
        let haloRadius = baseRadius * 1.9
        let haloRect = CGRect(
            x: headCenter.x - haloRadius,
            y: headCenter.y - haloRadius,
            width: haloRadius * 2,
            height: haloRadius * 2
        )
        context.fill(
            Path(ellipseIn: haloRect),
            with: .radialGradient(
                Gradient(colors: [
                    Color(red: 0.26, green: 0.78, blue: 1.0).opacity(0.16 + energy * 0.20),
                    Color(red: 0.55, green: 0.35, blue: 0.95).opacity(0.08 + energy * 0.12),
                    Color.clear
                ]),
                center: headCenter,
                startRadius: 8,
                endRadius: haloRadius
            )
        )
    }

    private func drawHarmonicRibbons(in context: inout GraphicsContext, size: CGSize, time: TimeInterval) {
        let mouthOrigin = CGPoint(x: size.width * 0.415, y: size.height * 0.475)
        let energy = isSynthesizing ? (0.45 + 0.15 * sin(time * 6.0)) : max(audioLevel, 0.08)
        let airBoost = 0.7 + sliders.air * 0.8
        let spanX = size.width * 0.56

        let ribbons: [(freq: Double, speed: Double, amp: Double, phase: Double, colors: [Color], lineWidth: CGFloat)] = [
            (2.2, 3.6, 30.0, 0.0, [Color(red: 0.32, green: 0.95, blue: 1.0), Color(red: 0.62, green: 0.50, blue: 1.0), Color(red: 1.0, green: 0.68, blue: 0.54)], 2.4),
            (3.1, 4.4, 22.0, 1.1, [Color(red: 0.44, green: 0.82, blue: 1.0), Color(red: 0.74, green: 0.45, blue: 1.0), Color(red: 0.32, green: 0.92, blue: 0.86)], 1.7),
            (4.4, 5.2, 15.0, 2.3, [Color(red: 0.66, green: 0.48, blue: 1.0), Color(red: 0.36, green: 0.88, blue: 1.0), Color(red: 0.96, green: 0.56, blue: 0.76)], 1.2),
            (1.6, 2.7, 38.0, 3.5, [Color(red: 0.28, green: 0.76, blue: 0.98).opacity(0.65), Color(red: 0.58, green: 0.40, blue: 0.95).opacity(0.55), Color.clear], 1.1)
        ]

        let steps = 90
        for ribbon in ribbons {
            var path = Path()
            for i in 0...steps {
                let u = Double(i) / Double(steps)
                let x = mouthOrigin.x + CGFloat(u) * spanX
                // Tapered envelope: tight at lips, expands gracefully into the room, fades at right edge
                let env = sin(min(u * 2.2, 1.0) * .pi * 0.5) * pow(1.0 - u, 0.35)
                let wave = sin(u * ribbon.freq * .pi * 2.0 - time * ribbon.speed + ribbon.phase)
                    + 0.35 * sin(u * ribbon.freq * 2.1 * .pi * 2.0 - time * (ribbon.speed * 1.35))
                let yOffset = wave * ribbon.amp * (0.28 + energy * 1.15) * airBoost * env
                let pt = CGPoint(x: x, y: mouthOrigin.y + CGFloat(yOffset))
                if i == 0 {
                    path.move(to: pt)
                } else {
                    path.addLine(to: pt)
                }
            }

            let grad = GraphicsContext.Shading.linearGradient(
                Gradient(colors: ribbon.colors),
                startPoint: mouthOrigin,
                endPoint: CGPoint(x: mouthOrigin.x + spanX, y: mouthOrigin.y)
            )
            context.stroke(
                path,
                with: grad,
                style: StrokeStyle(lineWidth: ribbon.lineWidth + CGFloat(energy * 1.5), lineCap: .round, lineJoin: .round)
            )
        }
    }

    private func drawVocalistSilhouette(in context: inout GraphicsContext, size: CGSize, time: TimeInterval) {
        // Coordinate helper normalized around the vocalist stage anchor (facing right)
        let scale = min(size.width * 0.42, size.height * 0.88)
        let origin = CGPoint(x: size.width * 0.21, y: size.height * 0.11)
        func p(_ x: CGFloat, _ y: CGFloat) -> CGPoint {
            CGPoint(x: origin.x + x * scale, y: origin.y + y * scale)
        }

        let energy = isSynthesizing ? 0.38 : audioLevel
        let jawOpen = CGFloat(0.012 + energy * 0.026)

        // Bespoke vector female vocalist side-profile silhouette (head, face, parted singing lips, neck, shoulders)
        var body = Path()
        // Back of shoulder -> sweep up hair crown
        body.move(to: p(0.06, 0.98))
        body.addCurve(to: p(0.24, 0.72), control1: p(0.09, 0.84), control2: p(0.18, 0.78))
        // Back of neck & flowing hair
        body.addCurve(to: p(0.18, 0.44), control1: p(0.20, 0.64), control2: p(0.14, 0.56))
        body.addCurve(to: p(0.27, 0.14), control1: p(0.16, 0.30), control2: p(0.19, 0.18))
        // Crown -> forehead
        body.addCurve(to: p(0.54, 0.13), control1: p(0.35, 0.08), control2: p(0.47, 0.08))
        body.addCurve(to: p(0.64, 0.27), control1: p(0.60, 0.17), control2: p(0.63, 0.22))
        // Brow & nose bridge -> delicate nose tip
        body.addCurve(to: p(0.69, 0.37), control1: p(0.65, 0.31), control2: p(0.68, 0.34))
        body.addCurve(to: p(0.65, 0.40), control1: p(0.695, 0.39), control2: p(0.67, 0.40))
        // Upper lip
        body.addCurve(to: p(0.675, 0.435), control1: p(0.655, 0.415), control2: p(0.675, 0.425))
        // Parted singing mouth (opens slightly with live audioLevel!)
        body.addCurve(to: p(0.645, 0.455 + jawOpen * 0.4), control1: p(0.66, 0.445), control2: p(0.65, 0.45))
        // Lower lip -> chin
        body.addCurve(to: p(0.665, 0.475 + jawOpen), control1: p(0.655, 0.465 + jawOpen * 0.7), control2: p(0.668, 0.47 + jawOpen))
        body.addCurve(to: p(0.615, 0.56 + jawOpen * 0.6), control1: p(0.655, 0.52 + jawOpen * 0.8), control2: p(0.64, 0.555 + jawOpen * 0.6))
        // Jawline -> front of throat
        body.addCurve(to: p(0.515, 0.61), control1: p(0.57, 0.575), control2: p(0.535, 0.585))
        body.addCurve(to: p(0.54, 0.76), control1: p(0.505, 0.67), control2: p(0.52, 0.72))
        // Collarbone -> front chest/shoulder
        body.addCurve(to: p(0.68, 0.98), control1: p(0.59, 0.82), control2: p(0.66, 0.89))
        body.closeSubpath()

        // Translucent liquid-glass silhouette fill
        context.fill(
            body,
            with: .linearGradient(
                Gradient(colors: [
                    Color(red: 0.16, green: 0.34, blue: 0.52).opacity(0.46),
                    Color(red: 0.24, green: 0.18, blue: 0.46).opacity(0.42),
                    Color(red: 0.08, green: 0.14, blue: 0.26).opacity(0.58)
                ]),
                startPoint: p(0.55, 0.10),
                endPoint: p(0.20, 0.98)
            )
        )

        // Glowing rim contour
        context.stroke(
            body,
            with: .linearGradient(
                Gradient(colors: [
                    Color(red: 0.44, green: 0.95, blue: 1.0).opacity(0.75 + energy * 0.25),
                    Color(red: 0.68, green: 0.52, blue: 1.0).opacity(0.65),
                    Color(red: 0.30, green: 0.72, blue: 0.96).opacity(0.35)
                ]),
                startPoint: p(0.66, 0.22),
                endPoint: p(0.18, 0.95)
            ),
            lineWidth: 1.8
        )

        // Subtle flowing hair & cranial wireframe contour lines
        var hairLines = Path()
        hairLines.move(to: p(0.48, 0.13))
        hairLines.addCurve(to: p(0.24, 0.56), control1: p(0.32, 0.20), control2: p(0.25, 0.38))
        hairLines.move(to: p(0.40, 0.14))
        hairLines.addCurve(to: p(0.19, 0.62), control1: p(0.26, 0.24), control2: p(0.20, 0.44))
        context.stroke(hairLines, with: .color(Color.white.opacity(0.14)), lineWidth: 1.0)

        // Stylized internal vocal tract / pharynx resonance channel
        var tract = Path()
        tract.move(to: p(0.62, 0.455 + jawOpen * 0.35))
        tract.addCurve(to: p(0.47, 0.48), control1: p(0.55, 0.45), control2: p(0.50, 0.455))
        tract.addCurve(to: p(0.45, 0.78), control1: p(0.45, 0.56), control2: p(0.45, 0.68))

        let tractAlpha = 0.28 + energy * 0.62 + 0.06 * sin(time * 4.0)
        context.stroke(
            tract,
            with: .linearGradient(
                Gradient(colors: [
                    Color(red: 0.42, green: 0.98, blue: 1.0).opacity(tractAlpha),
                    Color(red: 0.74, green: 0.46, blue: 1.0).opacity(tractAlpha * 0.85),
                    Color(red: 0.98, green: 0.52, blue: 0.62).opacity(tractAlpha * 0.6)
                ]),
                startPoint: p(0.62, 0.45),
                endPoint: p(0.45, 0.78)
            ),
            style: StrokeStyle(lineWidth: 4.5 + CGFloat(energy * 4.5), lineCap: .round)
        )
    }

    private func drawMouthResonanceAura(in context: inout GraphicsContext, size: CGSize, time: TimeInterval) {
        let energy = isSynthesizing ? (0.42 + 0.14 * sin(time * 7.0)) : audioLevel
        let mouthCenter = CGPoint(x: size.width * 0.41, y: size.height * 0.475)
        let throatCenter = CGPoint(x: size.width * 0.355, y: size.height * 0.61)

        // Reactive mouth aura
        let mouthR = CGFloat(24.0 + energy * 56.0 + 4.0 * sin(time * 5.5))
        let mouthRect = CGRect(x: mouthCenter.x - mouthR, y: mouthCenter.y - mouthR, width: mouthR * 2, height: mouthR * 2)
        context.fill(
            Path(ellipseIn: mouthRect),
            with: .radialGradient(
                Gradient(colors: [
                    Color(red: 0.45, green: 0.98, blue: 1.0).opacity(0.22 + energy * 0.60),
                    Color(red: 0.64, green: 0.46, blue: 1.0).opacity(0.10 + energy * 0.28),
                    Color.clear
                ]),
                center: mouthCenter,
                startRadius: 2,
                endRadius: mouthR
            )
        )

        // Reactive throat/chest resonance aura (scales with chest slider + live level)
        let chestBoost = max(0.2, 0.6 + sliders.chest * 0.4)
        let throatR = CGFloat((18.0 + energy * 42.0) * chestBoost)
        let throatRect = CGRect(x: throatCenter.x - throatR, y: throatCenter.y - throatR, width: throatR * 2, height: throatR * 2)
        context.fill(
            Path(ellipseIn: throatRect),
            with: .radialGradient(
                Gradient(colors: [
                    Color(red: 0.84, green: 0.46, blue: 1.0).opacity(0.16 + energy * 0.48),
                    Color(red: 0.30, green: 0.84, blue: 1.0).opacity(0.06 + energy * 0.22),
                    Color.clear
                ]),
                center: throatCenter,
                startRadius: 2,
                endRadius: throatR
            )
        )
    }
}
