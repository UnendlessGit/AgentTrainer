import ATCore
import ATModel
import SwiftUI

/// Colours for the inside view: one for the heatmap scale, a palette for per-action maps and for
/// the mind map's situations.
enum InsidePalette {
    static let actions: [(Double, Double, Double)] = [(1.0, 0.33, 0.33), (0.30, 0.62, 1.0), (0.32, 0.88, 0.47), (1.0, 0.76, 0.22)]
    static func action(_ i: Int) -> Color { let c = actions[i % actions.count]; return Color(red: c.0, green: c.1, blue: c.2) }

    static let situations: [Color] = [Color(red: 0.62, green: 0.48, blue: 1), Color(red: 0.25, green: 0.78, blue: 0.95), Color(red: 1, green: 0.55, blue: 0.3),
                                      Color(red: 0.4, green: 0.88, blue: 0.5), Color(red: 1, green: 0.42, blue: 0.62), Color(red: 1, green: 0.82, blue: 0.3),
                                      Color(red: 0.55, green: 0.72, blue: 1), Color(red: 0.85, green: 0.5, blue: 0.95), Color(white: 0.55)]
    static func situation(_ i: Int, of labels: [String]) -> Color {
        i < labels.count && labels[i] == "Other" ? Color(white: 0.5) : situations[i % (situations.count - 1)]
    }

    /// Heat colour scale: deep violet → magenta → orange → yellow, alpha rising with heat.
    static func heat(_ t: Float) -> (UInt8, UInt8, UInt8, UInt8) {
        let v = max(0, min(1, t))
        let stops: [(Float, Float, Float, Float)] = [(0, 0.25, 0.05, 0.55), (0.35, 0.75, 0.1, 0.65), (0.65, 1, 0.45, 0.15), (1, 1, 0.95, 0.35)]
        var c = stops.last!
        for i in 1 ..< stops.count where v <= stops[i].0 {
            let a = stops[i - 1], b = stops[i], k = (v - a.0) / max(b.0 - a.0, 1e-6)
            c = (v, a.1 + (b.1 - a.1) * k, a.2 + (b.2 - a.2) * k, a.3 + (b.3 - a.3) * k)
            break
        }
        let alpha = min(1, pow(v, 0.75) * 0.92)
        return (UInt8(c.1 * 255), UInt8(c.2 * 255), UInt8(c.3 * 255), UInt8(alpha * 255))
    }
}

/// Turns grid heat values into a small RGBA image (scaled up smoothly when drawn).
enum HeatImage {
    /// `grid` rows × `columns` (0: square) of values, row-major.
    static func single(_ values: [Float], grid: Int, columns: Int = 0) -> CGImage? {
        let cols = columns > 0 ? columns : grid
        guard grid > 0, values.count == grid * cols else { return nil }
        var px = [UInt8](repeating: 0, count: grid * cols * 4)
        for i in 0 ..< values.count {
            let (r, g, b, a) = InsidePalette.heat(values[i])
            px[i * 4] = UInt8(Int(r) * Int(a) / 255); px[i * 4 + 1] = UInt8(Int(g) * Int(a) / 255); px[i * 4 + 2] = UInt8(Int(b) * Int(a) / 255); px[i * 4 + 3] = a
        }
        return make(px, grid, cols)
    }

    /// Per-action maps blended: each cell takes the colours of the actions it pushes, by strength.
    static func blended(_ heats: [[Float]], grid: Int, columns: Int = 0) -> CGImage? {
        let cols = columns > 0 ? columns : grid
        guard grid > 0, !heats.isEmpty, heats.allSatisfy({ $0.count == grid * cols }) else { return nil }
        var px = [UInt8](repeating: 0, count: grid * cols * 4)
        for i in 0 ..< grid * cols {
            var r = 0.0, g = 0.0, b = 0.0, total = 0.0, peak = 0.0
            for (k, h) in heats.enumerated() {
                let v = Double(max(0, h[i]))
                let c = InsidePalette.actions[k % InsidePalette.actions.count]
                r += c.0 * v; g += c.1 * v; b += c.2 * v; total += v; peak = max(peak, v)
            }
            guard total > 0 else { continue }
            let a = min(1, pow(peak, 0.75) * 0.92)
            px[i * 4] = UInt8(min(255, r / total * 255 * a)); px[i * 4 + 1] = UInt8(min(255, g / total * 255 * a)); px[i * 4 + 2] = UInt8(min(255, b / total * 255 * a))
            px[i * 4 + 3] = UInt8(a * 255)
        }
        return make(px, grid, cols)
    }

    private static func make(_ px: [UInt8], _ rows: Int, _ cols: Int) -> CGImage? {
        guard let provider = CGDataProvider(data: Data(px) as CFData) else { return nil }
        return CGImage(width: cols, height: rows, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: cols * 4, space: CGColorSpaceCreateDeviceRGB(),
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue), provider: provider, decode: nil,
                       shouldInterpolate: true, intent: .defaultIntent)
    }
}

/// The AI's view with the inside view's heatmap over it.
struct AIViewWithHeat: View {
    let image: CGImage?
    var heat: [Float]?
    var actionHeats: [Insight.ActionHeat] = []
    var grid: Int = 0
    /// Heatmap columns (0: as many as rows).
    var columns: Int = 0
    var mode: InsightHeatmapMode = .off
    var opacity: Double = 0.7
    var size: CGFloat = 160
    var corner: CGFloat = 10

    var body: some View {
        ZStack {
            Group {
                if let image { Image(decorative: image, scale: 1).interpolation(.none).resizable() } else { Rectangle().fill(Color.black) }
            }
            if let overlay {
                Image(decorative: overlay, scale: 1).interpolation(.high).resizable()
                    .opacity(opacity)
                    .transition(.opacity)
            }
        }
        .frame(width: size, height: height)
        .clipShape(RoundedRectangle(cornerRadius: corner, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: corner, style: .continuous).strokeBorder(Theme.hairlineStrong))
    }

    /// `size` is the width; widescreen pictures are shorter.
    private var height: CGFloat {
        guard let image, image.width > 0 else { return size }
        return (size * CGFloat(image.height) / CGFloat(image.width)).rounded()
    }

    private var overlay: CGImage? {
        switch mode {
        case .perAction: HeatImage.blended(actionHeats.map(\.values), grid: grid, columns: columns)
        case .decision, .encoding: heat.flatMap { HeatImage.single($0, grid: grid, columns: columns) }
        case .off: nil
        }
    }
}

/// What the heatmap means, under the AI view.
struct HeatLegend: View {
    let mode: InsightHeatmapMode
    var actionHeats: [Insight.ActionHeat] = []
    var scale: CGFloat = 1

    var body: some View {
        let s = scale
        Group {
            switch mode {
            case .perAction:
                if actionHeats.isEmpty {
                    Text("No clear action yet").foregroundStyle(Theme.muted)
                } else {
                    HStack(spacing: 8 * s) {
                        ForEach(Array(actionHeats.enumerated()), id: \.element.id) { i, h in
                            HStack(spacing: 4 * s) {
                                Circle().fill(InsidePalette.action(i)).frame(width: 7 * s, height: 7 * s)
                                Text(h.label).foregroundStyle(Theme.text2).lineLimit(1)
                            }
                        }
                    }
                }
            case .decision:
                HStack(spacing: 6 * s) {
                    LinearGradient(colors: [Color(red: 0.25, green: 0.05, blue: 0.55), Color(red: 0.75, green: 0.1, blue: 0.65), Color(red: 1, green: 0.45, blue: 0.15), Color(red: 1, green: 0.95, blue: 0.35)],
                                   startPoint: .leading, endPoint: .trailing).frame(width: 34 * s, height: 5 * s).clipShape(Capsule())
                    Text("what drives its choice").foregroundStyle(Theme.muted)
                }
            case .encoding:
                HStack(spacing: 6 * s) {
                    LinearGradient(colors: [Color(red: 0.25, green: 0.05, blue: 0.55), Color(red: 1, green: 0.95, blue: 0.35)], startPoint: .leading, endPoint: .trailing)
                        .frame(width: 34 * s, height: 5 * s).clipShape(Capsule())
                    Text("what its eye picks up").foregroundStyle(Theme.muted)
                }
            case .off: EmptyView()
            }
        }
        .font(.system(size: 10 * s, weight: .medium))
    }
}

/// What it's about to do: likely keys and clicks, mouse direction, confidence.
struct IntentPanel: View {
    let keys: [Insight.Likelihood]
    let pointer: [Insight.Likelihood]
    let mouse: Insight.Mouse?
    let confidence: Float
    var scale: CGFloat = 1
    var rows = 4

    var body: some View {
        let s = scale
        let top = Array((keys + pointer).sorted { $0.p > $1.p }.prefix(rows))
        HStack(alignment: .top, spacing: 12 * s) {
            VStack(alignment: .leading, spacing: 5 * s) {
                Text("ABOUT TO").font(.system(size: 9 * s, weight: .bold)).tracking(0.8).foregroundStyle(Theme.muted)
                if top.isEmpty {
                    Text("nothing likely").font(.system(size: 11 * s)).foregroundStyle(Theme.muted)
                }
                ForEach(top) { l in
                    HStack(spacing: 6 * s) {
                        Text(short(l.label)).font(.system(size: 10.5 * s, weight: .semibold)).foregroundStyle(Theme.text)
                            .frame(width: 44 * s, alignment: .leading).lineLimit(1)
                        GeometryReader { g in
                            ZStack(alignment: .leading) {
                                Capsule().fill(Color.white.opacity(0.08))
                                Capsule().fill(LinearGradient(colors: [Theme.ai.opacity(0.7), Theme.ai], startPoint: .leading, endPoint: .trailing))
                                    .frame(width: max(3 * s, g.size.width * CGFloat(l.p)))
                            }
                        }
                        .frame(width: 70 * s, height: 6 * s)
                        Text("\(Int((l.p * 100).rounded()))%").font(.system(size: 10 * s, design: .monospaced)).foregroundStyle(Theme.text2)
                            .frame(width: 30 * s, alignment: .trailing)
                    }
                    .animation(.easeOut(duration: 0.25), value: l.p)
                }
            }
            VStack(spacing: 6 * s) {
                if let m = mouse { MouseIntent(mouse: m, scale: s) }
                ConfidenceRing(value: confidence, scale: s)
            }
        }
    }

    private func short(_ label: String) -> String {
        switch label {
        case "Left click": "L click"
        case "Right click": "R click"
        case "Middle click": "M click"
        default: label.count > 7 ? String(label.prefix(6)) + "…" : label
        }
    }
}

/// Where it means to move the mouse: an arrow (relative) or a target (absolute), with a cone for
/// how unsure it is.
struct MouseIntent: View {
    let mouse: Insight.Mouse
    var scale: CGFloat = 1

    var body: some View {
        let s = scale, side = 46 * s
        Canvas { ctx, size in
            let c = CGPoint(x: size.width / 2, y: size.height / 2), r = size.width / 2 - 3
            ctx.stroke(Path(ellipseIn: CGRect(x: c.x - r, y: c.y - r, width: 2 * r, height: 2 * r)), with: .color(Color.white.opacity(0.14)), lineWidth: 1)
            if mouse.absolute {
                let p = CGPoint(x: CGFloat(mouse.x) * size.width, y: CGFloat(mouse.y) * size.height)
                let w = max(4, CGFloat(mouse.spreadX) * size.width * 2), h = max(4, CGFloat(mouse.spreadY) * size.height * 2)
                ctx.fill(Path(ellipseIn: CGRect(x: p.x - w / 2, y: p.y - h / 2, width: w, height: h)), with: .color(Theme.ai.opacity(0.25)))
                ctx.fill(Path(ellipseIn: CGRect(x: p.x - 3, y: p.y - 3, width: 6, height: 6)), with: .color(Theme.ai))
            } else {
                let p = CGPoint(x: c.x + CGFloat(max(-1, min(1, mouse.x))) * r, y: c.y + CGFloat(max(-1, min(1, mouse.y))) * r)
                let w = max(5, CGFloat(mouse.spreadX) * r * 2), h = max(5, CGFloat(mouse.spreadY) * r * 2)
                ctx.fill(Path(ellipseIn: CGRect(x: p.x - w / 2, y: p.y - h / 2, width: w, height: h)), with: .color(Theme.ai.opacity(0.22)))
                var line = Path(); line.move(to: c); line.addLine(to: p)
                ctx.stroke(line, with: .color(Theme.ai), style: StrokeStyle(lineWidth: 2, lineCap: .round))
                ctx.fill(Path(ellipseIn: CGRect(x: p.x - 3, y: p.y - 3, width: 6, height: 6)), with: .color(Theme.ai))
                ctx.fill(Path(ellipseIn: CGRect(x: c.x - 1.5, y: c.y - 1.5, width: 3, height: 3)), with: .color(Color.white.opacity(0.5)))
            }
        }
        .frame(width: side, height: side)
        .animation(.easeOut(duration: 0.25), value: mouse)
        .help("Where it means to move the mouse; the glow shows how unsure it is")
    }
}

struct ConfidenceRing: View {
    let value: Float
    var scale: CGFloat = 1

    var body: some View {
        let s = scale
        ZStack {
            Circle().stroke(Color.white.opacity(0.1), lineWidth: 3 * s)
            Circle().trim(from: 0, to: CGFloat(value)).stroke(value > 0.6 ? Theme.live : value > 0.3 ? Theme.warning : Theme.dangerText, style: StrokeStyle(lineWidth: 3 * s, lineCap: .round))
                .rotationEffect(.degrees(-90))
            Text("\(Int((value * 100).rounded()))").font(.system(size: 10 * s, weight: .semibold, design: .rounded)).foregroundStyle(Theme.text)
        }
        .frame(width: 30 * s, height: 30 * s)
        .animation(.easeOut(duration: 0.3), value: value)
        .help("Confidence: how sure it is about this decision (100 = certain)")
    }
}

/// What it remembers: how much the decision draws on each moment of the last seconds (now on the
/// right), and the moment it leans on most.
struct MemoryStrip: View {
    let memory: [Float]
    let rate: Int
    var peakImage: CGImage?
    var peakSecondsAgo: Double?
    var scale: CGFloat = 1
    var width: CGFloat = 220

    var body: some View {
        let s = scale
        let bins = Self.bins(memory, count: 30)
        let seconds = Double(memory.count) / Double(max(rate, 1))
        HStack(alignment: .bottom, spacing: 8 * s) {
            VStack(alignment: .leading, spacing: 4 * s) {
                HStack {
                    Text("REMEMBERS").font(.system(size: 9 * s, weight: .bold)).tracking(0.8).foregroundStyle(Theme.muted)
                    Spacer()
                    Text(String(format: "%.0f s ago → now", seconds)).font(.system(size: 9 * s)).foregroundStyle(Theme.muted)
                }
                HStack(alignment: .bottom, spacing: 1.5 * s) {
                    ForEach(Array(bins.enumerated()), id: \.offset) { i, v in
                        RoundedRectangle(cornerRadius: 1.5 * s)
                            .fill(i == bins.count - 1 ? Theme.accent : Theme.ai.opacity(0.35 + 0.65 * Double(v)))
                            .frame(height: max(2 * s, 34 * s * CGFloat(v)))
                    }
                }
                .frame(width: width * s, height: 34 * s, alignment: .bottom)
                .animation(.easeOut(duration: 0.25), value: bins)
            }
            if let img = peakImage, let ago = peakSecondsAgo {
                VStack(spacing: 3 * s) {
                    Image(decorative: img, scale: 1).resizable().frame(width: 40 * s, height: 40 * s)
                        .clipShape(RoundedRectangle(cornerRadius: 6 * s, style: .continuous))
                        .overlay(RoundedRectangle(cornerRadius: 6 * s, style: .continuous).strokeBorder(Theme.ai.opacity(0.8), lineWidth: 1.5))
                    Text(String(format: "%.1f s ago", ago)).font(.system(size: 9 * s, design: .monospaced)).foregroundStyle(Theme.text2)
                }
                .help("The past moment this decision leans on most")
            }
        }
    }

    /// Oldest on the left, now on the right, each bin's share scaled so the biggest is 1.
    static func bins(_ m: [Float], count: Int) -> [Float] {
        guard !m.isEmpty else { return Array(repeating: 0, count: count) }
        let per = max(1, Int((Double(m.count) / Double(count)).rounded(.up)))
        var out: [Float] = []
        var i = m.count - 1
        while i >= 0 {
            let lo = max(0, i - per + 1)
            out.append(m[lo ... i].reduce(0, +))
            i = lo - 1
        }
        let mx = out.max() ?? 1
        return out.map { mx > 0 ? $0 / mx : 0 }
    }
}

/// The mind map: the model's situations as coloured clouds, the live state as a glowing dot.
struct MindMapView: View {
    let map: MindMap
    var dot: CGPoint?
    var trail: [CGPoint] = []
    var size: CGFloat = 130
    var showsLegend = true
    var scale: CGFloat = 1

    var body: some View {
        let s = scale
        VStack(alignment: .leading, spacing: 6 * s) {
            Canvas { ctx, sz in
                func pos(_ x: CGFloat, _ y: CGFloat) -> CGPoint {
                    CGPoint(x: sz.width / 2 + max(-1.2, min(1.2, x)) * sz.width * 0.4, y: sz.height / 2 + max(-1.2, min(1.2, y)) * sz.height * 0.4)
                }
                for p in map.points {
                    let c = pos(CGFloat(p.x), CGFloat(p.y))
                    ctx.fill(Path(ellipseIn: CGRect(x: c.x - 1.6, y: c.y - 1.6, width: 3.2, height: 3.2)),
                             with: .color(InsidePalette.situation(p.label, of: map.labels).opacity(0.42)))
                }
                if trail.count > 1 {
                    for i in 1 ..< trail.count {
                        var seg = Path()
                        seg.move(to: pos(trail[i - 1].x, trail[i - 1].y)); seg.addLine(to: pos(trail[i].x, trail[i].y))
                        ctx.stroke(seg, with: .color(Color.white.opacity(0.08 + 0.5 * Double(i) / Double(trail.count))), style: StrokeStyle(lineWidth: 1.6, lineCap: .round))
                    }
                }
                if let d = dot {
                    let c = pos(d.x, d.y)
                    ctx.fill(Path(ellipseIn: CGRect(x: c.x - 9, y: c.y - 9, width: 18, height: 18)), with: .color(Color.white.opacity(0.14)))
                    ctx.fill(Path(ellipseIn: CGRect(x: c.x - 4.5, y: c.y - 4.5, width: 9, height: 9)), with: .color(.white))
                }
            }
            .frame(width: size * s, height: size * s)
            .background(Color.white.opacity(0.03), in: RoundedRectangle(cornerRadius: 10 * s, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: 10 * s, style: .continuous).strokeBorder(Theme.hairline))
            if showsLegend {
                let near = nearestLabel
                VStack(alignment: .leading, spacing: 2 * s) {
                    if let near {
                        HStack(spacing: 4 * s) {
                            Circle().fill(InsidePalette.situation(near, of: map.labels)).frame(width: 6 * s, height: 6 * s)
                            Text("like: \(map.labels[near])").lineLimit(1).foregroundStyle(Theme.text2)
                        }
                    }
                }
                .font(.system(size: 10 * s, weight: .medium))
                .frame(width: size * s, alignment: .leading)
            }
        }
    }

    /// The situation most of the dot's neighbours belong to.
    private var nearestLabel: Int? {
        guard let d = dot, !map.points.isEmpty else { return nil }
        let near = map.points.sorted { hypot(CGFloat($0.x) - d.x, CGFloat($0.y) - d.y) < hypot(CGFloat($1.x) - d.x, CGFloat($1.y) - d.y) }.prefix(15)
        var count: [Int: Int] = [:]
        for p in near { count[p.label, default: 0] += 1 }
        return count.max { $0.value < $1.value }?.key
    }
}

/// The mind map's legend (Library and settings).
struct MindMapLegend: View {
    let map: MindMap
    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            ForEach(Array(map.labels.enumerated()), id: \.offset) { i, l in
                HStack(spacing: 6) {
                    Circle().fill(InsidePalette.situation(i, of: map.labels)).frame(width: 8, height: 8)
                    Text(l).font(Theme.font(12)).foregroundStyle(Theme.text2).lineLimit(1)
                    Spacer(minLength: 4)
                    if i < map.labelShare.count { Text("\(Int((map.labelShare[i] * 100).rounded()))%").font(Theme.font(11)).monospacedDigit().foregroundStyle(Theme.muted) }
                }
            }
        }
    }
}
