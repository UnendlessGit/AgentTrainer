import ATCore
import ATModel
import ATRuntime
import SwiftUI

/// Library › Compare with a model › Inside the model: the model's inside view at the playhead,
/// worked out while comparing (not live, so at full detail).
struct InsideInspector: View {
    let result: ReplayInspector.Result
    let currentTime: Double
    let modelURL: URL
    let recording: URL

    enum Mode: String, CaseIterable { case decision, perAction, encoding, occlusion }
    @State private var mode = Mode.decision
    @State private var frame: CGImage?
    @State private var peakImage: CGImage?
    @State private var frameStep = -1
    @State private var occlusion: [Float]?
    @State private var occlusionStep = -1
    @State private var occluding = false
    @State private var reader: ProxyReader?

    private var stepIndex: Int? {
        let i = Int(((currentTime - result.start) * Double(result.rateHz)).rounded(.down))
        return i >= 0 && i < result.model.count ? i : nil
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Text("Inside the model").font(Theme.font(14, .semibold))
                Spacer()
                Segmented(options: [(Mode.decision, "Decision"), (.perAction, "Per action"), (.encoding, "Encoding"), (.occlusion, "Occlusion")], selection: $mode, compact: true)
                    .fixedSize()
            }
            if let i = stepIndex, let (ins, at) = result.insight(near: i) {
                HStack(alignment: .top, spacing: 18) {
                    VStack(alignment: .leading, spacing: 6) {
                        AIViewWithHeat(image: frame, heat: heat(ins), actionHeats: ins.actionHeats, grid: ins.grid, columns: ins.columns,
                                       mode: displayMode, opacity: 0.75, size: 260, corner: 12)
                        legend(ins)
                    }
                    VStack(alignment: .leading, spacing: 16) {
                        IntentPanel(keys: ins.keys, pointer: ins.pointer, mouse: ins.mouse, confidence: ins.confidence, scale: 1.15, rows: 5)
                        if !ins.memory.isEmpty {
                            let peak = ins.memory.indices.dropFirst().max { ins.memory[$0] < ins.memory[$1] }
                            MemoryStrip(memory: ins.memory, rate: result.rateHz, peakImage: peakImage,
                                        peakSecondsAgo: peak.map { Double($0) / Double(result.rateHz) }, scale: 1.1, width: 240)
                        }
                        if let p = ins.chosenProbability {
                            Text(String(format: "It was %.0f%% sure of exactly this action", p * 100)).font(Theme.font(12)).foregroundStyle(Theme.muted)
                        }
                    }
                    Spacer(minLength: 0)
                    if let map = result.mindMap {
                        VStack(alignment: .leading, spacing: 8) {
                            MindMapView(map: map, dot: dot(at), trail: trail(at), size: 190, showsLegend: false)
                            MindMapLegend(map: map).frame(width: 190)
                        }
                    }
                }
                .task(id: at) { await load(step: at, insight: ins) }
            } else {
                Text("Move the playhead into the compared stretch (\(result.start.durationText) – \((result.start + Double(result.model.count) / Double(result.rateHz)).durationText)) to see inside the model there.")
                    .font(Theme.font(12.5)).foregroundStyle(Theme.muted).fixedSize(horizontal: false, vertical: true)
            }
            if result.mindMap == nil {
                Text("Build this model's mind map in the Run tab (Inside the model) to see where each moment sits in its mind.")
                    .font(Theme.font(12)).foregroundStyle(Theme.muted)
            }
        }
        .onChange(of: mode) { _, m in if m == .occlusion, let i = stepIndex, occlusionStep != i { Task { await runOcclusion(i) } } }
    }

    private var displayMode: InsightHeatmapMode {
        switch mode {
        case .decision, .occlusion: .decision
        case .perAction: .perAction
        case .encoding: .encoding
        }
    }

    private func heat(_ ins: Insight) -> [Float]? {
        switch mode {
        case .decision: ins.heat
        case .encoding: ins.encoding
        case .occlusion: occlusionStep == stepIndex ? occlusion : nil
        case .perAction: nil
        }
    }

    @ViewBuilder private func legend(_ ins: Insight) -> some View {
        switch mode {
        case .occlusion:
            if occluding {
                HStack(spacing: 6) { ProgressView().controlSize(.small); Text("Blanking each area in turn…").font(Theme.font(11)).foregroundStyle(Theme.muted) }
            } else if occlusionStep == stepIndex {
                Text("Glows where hiding that area changes its choice most: the honest check").font(Theme.font(11)).foregroundStyle(Theme.muted)
            } else {
                Button("Run the occlusion test here") { if let i = stepIndex { Task { await runOcclusion(i) } } }.buttonStyle(.atSmall)
            }
        default:
            HeatLegend(mode: displayMode, actionHeats: ins.actionHeats)
        }
    }

    private func dot(_ i: Int) -> CGPoint? {
        guard i < result.mind.count, let m = result.mind[i] else { return nil }
        return CGPoint(x: CGFloat(m.x), y: CGFloat(m.y))
    }

    private func trail(_ i: Int) -> [CGPoint] {
        let back = result.rateHz * 2
        return (max(0, i - back) ... i).compactMap { j in j < result.mind.count ? result.mind[j].map { CGPoint(x: CGFloat($0.x), y: CGFloat($0.y)) } : nil }
    }

    private func load(step: Int, insight: Insight) async {
        guard let proxy = result.proxy, step < result.frameIndex.count else { return }
        let size = result.frameSize, height = result.frameHeight > 0 ? result.frameHeight : result.frameSize
        let peak = insight.memory.indices.dropFirst().max { insight.memory[$0] < insight.memory[$1] }
        let frameIdx = result.frameIndex[step]
        let peakIdx = peak.map { result.frameIndex[max(0, step - $0)] }
        if reader == nil { reader = try? ProxyReader(url: proxy) }
        guard let r = reader else { return }
        let (img, pk) = await Task.detached { () -> (CGImage?, CGImage?) in
            (try? r.frame(frameIdx)).flatMap { Self.image($0, size, height) }.map { ($0, peakIdx.flatMap { try? r.frame($0) }.flatMap { Self.image($0, size, height) }) } ?? (nil, nil)
        }.value
        frame = img; peakImage = pk; frameStep = step
    }

    private func runOcclusion(_ i: Int) async {
        guard !occluding else { return }
        occluding = true
        defer { occluding = false }
        let t = result.start + Double(i) / Double(result.rateHz)
        let url = modelURL, rec = recording
        if let ins = try? await Task.detached(priority: .userInitiated) { try ReplayInspector.occlusion(modelURL: url, recording: rec, at: t) }.value,
           let map = ins.occlusion {
            occlusion = map
            occlusionStep = i
        }
    }

    nonisolated static func image(_ rgb: Data, _ width: Int, _ height: Int) -> CGImage? {
        guard rgb.count >= width * height * 3, let provider = CGDataProvider(data: rgb as CFData) else { return nil }
        return CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 24, bytesPerRow: width * 3, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                       bitmapInfo: CGBitmapInfo(rawValue: 0), provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
    }
}
