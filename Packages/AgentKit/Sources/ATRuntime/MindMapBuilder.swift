import ATCapture
import ATCore
import ATModel
import Foundation
import MLX

/// Builds a model's mind map (see `MindMap`): runs the model over evenly spread segments of its
/// recordings (memory warmed up first, your real action history fed back), collects its decision
/// states, labels each by what was happening, and projects them to 2D with PCA.
public enum MindMapBuilder {
    public struct Progress: Sendable {
        public var fraction: Double
        public var status: String
    }

    public enum BuildError: Error, LocalizedError {
        case noRecordings, tooFew
        public var errorDescription: String? {
            switch self {
            case .noRecordings: "This model has no training recordings to build a mind map from. Add folders in Models › Data."
            case .tooFew: "Not enough footage to build a mind map (it needs at least a few seconds)."
            }
        }
    }

    /// Decision states to collect in total (spread over the recordings).
    public static let targetStates = 3000

    public static func build(modelURL: URL, recordings: [URL], cacheRoot: URL, cancelled: @Sendable () -> Bool = { false },
                             progress: @Sendable (Progress) -> Void = { _ in }) throws -> MindMap {
        guard !recordings.isEmpty else { throw BuildError.noRecordings }
        let (model, def, ckpt) = try ModelLoader.load(modelURL)
        let a = def.architecture
        let rate = Double(a.stepRateHz)
        let size = a.frameWidth, sizeH = a.frameHeight
        let warm = Int(min(a.memorySeconds, 5) * rate)
        let segmentSteps = Int(12 * rate)
        let every = 3

        // Plan segments: each recording gets a share of the states by its length.
        struct Rec { let url: URL; let meta: RecordingMeta; let steps: [TimelineStep] }
        var recs: [Rec] = []
        for url in recordings {
            guard let meta = try? RecordingIO.readMeta(url), let frames = try? RecordingIO.readFrames(url), let events = try? RecordingIO.readEvents(url) else { continue }
            let steps = TimelineBuilder.build(frames: frames, events: events, meta: meta, annotations: RecordingIO.readAnnotations(url), rateHz: a.stepRateHz)
            if steps.count > warm + 10 { recs.append(Rec(url: url, meta: meta, steps: steps)) }
        }
        guard !recs.isEmpty else { throw BuildError.tooFew }
        let totalSteps = recs.reduce(0) { $0 + $1.steps.count }
        let statesPerSegment = max(1, (segmentSteps - warm) / every)
        let segments = max(1, targetStates / statesPerSegment)

        var states: [[Float]] = []
        var labels: [String] = []
        var done = 0
        let totalWork = Double(segments * segmentSteps)
        for r in recs {
            if cancelled() { throw CancellationError() }
            let share = max(1, Int((Double(r.steps.count) / Double(totalSteps) * Double(segments)).rounded()))
            let proxy = try proxyURL(r.url, meta: r.meta, width: size, height: sizeH, cacheRoot: cacheRoot) { s in progress(Progress(fraction: Double(done) / totalWork, status: s)) }
            let reader = try ProxyReader(url: proxy)
            let stepper = PolicyStepper(model: model)
            stepper.quality = def.learnsGoodMoves ? 1 : nil
            stepper.temperature = 0
            let span = max(1, r.steps.count - segmentSteps)
            for k in 0 ..< share {
                if cancelled() { throw CancellationError() }
                let start = share == 1 ? max(0, (r.steps.count - segmentSteps) / 2) : span * k / max(1, share - 1)
                let end = min(r.steps.count, start + segmentSteps)
                stepper.reset()
                var prev: [Int32]?
                // plan models look every actPerLook act steps (with what was done since the last look), as in Run
                let plans = a.usesPlans, R = a.actStepsPerLook
                for i in start ..< end {
                    if plans, (i - start) % R != 0 { done += 1; continue }
                    var frame = try reader.frame(min(Int(r.steps[i].frameIndex), reader.frameCount - 1))
                    if def.actions.mouseMode == .absolute {
                        let c = i > 0 ? (r.steps[i - 1].action.absX, r.steps[i - 1].action.absY) : (r.steps[i].action.absX, r.steps[i].action.absY)
                        frame.withUnsafeMutableBytes { FrameResizer.drawCursorMarker($0, width: reader.width, height: reader.height, at: CGPoint(x: c.0, y: c.1)) }
                    }
                    let since = plans && i - R >= start ? def.actions.planSummary(r.steps[(i - R) ..< i].map { def.actions.planRow($0.action) }[...]) : nil
                    _ = stepper.step(frame: MLXArray(frame, [reader.height, reader.width, 3], dtype: .uint8), text: nil, previousAction: plans ? nil : prev,
                                     previousPlan: since)
                    prev = def.actions.encode(r.steps[i].action)
                    done += 1
                    if i - start >= warm, ((i - start) / (plans ? R : 1)) % every == 0, let s = stepper.lastAOutState {
                        states.append(s.asType(.float32).asArray(Float.self))
                        labels.append(label(r.steps[i], def.actions))
                    }
                    if done % 60 == 0 { progress(Progress(fraction: min(0.95, Double(done) / totalWork), status: "Reading \(r.meta.name)")) }
                }
            }
        }
        guard states.count >= 20 else { throw BuildError.tooFew }
        progress(Progress(fraction: 0.96, status: "Laying out the map"))

        // PCA: the two directions the states vary along most (power iteration with deflation).
        let D = states[0].count, N = states.count
        let X = MLXArray(states.flatMap { $0 }, [N, D])
        let mean = X.mean(axis: 0)
        let Xc = X - mean
        var cov = matmul(Xc.transposed(), Xc) / Float(N)
        var axes: [MLXArray] = []
        for _ in 0 ..< 2 {
            var v = MLXRandom.normal([D])
            for _ in 0 ..< 120 {
                v = matmul(cov, v)
                v = v / sqrt((v * v).sum() + 1e-12)
            }
            let lambda = (v * matmul(cov, v)).sum()
            cov = cov - lambda * matmul(v.reshaped(D, 1), v.reshaped(1, D))
            axes.append(v)
        }
        let P = matmul(Xc, stacked(axes, axis: 1)).asArray(Float.self) // N × 2
        var center: [Float] = [0, 0], scale: [Float] = [1, 1]
        for a in 0 ..< 2 {
            let col = (0 ..< N).map { P[$0 * 2 + a] }.sorted()
            let lo = col[Int(Double(N - 1) * 0.02)], hi = col[Int(Double(N - 1) * 0.98)]
            center[a] = (lo + hi) / 2
            scale[a] = max((hi - lo) / 2, 1e-6)
        }

        // Labels: the most common situations, the rest "Other".
        var counts: [String: Int] = [:]
        for l in labels { counts[l, default: 0] += 1 }
        var top = counts.sorted { $0.value > $1.value }.prefix(8).map(\.key)
        let hasOther = counts.count > top.count
        if hasOther { top.append("Other") }
        let index = Dictionary(uniqueKeysWithValues: top.enumerated().map { ($1, $0) })
        var points: [MindMap.Point] = []
        let stride = max(1, N / 2500)
        for i in Swift.stride(from: 0, to: N, by: stride) {
            let li = index[labels[i]] ?? (index["Other"] ?? 0)
            points.append(MindMap.Point(x: (P[i * 2] - center[0]) / scale[0], y: (P[i * 2 + 1] - center[1]) / scale[1], label: li))
        }
        let shares = top.map { name -> Float in
            name == "Other" ? Float(N - top.dropLast().reduce(0) { $0 + (counts[$1] ?? 0) }) / Float(N) : Float(counts[name] ?? 0) / Float(N)
        }
        let weights = modelURL.appendingPathComponent(ModelPackage.checkpoints).appendingPathComponent(ckpt).appendingPathComponent(ModelPackage.weights)
        let modified = (try? FileManager.default.attributesOfItem(atPath: weights.path)[.modificationDate]) as? Date
        progress(Progress(fraction: 1, status: "Done"))
        return MindMap(mean: mean.asArray(Float.self), axes: axes.map { $0.asArray(Float.self) }, center: center, scale: scale, points: points,
                       labels: top, labelShare: shares, checkpoint: ckpt, weightsModified: modified, states: N, recordings: recs.count)
    }

    /// What was happening at a step: its instruction, or else what was pressed.
    static func label(_ s: TimelineStep, _ space: ActionSpaceConfig) -> String {
        if let ins = s.instruction?.trimmingCharacters(in: .whitespacesAndNewlines), !ins.isEmpty {
            return ins.count > 40 ? String(ins.prefix(38)) + "…" : ins
        }
        let allowed = Set(space.keys)
        let keys = s.action.keys.filter { allowed.contains($0) }.compactMap { KeyCatalog.info($0)?.label }.sorted()
        if !keys.isEmpty { return keys.prefix(2).joined(separator: " + ") }
        if let p = s.action.pointer.first { return p.label }
        if abs(s.action.dx) + abs(s.action.dy) > 2 { return "Mouse" }
        return "Idle"
    }

    /// The recording's frames at the model's size (in the package, cached, or built from the video).
    static func proxyURL(_ url: URL, meta: RecordingMeta, width: Int, height: Int, cacheRoot: URL, status: (String) -> Void) throws -> URL {
        let name = RecordingPackage.proxy(width: width, height: height)
        let inPackage = url.appendingPathComponent(name)
        if FileManager.default.fileExists(atPath: inPackage.path) { return inPackage }
        let cached = cacheRoot.appendingPathComponent("proxies").appendingPathComponent(meta.id.uuidString).appendingPathComponent(name)
        if FileManager.default.fileExists(atPath: cached.path) { return cached }
        status("Preparing \(width)×\(height) frames for \(meta.name)")
        try FileManager.default.createDirectory(at: cached.deletingLastPathComponent(), withIntermediateDirectories: true)
        try ProxyBuilder.build(recording: url, width: width, height: height, to: cached)
        return cached
    }
}
