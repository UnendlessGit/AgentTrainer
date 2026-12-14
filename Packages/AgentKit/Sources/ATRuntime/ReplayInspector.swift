import ATCapture
import ATCore
import ATModel
import Foundation
import MLX

/// Runs a model over a stretch of a recording (with the person's real action history) and returns
/// what it would have done at each step, for side-by-side comparison in the Library, optionally
/// with its inside view.
public enum ReplayInspector {
    public struct Result: @unchecked Sendable {
        public var start: Double
        public var rateHz: Int
        public var human: [TimestepAction]
        public var model: [TimestepAction]
        public var keyAgreement: Double
        /// Inside view, every few steps (nil elsewhere), aligned with `model`.
        public var insights: [Insight?] = []
        /// Mind map positions, aligned with `insights`.
        public var mind: [(x: Float, y: Float)?] = []
        /// Proxy frame index per step and where the frames are (for drawing heatmaps over them).
        public var frameIndex: [Int] = []
        public var proxy: URL?
        public var frameSize = 0
        public var frameHeight = 0
        public var modelName = ""
        public var mindMap: MindMap?

        /// The inside view nearest to step `i` (within a few steps).
        public func insight(near i: Int) -> (Insight, Int)? {
            guard !insights.isEmpty else { return nil }
            for d in 0 ..< 4 {
                for j in [i - d, i + d] where j >= 0 && j < insights.count { if let x = insights[j] { return (x, j) } }
            }
            return nil
        }
    }

    struct Setup {
        let model: PolicyModel
        let def: ModelDefinition
        let steps: [TimelineStep]
        let reader: ProxyReader
        let proxy: URL
    }

    /// Where frames resized for a model are kept (the app's Cache folder; set by the app).
    nonisolated(unsafe) public static var cacheRoot = AppPaths.standard.cacheRoot

    static func setup(modelURL: URL, recording: URL) throws -> Setup {
        let (model, def, _) = try ModelLoader.load(modelURL)
        let meta = try RecordingIO.readMeta(recording)
        // imported videos: the inputs a labeller guessed (none yet: an empty timeline of input)
        let frames = try RecordingIO.readFrames(recording), events = (try RecordingIO.readTrainingEvents(recording, meta: meta)) ?? []
        let steps = TimelineBuilder.build(frames: frames, events: events, meta: meta, annotations: RecordingIO.readAnnotations(recording), rateHz: def.architecture.stepRateHz)
        let a = def.architecture
        // the model's own frame shape: in the recording, in the Cache, or made there now
        let proxy = try MindMapBuilder.proxyURL(recording, meta: meta, width: a.frameWidth, height: a.frameHeight, cacheRoot: cacheRoot) { _ in }
        return Setup(model: model, def: def, steps: steps, reader: try ProxyReader(url: proxy), proxy: proxy)
    }

    static func frame(_ s: Setup, _ i: Int) throws -> MLXArray {
        var frame = try s.reader.frame(min(Int(s.steps[i].frameIndex), s.reader.frameCount - 1))
        if s.def.actions.mouseMode == .absolute {
            let c = i > 0 ? (s.steps[i - 1].action.absX, s.steps[i - 1].action.absY) : (s.steps[i].action.absX, s.steps[i].action.absY)
            frame.withUnsafeMutableBytes { FrameResizer.drawCursorMarker($0, width: s.reader.width, height: s.reader.height, at: CGPoint(x: c.0, y: c.1)) }
        }
        return MLXArray(frame, [s.reader.height, s.reader.width, 3], dtype: .uint8)
    }

    /// - insight: also work out the inside view every `insightEvery` steps (decision, encoding and
    ///   per-action heatmaps, intents, memory, mind map position).
    public static func compare(modelURL: URL, recording: URL, from start: Double, seconds: Double, insight: Bool = false, insightEvery: Int = 3,
                               progress: (@Sendable (Double) -> Void)? = nil) throws -> Result {
        let s = try setup(modelURL: modelURL, recording: recording)
        let def = s.def
        let stepper = PolicyStepper(model: s.model)
        stepper.temperature = 0
        stepper.quality = s.def.learnsGoodMoves ? 1 : nil   // as Run plays it
        let rate = Double(def.architecture.stepRateHz)
        let map = insight ? MindMap.load(model: modelURL) : nil
        // Warm the memory with the seconds before the window, like a running model would have.
        let first = max(0, Int((start - def.architecture.memorySeconds) * rate)), from = Int(start * rate)
        let to = min(s.steps.count, from + Int(seconds * rate))
        guard from < to else { return Result(start: start, rateHz: Int(rate), human: [], model: [], keyAgreement: 0) }
        var out = Result(start: start, rateHz: Int(rate), human: [], model: [], keyAgreement: 0)
        out.proxy = s.proxy; out.frameSize = s.reader.width; out.frameHeight = s.reader.height; out.modelName = def.name; out.mindMap = map
        var prev: [Int32]?
        var agree = 0
        // Plan models look every `actPerLook` steps and play their plan in between.
        let plans = def.architecture.usesPlans, actPerLook = def.architecture.actStepsPerLook
        var plan: [TimestepAction] = []
        for i in first ..< to {
            if plans, (i - first) % actPerLook != 0, !plan.isEmpty {
                prev = def.actions.encode(s.steps[i].action)
                progress?(Double(i - first + 1) / Double(to - first))
                guard i >= from else { continue }
                let m = plan[min((i - first) % actPerLook, plan.count - 1)]
                out.human.append(s.steps[i].action)
                out.model.append(m)
                out.frameIndex.append(min(Int(s.steps[i].frameIndex), s.reader.frameCount - 1))
                if insight { out.insights.append(nil); out.mind.append(nil) }
                if m.keys == s.steps[i].action.keys { agree += 1 }
                continue
            }
            var request: InsightRequest?
            if insight, i >= from, (i - from) % insightEvery == 0 {
                request = InsightRequest(heatmap: .decision, perAction: true, intents: true, memory: true, state: map != nil, alsoEncoding: true)
            }
            let summary = plans && i - actPerLook >= 0 ? def.actions.planSummary(s.steps[(i - actPerLook) ..< i].map { def.actions.planRow($0.action) }[...]) : nil
            let r = stepper.step(frame: try frame(s, i), text: nil, previousAction: prev, previousPlan: summary, insight: request)
            prev = def.actions.encode(s.steps[i].action)
            progress?(Double(i - first + 1) / Double(to - first))
            // (kept during the warm-up too, so the warm-up also looks only every actPerLook steps)
            if plans, let p = r.plan { plan = p.actions(space: def.actions) }
            guard i >= from else { continue }
            let m = plans ? (plan.first ?? TimestepAction()) : def.actions.decode(r.classes) { lo, hi, _ in (lo + hi) / 2 }
            out.human.append(s.steps[i].action)
            out.model.append(m)
            out.frameIndex.append(min(Int(s.steps[i].frameIndex), s.reader.frameCount - 1))
            if insight {
                out.insights.append(r.insight)
                out.mind.append(r.insight?.state.flatMap { map?.project($0) })
            }
            let allowed = Set(def.actions.keys)
            if m.keys == s.steps[i].action.keys.intersection(allowed) { agree += 1 }
        }
        out.keyAgreement = Double(agree) / Double(max(out.model.count, 1))
        return out
    }

    /// The occlusion test at one moment: replays the memory up to `time`, then blanks each grid cell
    /// in turn and measures how much the chosen action's probability drops.
    public static func occlusion(modelURL: URL, recording: URL, at time: Double) throws -> Insight? {
        let s = try setup(modelURL: modelURL, recording: recording)
        let stepper = PolicyStepper(model: s.model)
        stepper.temperature = 0
        stepper.quality = s.def.learnsGoodMoves ? 1 : nil   // as Run plays it
        let rate = Double(s.def.architecture.stepRateHz)
        let at = min(s.steps.count - 1, max(0, Int(time * rate)))
        let first = max(0, at - Int(s.def.architecture.memorySeconds * rate))
        var prev: [Int32]?
        var last: Insight?
        for i in first ... at {
            let request = i == at ? InsightRequest(heatmap: .decision, intents: true, occlusion: true) : nil
            let r = stepper.step(frame: try frame(s, i), text: nil, previousAction: prev, insight: request)
            prev = s.def.actions.encode(s.steps[i].action)
            last = r.insight ?? last
        }
        return last
    }
}
