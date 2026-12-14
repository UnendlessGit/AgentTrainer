import ATCapture
import ATCore
import CoreGraphics
import Foundation
import ATModel
import ATRuntime
import Observation

/// What the HUD shows. Fed ~30×/s from recording input (human), model output (Run) or a replay.
@MainActor @Observable
final class HUDModel {
    /// record: your input · run: the model's output · replay: a recording played back into a window.
    enum Mode { case record, run, replay, rl }
    var mode = Mode.record
    var options = HUDOptions()
    var snapshot = LiveInputState.Snapshot()
    var trail: [CGVector] = []
    /// Model input image (Run mode) and its description.
    var vision: CGImage?
    var visionCaption = ""
    /// Extra camera views: what each feeds the model (Run and RL Training).
    struct ViewThumb: Identifiable {
        let id: String
        let name: String
        let image: CGImage?
        /// Age of the view's newest picture (nil = none yet).
        let ageMs: Double?
    }
    var views: [ViewThumb] = []
    /// The model's inside view (nil = off or nothing yet).
    var inside: InsideState?
    /// Plan models: the newest plan (piano roll).
    var plan: PlanPreview?
    /// The model's mind map (for the live dot).
    var mindMap: MindMap?
    /// Decisions per second (memory strip times).
    var stepRate = 30
    var statusLine = ""
    var instruction: String?
    var paused = false
    /// RL Training stats (mode `.rl`).
    var rl: RLHUDStats?
    /// Run mode: you took over with the correction shortcut.
    var correcting = false
    /// A short message (e.g. "Correction saved") shown under the status for a few seconds.
    var notice: String?
    /// A Trim press just now (shown as a badge for a moment).
    struct TrimFlash: Equatable { let id = UUID(); let text: String; let count: Int }
    var trim: TrimFlash?
    /// Run: recording the AI since this moment (nil = not recording).
    var recordingSince: Date?
    /// Every key used since the HUD was shown, in the order first pressed. Keys stay once used.
    private(set) var seen: [String] = []

    /// Starts a new session: forgets the keys used so far.
    func reset() {
        seen = []
        views = []
        inside = nil
        snapshot = LiveInputState.Snapshot()
        trail = []
    }

    func push(_ s: LiveInputState.Snapshot) {
        snapshot = s
        for k in s.keys.sorted() where KeyCatalog.info(k) != nil && !seen.contains(k) { seen.append(k) }
        let scale = 1 / 600.0
        trail.append(CGVector(dx: s.velocity.dx * scale, dy: s.velocity.dy * scale))
        if trail.count > 12 { trail.removeFirst(trail.count - 12) }
    }
}


/// The inside view as the HUD shows it: heatmaps smoothed over a few updates, a trail on the mind map.
struct InsideState {
    var image: CGImage?
    var grid = 0
    var columns = 0
    var heat: [Float]?
    var actionHeats: [Insight.ActionHeat] = []
    var keys: [Insight.Likelihood] = []
    var pointer: [Insight.Likelihood] = []
    var mouse: Insight.Mouse?
    var confidence: Float = 0
    var memory: [Float] = []
    var peakImage: CGImage?
    var peakSecondsAgo: Double?
    var dot: CGPoint?
    var trail: [CGPoint] = []
    var milliseconds = 0.0

    /// Folds a new update in (heatmaps blend 50/50 with the last one so they don't flicker).
    mutating func absorb(_ f: InsightFrame) {
        let i = f.insight
        image = f.vision ?? image
        if let h = i.heat {
            heat = (heat?.count == h.count && grid == i.grid && columns == i.columns) ? zip(heat!, h).map { $0 * 0.5 + $1 * 0.5 } : h
        }
        if !i.actionTargets.isEmpty || !i.actionHeats.isEmpty {
            // keep a map per current action; refresh the ones worked out this time (one per update, in turn)
            let targets = i.actionTargets.isEmpty ? i.actionHeats : i.actionTargets
            actionHeats = targets.compactMap { t in
                let old = actionHeats.first { $0.id == t.id }
                if let fresh = i.actionHeats.first(where: { $0.id == t.id }) {
                    if let o = old, o.values.count == fresh.values.count {
                        return Insight.ActionHeat(id: t.id, label: t.label, values: zip(o.values, fresh.values).map { $0 * 0.4 + $1 * 0.6 })
                    }
                    return fresh
                }
                return old.map { Insight.ActionHeat(id: t.id, label: t.label, values: $0.values) }
            }
        }
        if i.grid > 0 { grid = i.grid; columns = i.columns }
        if !i.keys.isEmpty || !i.pointer.isEmpty || i.mouse != nil { keys = i.keys; pointer = i.pointer; mouse = i.mouse; confidence = i.confidence }
        if !i.memory.isEmpty { memory = i.memory; peakImage = f.peakImage; peakSecondsAgo = f.peakSecondsAgo }
        if let m = f.mind {
            let p = CGPoint(x: CGFloat(m.x), y: CGFloat(m.y))
            dot = p
            trail.append(p)
            if trail.count > 24 { trail.removeFirst(trail.count - 24) }
        }
        milliseconds = i.milliseconds
    }
}
