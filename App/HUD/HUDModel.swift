import ATCapture
import ATCore
import CoreGraphics
import Foundation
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
    var statusLine = ""
    var instruction: String?
    var paused = false
    /// RL Training stats (mode `.rl`).
    var rl: RLHUDStats?
    /// Run mode: you took over with the correction shortcut.
    var correcting = false
    /// A short message (e.g. "Correction saved") shown under the status for a few seconds.
    var notice: String?
    /// Every key used since the HUD was shown, in the order first pressed. Keys stay once used.
    private(set) var seen: [String] = []

    /// Starts a new session: forgets the keys used so far.
    func reset() {
        seen = []
        views = []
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
