import AppKit
import ATCapture
import ATLanguage
import ATCore
import ATModel
import CoreVideo
import Foundation
import MLX
import ScreenCaptureKit

public struct RuntimeOptions: Sendable {
    public var permissions = ActionPermissions()
    public var temperature: Float = 1
    public var mouseSensitivity = 1.0
    public var mouseMode = MouseOutputMode.pointer
    /// Run the model and show its actions in the HUD without sending any input.
    public var dryRun = false
    /// Pause when the person uses the keyboard or mouse.
    public var pauseOnHumanInput = true
    /// Only send input while the controlled window's app is in front.
    public var focusGuard = true
    /// Feed the model its past actions (as in training). Off = decide from the screen only.
    public var useActionHistory = true
    /// Good-moves models (RL Training › Good moves): ask for the moves it learned are good. Off =
    /// play as it would without a label (all its moves, good and bad, as it saw them).
    public var asksForGoodMoves = true
    /// Keep the GPU clocked up between steps with a tiny filler kernel. Without it the GPU drops to a
    /// low clock when the model leaves it idle half the time, and steps get 2-3× slower.
    public var keepGPUWarm = true
    public var captureMaxHeight = 720
    public var captureFPS = 60
    public var hotkeys: [(code: UInt16, modifiers: CGEventFlags)] = []
    /// Regions blacked out in every frame before the model sees it (normalised, top-left origin),
    /// matching recordings that were masked the same way (e.g. Elkborn replays' timecode corner).
    public var masks: [CGRect] = []
    /// While the person is in control (paused or correcting), feed their input to the model as its
    /// own past actions, so it carries on from what they did. Also while the model is in control:
    /// anything the person presses that the model could press counts as the model's. Off: the model's history keeps its
    /// own predictions (which are not sent).
    public var humanInputAsHistory = true
    /// Extra camera views (windows the model watches, never controls), matched to the model's views.
    public var views: [ViewFeed.View] = []
    /// The inside view (nil = off: the model runs exactly as without it).
    public var insight: InsightSettings?
    public init() {}
}

public struct RuntimeStats: Sendable, Equatable {
    public var steps = 0
    public var fps = 0.0
    public var modelMs = 0.0
    public var preprocessMs = 0.0
    public var frameAgeMs = 0.0
    public var endToEndMs = 0.0
    public var droppedTicks = 0
    public var takeovers = 0
    public var paused = false
    public var pauseReason = ""
    /// The person is correcting the model (the correction shortcut), as opposed to a plain pause.
    public var correcting = false
    public var actionsPerSecond = 0.0
    /// Mean model-step time over steps 50-150 and over the last 100 steps (diagnostics).
    public var earlyStepMs = 0.0
    public var lateStepMs = 0.0
    /// Age of each extra view's newest picture in ms (by view id; absent = no picture yet).
    public var viewAgesMs: [String: Double] = [:]
    /// Time the inside view adds per update (ms).
    public var insightMs = 0.0
    public init() {}
}

/// Runs a model live against a window or display.
public final class AgentRuntime: @unchecked Sendable {
    public private(set) var model: PolicyModel
    public let definition: ModelDefinition
    public let target: CaptureTarget
    public let output = LiveInputState()
    public var options: RuntimeOptions
    public var onVision: ((CGImage) -> Void)?
    /// Plan models: each new plan, for the HUD's piano roll (on the loop thread).
    public var onPlan: ((PlanPreview) -> Void)?
    /// What each extra camera view feeds the model (by view id), a few times a second.
    public var onViews: (([String: CGImage]) -> Void)?
    /// The inside view (when `options.insight` is set), a few times a second.
    public var onInsight: ((InsightFrame) -> Void)?
    /// Changes the inside view while running (nil turns it off).
    public func setInsight(_ s: InsightSettings?) { lock.lock(); pendingInsight = .some(s); lock.unlock() }
    private var pendingInsight: InsightSettings??
    private var viewFeed: ViewFeed?
    /// Instruction / screen-text encoder (EmbeddingGemma) for language-enabled models.
    public var encoder: InstructionEncoder?
    private var feed: LanguageFeed?
    private var instructionText: String?
    private var screenItems: [ScreenTextItem]?
    private let ocrQueue = DispatchQueue(label: "agenttrainer.ocr", qos: .utility)
    private var ocrTimer: DispatchSourceTimer?
    /// Keeps macOS from napping / deprioritizing AgentTrainer while the game is in front.
    private var activity: NSObjectProtocol?
    /// Frontmost app, kept current by workspace notifications (asking NSWorkspace every tick is slow).
    private var frontmostPID: pid_t = NSWorkspace.shared.frontmostApplication?.processIdentifier ?? 0
    private var workspaceObserver: NSObjectProtocol?
    public var onStop: ((String?) -> Void)?
    /// Game environment (data bar): reads rewards and inputs, blacks the bar out and, when training,
    /// records episodes. Set before `start`.
    public var rl: RLCollector?
    /// New weights to switch to at the next moment the model isn't acting (between episodes).
    private var pendingWeights: URL?
    /// Called on the loop thread once new weights are in use (or failed to load).
    public var onWeightsLoaded: ((URL, Error?) -> Void)?

    /// Created on the loop thread itself: MLX work stays on that thread's stream.
    private var stepper: PolicyStepper!
    private let capturer = ScreenCapturer()
    private let tap = InputTap()
    private let executor = ActionExecutor()
    private let resizer: FrameResizer
    private let lock = NSLock()
    /// Signalled when the loop thread has finished (keys released, MLX idle).
    private let loopFinished = DispatchSemaphore(value: 0)
    private var loopStarted = false
    private var latest: CapturedFrame?
    private var running = false
    private var paused = false
    private var pauseReason = ""
    private var thread: Thread?
    private var text: [Float]?
    private var thinkingExtra: MLXArray?
    private var stats = RuntimeStats()
    private var previous: [Int32]?
    // Human input during the current window (for history while paused / takeover detection).
    private var humanKeys = Set<UInt16>()
    private var humanButtons = Set<Int>()
    private var humanDelta = CGVector.zero
    private var humanScroll = CGVector.zero
    private var humanMoved = 0.0
    /// Host-time ranges when the model was in control (for correction recordings).
    public private(set) var controlRanges: [(UInt64, UInt64)] = []
    private var controlStart: UInt64?

    public init(model: PolicyModel, definition: ModelDefinition, target: CaptureTarget, options: RuntimeOptions) throws {
        self.model = model
        self.definition = definition
        self.target = target
        self.options = options
        guard let r = FrameResizer() else { throw NSError(domain: "AgentTrainer", code: 1, userInfo: [NSLocalizedDescriptionKey: "Metal is unavailable"]) }
        resizer = r
    }

    public var currentStats: RuntimeStats { lock.lock(); defer { lock.unlock() }; return stats }
    public var isPaused: Bool { lock.lock(); defer { lock.unlock() }; return paused }

    /// Sets the instruction embedding (nil = no instruction). Takes effect on the next step.
    public func setInstruction(_ embedding: [Float]?, text: String? = nil) { lock.lock(); self.text = embedding; instructionText = text; lock.unlock() }
    public func setThinkingExtra(_ v: MLXArray?) { lock.lock(); thinkingExtra = v; lock.unlock() }
    /// Switches to the weights in `url` between episodes (or right away when not in a game environment).
    public func loadWeights(_ url: URL) { lock.lock(); pendingWeights = url; lock.unlock() }
    /// Presses and releases a key (an environment's go key), marked as synthetic. Loop thread only.
    public func tapKey(_ code: UInt16) { executor.tap(keyCode: code) }
    public func latestFrame() -> CapturedFrame? { lock.lock(); defer { lock.unlock() }; return latest }

    public func start(excluding own: [SCRunningApplication]) async throws {
        guard AXIsProcessTrusted() || options.dryRun else {
            throw NSError(domain: "AgentTrainer", code: 2, userInfo: [NSLocalizedDescriptionKey: "AgentTrainer needs Accessibility permission to press keys and move the mouse."])
        }
        executor.mouseMode = options.mouseMode
        executor.sensitivity = options.mouseSensitivity
        capturer.onFrame = { [weak self] f in
            guard let self else { return }
            self.lock.lock(); self.latest = f; self.lock.unlock()
        }
        capturer.onStop = { [weak self] e in self?.stop(reason: e?.localizedDescription ?? "Capture stopped") }
        // the pointer as the model's training recordings had it
        let settings = CaptureSettings.fitting(target, maxHeight: options.captureMaxHeight, fps: options.captureFPS,
                                               showsCursor: definition.capturesCursor)
        try await capturer.start(target, settings: settings, excluding: own)
        if !options.views.isEmpty {
            let feed = ViewFeed(views: options.views, findsBars: rl != nil)
            feed.onStop = { [weak self] why in self?.stop(reason: "A camera view stopped (\(why))") }
            try await feed.start(excluding: own)
            viewFeed = feed
        }
        tap.ignoredHotkeys = options.hotkeys
        tap.onEvent = { [weak self] e in self?.human(e) }
        // The tap feeds takeover detection and the person's input as history while they're in
        // control (needs Input Monitoring); without it the model still runs.
        try? tap.start()
        running = true
        workspaceObserver = NSWorkspace.shared.notificationCenter.addObserver(forName: NSWorkspace.didActivateApplicationNotification, object: nil, queue: nil) { [weak self] n in
            guard let app = n.userInfo?[NSWorkspace.applicationUserInfoKey] as? NSRunningApplication else { return }
            self?.lock.lock(); self?.frontmostPID = app.processIdentifier; self?.lock.unlock()
        }
        activity = ProcessInfo.processInfo.beginActivity(options: [.userInitiated, .latencyCritical, .idleSystemSleepDisabled, .idleDisplaySleepDisabled],
                                                         reason: "Running an AI model in real time")
        controlStart = HostClock.now()
        // In a game environment (RL) the model plays without an instruction or screen text, which is
        // also what RLTrainer feeds it (`playLanguage`): PPO must score the policy that played.
        if definition.architecture.usesDecoderMemory { feed = LanguageFeed(architecture: definition.architecture, encoder: rl == nil ? encoder : nil) }
        if definition.architecture.screenText && rl == nil {
            let t = DispatchSource.makeTimerSource(queue: ocrQueue)
            t.schedule(deadline: .now() + 0.2, repeating: ScreenTextReader.interval)
            t.setEventHandler { [weak self] in
                guard let self, let f = self.latestFrame() else { return }
                let items = ScreenTextReader.read(f.pixelBuffer, maxItems: self.definition.architecture.screenTextItems)
                self.lock.lock(); self.screenItems = items; self.lock.unlock()
            }
            t.resume()
            ocrTimer = t
        }
        loopStarted = true
        DispatchQueue.global(qos: .userInteractive).async { [weak self] in
            self?.loop()
            self?.loopFinished.signal()
        }
    }

    /// Waits for the loop thread to finish its current step and release held input. Call after
    /// `stop()` before quitting, so the process never exits while the GPU is mid-step.
    @discardableResult
    public func waitUntilStopped(timeout: Double = 2) -> Bool {
        guard loopStarted else { return true }
        let ok = loopFinished.wait(timeout: .now() + timeout) == .success
        if ok { loopStarted = false }
        return ok
    }

    public func stop(reason: String? = nil) {
        lock.lock()
        guard running else { lock.unlock(); return }
        running = false
        if let s = controlStart { controlRanges.append((s, HostClock.now())); controlStart = nil }
        lock.unlock()
        ocrTimer?.cancel()
        ocrTimer = nil
        if let a = activity { ProcessInfo.processInfo.endActivity(a); activity = nil }
        if let o = workspaceObserver { NSWorkspace.shared.notificationCenter.removeObserver(o); workspaceObserver = nil }
        tap.stop()
        let feed = viewFeed
        Task { await capturer.stop(); await feed?.stop() }
        DispatchQueue.main.async { self.onStop?(reason) }
    }

    /// Hands control to the person (`true`) or back to the model, for a correction. Like a pause,
    /// but shown and recorded as a correction.
    public func setCorrecting(_ on: Bool) {
        lock.lock(); stats.correcting = on; lock.unlock()
        setPaused(on, reason: on ? "Correcting: you are in control" : "")
    }

    public var isCorrecting: Bool { lock.lock(); defer { lock.unlock() }; return stats.correcting }

    public func setPaused(_ p: Bool, reason: String = "") {
        lock.lock()
        if !p { stats.correcting = false }
        paused = p
        pauseReason = reason
        stats.paused = p
        stats.pauseReason = reason
        let now = HostClock.now()
        if p, let s = controlStart { controlRanges.append((s, now)); controlStart = nil }
        if !p, controlStart == nil { controlStart = now }
        lock.unlock()
        if p { executor.releaseAll(); output.clear() }
    }

    // MARK: Human input

    private func human(_ e: InputEventRecord) {
        guard !e.isSynthetic else { return }
        lock.lock()
        switch e.kind {
        case .keyDown: humanKeys.insert(e.code)
        case .keyUp: humanKeys.remove(e.code)
        case .flagsChanged: if e.flags & 2 != 0 { humanKeys.insert(e.code) } else { humanKeys.remove(e.code) }
        case .buttonDown: humanButtons.insert(Int(e.code))
        case .buttonUp: humanButtons.remove(Int(e.code))
        case .mouseMove: humanDelta.dx += CGFloat(e.dx); humanDelta.dy += CGFloat(e.dy); humanMoved += Double(abs(e.dx) + abs(e.dy))
        case .scroll: humanScroll.dx += CGFloat(e.dx); humanScroll.dy += CGFloat(e.dy)
        }
        let takeover = options.pauseOnHumanInput && !paused && (e.kind == .keyDown || e.kind == .buttonDown || e.kind == .scroll || humanMoved > 12)
        lock.unlock()
        if takeover {
            lock.lock(); stats.takeovers += 1; lock.unlock()
            setPaused(true, reason: "You took over. Press the pause shortcut or Resume to hand back control.")
        }
    }

    /// The person's input over the last window, as a model action (history while they're in control).
    private func drainHuman(area: CGRect) -> TimestepAction {
        lock.lock(); defer { lock.unlock() }
        var a = TimestepAction()
        a.keys = Set(humanKeys.compactMap { KeyCatalog.byKeyCode[$0]?.id })
        a.pointer = Set(humanButtons.compactMap { b in PointerEvent.allCases.first { $0.buttonNumber == b } })
        if let s = PointerEvent.fromScroll(lines: humanScroll.dx, humanScroll.dy) { a.pointer.insert(s) }
        a.dx = humanDelta.dx; a.dy = humanDelta.dy
        let loc = CGEvent(source: nil)?.location ?? .zero
        a.absX = min(1, max(0, (loc.x - area.minX) / max(area.width, 1)))
        a.absY = min(1, max(0, (loc.y - area.minY) / max(area.height, 1)))
        humanDelta = .zero; humanScroll = .zero; humanMoved = 0
        return a
    }

    /// A person's input as the AI would have made it: only keys, buttons and mouse movement the
    /// model has and is allowed to use; movement in the model's units (before Run sensitivity).
    static func asModelAction(_ h: TimestepAction, space: ActionSpaceConfig, permissions: ActionPermissions, sensitivity: Double) -> TimestepAction {
        var a = h
        let known = Set(space.keys)
        a.keys = h.keys.filter { known.contains($0) && permissions.allows(key: $0) }
        let pointers = Set(space.pointerEvents)
        a.pointer = h.pointer.filter { pointers.contains($0) && ($0.isScroll ? permissions.scroll : permissions.mouseButtons) }
        if !space.movesMouse || !permissions.mouseMovement {
            a.dx = 0; a.dy = 0
        } else {
            let k = sensitivity > 0 ? 1 / sensitivity : 1
            a.dx = h.dx * k; a.dy = h.dy * k
        }
        return a
    }

    /// The AI's action with the person's input on top (both pressing at once counts as pressed).
    static func merge(_ ai: TimestepAction, _ person: TimestepAction, absolute: Bool) -> TimestepAction {
        var m = ai
        m.keys.formUnion(person.keys)
        m.pointer.formUnion(person.pointer)
        if absolute {
            if person.dx != 0 || person.dy != 0 { m.absX = person.absX; m.absY = person.absY }
        } else {
            m.dx += person.dx; m.dy += person.dy
        }
        return m
    }

    // MARK: Loop

    /// Blacks out normalised regions of a size x size RGB8 image.
    static func blackOut(_ rgb: inout Data, size: Int, _ masks: [CGRect]) { blackOut(&rgb, width: size, height: size, masks) }

    static func blackOut(_ rgb: inout Data, width: Int, height: Int, _ masks: [CGRect]) {
        rgb.withUnsafeMutableBytes { raw in
            let p = raw.bindMemory(to: UInt8.self)
            for m in masks {
                let x0 = max(0, Int((m.minX * Double(width)).rounded(.down))), x1 = min(width, Int((m.maxX * Double(width)).rounded(.up)))
                let y0 = max(0, Int((m.minY * Double(height)).rounded(.down))), y1 = min(height, Int((m.maxY * Double(height)).rounded(.up)))
                guard x1 > x0, y1 > y0 else { continue }
                for y in y0 ..< y1 { for i in (y * width + x0) * 3 ..< (y * width + x1) * 3 { p[i] = 0 } }
            }
        }
    }

    private func loop() {
        stepper = PolicyStepper(model: model)
        stepper.temperature = options.temperature
        stepper.useActionHistory = options.useActionHistory
        stepper.quality = options.asksForGoodMoves && definition.learnsGoodMoves ? 1 : nil
        let rate = definition.architecture.stepRateHz
        let period = UInt64(1_000_000_000 / rate)
        let size = definition.architecture.frameWidth, sizeH = definition.architecture.frameHeight
        let space = definition.actions
        let absolute = space.mouseMode == .absolute && space.movesMouse
        // a model that doesn't move the mouse never does, whatever the Run tab allows
        var permissions = options.permissions
        if !space.movesMouse { permissions.mouseMovement = false }
        let area = target.frame
        let masks = options.masks
        let rl = self.rl
        // Training in a game scores every sampled class as done, so the policy may only sample what
        // the permissions let through; plain Run samples freely and filters at execution.
        stepper.constraints = rl != nil ? ActionConstraints(space: space, permissions: permissions) : ActionConstraints(space: space)
        rl?.constraints = stepper.constraints
        // Episodes keep the playing policy's own log-probabilities and value estimates for PPO.
        stepper.computesValue = rl != nil
        var next = HostClock.now()
        var tickTimes: [UInt64] = []
        var actionCount = 0
        var stepTimes: [Double] = []
        let warmer = options.keepGPUWarm ? GPUWarmer() : nil
        defer { warmer?.finish() }
        var insight = options.insight
        var insightUpdates = 0
        let history = FrameHistory(capacity: definition.architecture.contextSteps, source: size, sourceHeight: sizeH)
        // Plan models look every `actPerLook` ticks and play their plan in between.
        let plans = definition.architecture.usesPlans, actPerLook = definition.architecture.actStepsPerLook
        var plan: [TimestepAction] = [], planIndex = 0, ticksSinceLook = 0
        var planNoise = PlanNoise(), lastExecuted = TimestepAction()
        var executedRows: [[Float]] = []
        while true {
            lock.lock(); let isRunning = running; lock.unlock()
            if !isRunning { break }
            next += period
            let now = HostClock.now()
            if now > next + period {
                lock.lock(); stats.droppedTicks += Int((now - next) / period); lock.unlock()
                next = now
            }
            HostClock.sleep(untilNanoseconds: next)
            warmer?.finish()
            guard let frame = latestFrame() else { continue }
            let t0 = HostClock.now()

            lock.lock(); let text = self.text, extra = self.thinkingExtra, isPaused = paused, prev = previous
            let items = screenItems, insText = instructionText, front = frontmostPID, newWeights = pendingWeights; lock.unlock()
            let focusOK = !options.focusGuard || target.isDisplay || front == target.processID

            // Game environment: what the bar says decides whether the model acts this tick.
            var tick: RLCollector.Tick?
            if let rl {
                let t = rl.tick(frame: frame.pixelBuffer, controllable: !isPaused && focusOK)
                tick = t
                if let url = newWeights, !t.act || t.newEpisode { swapWeights(url) }
                if t.newEpisode {
                    stepper.reset()
                    plan = []; executedRows = []
                    lock.lock(); previous = nil; lock.unlock()
                }
                if !t.act {
                    executor.releaseAll()
                    _ = drainHuman(area: area)
                    output.set(keys: [], buttons: [], velocity: .zero, scroll: .zero)
                    warmer?.fill(until: next + period)
                    continue
                }
            } else if let url = newWeights {
                swapWeights(url)
            }
            // Plans: look (run the model) every `actPerLook` act steps; in between, play the plan.
            let look = !plans || plan.isEmpty || ticksSinceLook >= actPerLook
            var action = TimestepAction()
            var rgb = Data()
            var viewData: [String: Data] = [:]
            var t1 = t0, t2 = t0, tm = t0
            var sampled: [Int32] = []
            let loc = CGEvent(source: nil)?.location ?? .zero
            let cursor = absolute ? CGPoint(x: (loc.x - area.minX) / max(area.width, 1), y: (loc.y - area.minY) / max(area.height, 1)) : nil
            if look {
            let frameMasks = masks + (tick?.masks ?? [])
            let ok: Bool? = resizer.resize(frame.pixelBuffer, width: size, height: sizeH, cursor: cursor) { buf in
                rgb = Data(buf)
                if !frameMasks.isEmpty { Self.blackOut(&rgb, width: size, height: sizeH, frameMasks) }
                return true
            }
            guard ok == true else { continue }
            // Extra camera views: each fresh picture at its own size (frozen or missing views are left out).
            if let feed = viewFeed {
                let fresh = feed.freshFrames()
                for v in feed.views {
                    guard let f = fresh[v.spec.id] else { continue }
                    let s = v.spec.size
                    let bar = feed.barMask(v.spec.id, f.pixelBuffer)
                    _ = resizer.resize(f.pixelBuffer, size: s) { buf in
                        var d = Data(buf)
                        if let bar { Self.blackOut(&d, size: s, [bar]) }
                        viewData[v.spec.id] = d
                    }
                }
                if let cfg = definition.architecture.views, cfg.mode == .tiled { ViewComposer.tile(&rgb, width: size, height: sizeH, config: cfg, views: viewData) }
            }
            let tokenViews = definition.architecture.views?.mode == .tokens
            let viewInputs: [String: MLXArray]? = tokenViews ? viewData.reduce(into: [:]) { out, kv in
                let s = definition.architecture.extraViews.first { $0.id == kv.key }?.size ?? 0
                if s > 0 { out[kv.key] = MLXArray(kv.value, [s, s, 3], dtype: .uint8) }
            } : nil
            let input = MLXArray(rgb, [sizeH, size, 3], dtype: .uint8)
            t1 = HostClock.now()
            let prevAction = tick?.newEpisode == true ? nil : prev
            if let feed {
                feed.setInstruction(rl == nil ? insText : nil)
                if let items { feed.setScreenText(items) }
                if case .some(let l) = feed.update() { stepper.setLanguage(l) }
            }
            lock.lock(); if let p = pendingInsight { insight = p; pendingInsight = nil }; lock.unlock()
            if insight?.memory == true { history.push(rgb) }
            var request: InsightRequest?
            if let ins = insight, onInsight != nil {
                let every = max(1, Int((Double(rate) / max(ins.updatesPerSecond, 1)).rounded()))
                if stats.steps % every == 0 { request = ins.request(update: insightUpdates); insightUpdates += 1 }
            }
            tm = HostClock.now()
            // (in a game environment: no instruction, as RLTrainer scores it)
            let result = stepper.step(frame: input, text: rl == nil ? text : nil, previousAction: prevAction,
                                      previousPlan: plans && !executedRows.isEmpty ? space.planSummary(executedRows[...]) : nil, thinkingExtra: rl == nil ? extra : nil,
                                      observation: tick?.observation, views: viewInputs,
                                      insight: request)
            if let r = result.insight, let ins = insight {
                var f = InsightFrame(insight: r)
                f.vision = Self.image(rgb, width: size, height: sizeH, gray: definition.architecture.grayscale)
                if let state = r.state, let map = ins.mindMap, let p = map.project(state) { f.mind = (p.x, p.y) }
                if !r.memory.isEmpty, let peak = r.memory.indices.dropFirst().max(by: { r.memory[$0] < r.memory[$1] }), r.memory[peak] > 0 {
                    f.peakSecondsAgo = Double(peak) / Double(definition.architecture.lookRate)
                    f.peakImage = history.image(age: peak)
                }
                onInsight?(f)
                lock.lock(); stats.insightMs = stats.insightMs * 0.8 + r.milliseconds * 0.2; lock.unlock()
            }
            // Training in a game: keep exactly what the model saw and chose.
            if tick != nil && !plans {
                rl?.record(frame: rgb, classes: result.classes, views: tokenViews ? viewData : [:], logProb: result.logProb, value: result.value)
            }
            t2 = HostClock.now()
            if plans, let p = result.plan {
                // one random number per key / button for the whole plan (see PlanOutput.actions)
                plan = p.actions(space: space, random: options.temperature > 0 ? planNoise.next(count: p.heldCount, held: PlanNoise.held(lastExecuted, space: space)) : nil)
                action = plan[0]; planIndex = 1; ticksSinceLook = 0
                // Training in a game: each look is one decision, with the rows it plans to play until the next look
                if tick != nil, let rl {
                    let rows = (0 ..< actPerLook).flatMap { space.planRow(plan[min($0, plan.count - 1)]) }
                    rl.recordLook(frame: rgb, classes: space.encode(plan[0]), rows: rows, views: tokenViews ? viewData : [:], value: result.value)
                }
                onPlan?(PlanPreview(plan: p, actions: plan, space: space, actPerLook: actPerLook, rate: rate))
            } else {
                action = space.decode(result.classes)
            }
            sampled = result.classes
            } else {
                action = plan[min(planIndex, plan.count - 1)]
                planIndex += 1
            }
            ticksSinceLook += 1

            // Your own input this step, reduced to what the AI itself could have done. With
            // "count my input as the AI's" on it goes into the AI's history whether or not it is in
            // control, so it carries on from your moves. Input to another app never counts.
            let human = drainHuman(area: area)
            let mine = options.humanInputAsHistory && focusOK
                ? Self.asModelAction(human, space: space, permissions: permissions, sensitivity: options.mouseSensitivity) : nil
            var executed = TimestepAction()
            if isPaused || !focusOK {
                executor.releaseAll()
                executed = mine ?? (isPaused && !options.humanInputAsHistory ? action : TimestepAction())
                if !focusOK && !isPaused { lock.lock(); stats.pauseReason = "Waiting for \(target.info.appName ?? "the target") to be in front"; lock.unlock() }
            } else {
                if !absolute { action.absX = Double(cursor?.x ?? 0.5); action.absY = Double(cursor?.y ?? 0.5) }
                if options.dryRun {
                    executed = action
                } else {
                    executor.apply(action, absolute: absolute, area: area, permissions: permissions)
                    executed = action
                    executed.keys = executor.heldKeys
                    executed.pointer = action.pointer.filter { $0.isScroll ? permissions.scroll : permissions.mouseButtons }
                    if !permissions.mouseMovement { executed.dx = 0; executed.dy = 0 }
                }
                if let mine { executed = Self.merge(executed, mine, absolute: absolute) }
                lock.lock(); stats.pauseReason = ""; lock.unlock()
            }
            let enc = space.encode(executed)
            lastExecuted = executed
            if plans {
                executedRows.append(space.planRow(executed))
                if executedRows.count > actPerLook { executedRows.removeFirst(executedRows.count - actPerLook) }
            }
            if !executed.keys.isEmpty || !executed.pointer.isEmpty || executed.dx != 0 || executed.dy != 0 { actionCount += 1 }
            let t3 = HostClock.now()

            // HUD: what the model is doing (even in dry run).
            output.set(keys: isPaused ? [] : action.keys, buttons: isPaused ? [] : Set(action.pointer.compactMap(\.buttonNumber)),
                       velocity: CGVector(dx: action.dx * Double(rate), dy: action.dy * Double(rate)),
                       scroll: action.pointer.contains(where: \.isScroll) ? CGVector(dx: 0, dy: action.pointer.contains(.scrollUp) || action.pointer.contains(.scrollUpFast) ? 1 : -1) : .zero)
            if look, plans || stats.steps % 3 == 0, let onVision, let img = Self.image(rgb, width: size, height: sizeH, gray: definition.architecture.grayscale) { onVision(img) }
            if look, plans || stats.steps % 6 == 0, let onViews, let feed = viewFeed {
                var imgs: [String: CGImage] = [:]
                for v in feed.views { if let d = viewData[v.spec.id], let img = Self.image(d, size: v.spec.size, gray: definition.architecture.grayscale) { imgs[v.spec.id] = img } }
                onViews(imgs)
            }

            tickTimes.append(t3)
            if tickTimes.count > rate { tickTimes.removeFirst(tickTimes.count - rate) }
            lock.lock()
            // In a game environment the model's history is what it chose (as training replays it).
            previous = rl != nil && !plans ? sampled : enc
            stats.steps += 1
            if look {
                stats.preprocessMs = stats.preprocessMs * 0.9 + Double(t1 - t0) / 1e6 * 0.1
                stats.modelMs = stats.modelMs * 0.9 + Double(t2 - tm) / 1e6 * 0.1
                stepTimes.append(Double(t2 - tm) / 1e6)
            }
            if stepTimes.count == 150 { stats.earlyStepMs = stepTimes[50 ..< 150].reduce(0, +) / 100 }
            if stepTimes.count > 150 { stats.lateStepMs = stepTimes.suffix(100).reduce(0, +) / 100 }
            stats.frameAgeMs = stats.frameAgeMs * 0.9 + Double(t0 > frame.hostNs ? t0 - frame.hostNs : 0) / 1e6 * 0.1
            stats.endToEndMs = stats.endToEndMs * 0.9 + Double(t3 > frame.hostNs ? t3 - frame.hostNs : 0) / 1e6 * 0.1
            if tickTimes.count > 1 { stats.fps = Double(tickTimes.count - 1) / (Double(tickTimes.last! - tickTimes.first!) / 1e9) }
            stats.actionsPerSecond = stats.actionsPerSecond * 0.95 + Double(actionCount) * Double(rate) * 0.05
            if let feed = viewFeed { stats.viewAgesMs = feed.ages().compactMapValues { $0 } }
            actionCount = 0
            lock.unlock()
            warmer?.fill(until: next + period)
        }
        executor.releaseAll()
        output.clear()
    }

    /// Loads new weights into the model and rebuilds the stepper (its compiled steps hold the old ones).
    private func swapWeights(_ url: URL) {
        lock.lock(); pendingWeights = nil; lock.unlock()
        do {
            try model.loadWeights(from: url)
            let fresh = PolicyStepper(model: model)
            fresh.temperature = stepper.temperature
            fresh.useActionHistory = stepper.useActionHistory
            fresh.quality = stepper.quality
            fresh.constraints = stepper.constraints
            fresh.computesValue = stepper.computesValue
            stepper = fresh
            lock.lock(); previous = nil; lock.unlock()
            onWeightsLoaded?(url, nil)
        } catch {
            onWeightsLoaded?(url, error)
        }
    }

    static func image(_ rgb: Data, size: Int, gray: Bool) -> CGImage? { image(rgb, width: size, height: size, gray: gray) }

    static func image(_ rgb: Data, width: Int, height: Int, gray: Bool) -> CGImage? {
        var bytes = rgb
        if gray {
            bytes.withUnsafeMutableBytes { p in
                let b = p.bindMemory(to: UInt8.self)
                for i in stride(from: 0, to: b.count, by: 3) {
                    let y = UInt8(min(255, Double(b[i]) * 0.299 + Double(b[i + 1]) * 0.587 + Double(b[i + 2]) * 0.114))
                    b[i] = y; b[i + 1] = y; b[i + 2] = y
                }
            }
        }
        guard let provider = CGDataProvider(data: bytes as CFData) else { return nil }
        return CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 24, bytesPerRow: width * 3,
                       space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGBitmapInfo(rawValue: 0), provider: provider,
                       decode: nil, shouldInterpolate: false, intent: .defaultIntent)
    }
}

/// A plan as the HUD shows it: the likeliest keys and buttons over the plan's act steps (held as
/// played, and how likely), and the planned mouse movement.
public struct PlanPreview: Sendable, Equatable {
    public struct Row: Sendable, Equatable { public let label: String; public let held: [Bool]; public let probability: [Float] }
    public let rows: [Row]
    /// Relative mouse movement per act step (points per second).
    public let mouse: [CGVector]
    /// Act steps played before the next look (the rest is lookahead).
    public let played: Int
    public let rate: Int

    public init(plan p: PlanOutput, actions: [TimestepAction], space: ActionSpaceConfig, actPerLook: Int, rate: Int) {
        var rows: [(Int, Row)] = []
        let names = space.keys.map { KeyCatalog.info($0)?.label ?? $0 } + space.pointerEvents.map(\.rawValue)
        for i in 0 ..< p.heldCount {
            let probs = (0 ..< p.steps).map { p.probability(step: $0, i) }
            guard let peak = probs.max(), peak > 0.15 else { continue }
            let held = actions.map { i < space.keys.count ? $0.keys.contains(space.keys[i]) : $0.pointer.contains(space.pointerEvents[i - space.keys.count]) }
            rows.append((probs.firstIndex { $0 > 0.15 } ?? 0, Row(label: names[i], held: held, probability: probs)))
        }
        self.rows = Array(rows.sorted { $0.0 < $1.0 }.prefix(6).map(\.1))
        mouse = actions.map { CGVector(dx: $0.dx * Double(rate), dy: $0.dy * Double(rate)) }
        played = actPerLook
        self.rate = rate
    }
}
