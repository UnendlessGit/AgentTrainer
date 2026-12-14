import AppKit
import ATCapture
import ATCore
import ATModel
import ATRuntime
import Foundation
import MLX
import Observation

/// RL Training (reinforcement learning) in a game: the model plays episodes in the Run tab's window while the
/// engine learns from them. Episodes are batched; when a batch is full the game is held between
/// episodes, the engine updates the model, the new weights go in and play continues.
@MainActor @Observable
final class ReinforceController {
    enum Phase: Equatable { case idle, loading, playing, updating, stopping }

    private let settings: AppSettings
    private let models: ModelStore
    private let runner: RunController

    private(set) var phase = Phase.idle {
        didSet {
            // Keeps macOS from App Napping this app while RL runs: a napped app's XPC engine loses
            // priority and PPO updates run ~2× slower (see `TrainingController.activity`).
            if phase != .idle, activity == nil {
                activity = ProcessInfo.processInfo.beginActivity(options: [.userInitiated, .latencyCritical], reason: "Reinforcement learning")
            } else if phase == .idle, let a = activity {
                ProcessInfo.processInfo.endActivity(a)
                activity = nil
            }
        }
    }
    @ObservationIgnored private var activity: NSObjectProtocol?
    private(set) var modelID: UUID?
    /// What the game's data bar says right now.
    private(set) var env = RLCollector.Status()
    /// Episodes played in this session.
    private(set) var episodes: [RLEpisodeMeta] = []
    /// Updates over the model's life (earlier sessions from its training log).
    private(set) var updates: [RLUpdateStats] = []
    private(set) var stepsThisBatch = 0
    private(set) var updateStarted: Date?
    private(set) var startedAt: Date?
    private(set) var decisionsPerSecond = 0.0
    /// What each camera view last fed the model (view id → picture), for the HUD.
    private(set) var viewImages: [String: CGImage] = [:]
    /// Why the last episode was thrown away (shown for a few seconds).
    private(set) var note: String?
    private var noteTime = Date.distantPast
    var errorMessage: String?
    private(set) var logs: [String] = []
    let hud = HUDPanelController()

    private var runtime: AgentRuntime?
    private var collector: RLCollector?
    private var connection: NSXPCConnection?
    private var jobID: String?
    private var session: URL?
    private var pending: [URL] = []
    private let gate = Gate()
    private var registry: InputRegistry?
    private var timer: Timer?

    init(settings: AppSettings, models: ModelStore, runner: RunController) {
        self.settings = settings
        self.models = models
        self.runner = runner
    }

    var isActive: Bool { phase != .idle }
    var model: ModelEntry? { models.entry(modelID) }

    // MARK: Stats

    var bestEpisode: RLEpisodeMeta? { episodes.max { $0.reward < $1.reward } }
    var recentAverage: Double? {
        let last = episodes.suffix(20)
        return last.isEmpty ? nil : last.map(\.reward).reduce(0, +) / Double(last.count)
    }
    var footerLine: String? {
        switch phase {
        case .idle: nil
        case .loading: "Starting RL Training"
        case .playing: "RL Training · episode \(episodes.count + 1)"
        case .updating: "RL Training · updating the model"
        case .stopping: "RL Training · saving"
        }
    }

    /// Updates written in the model's training log (earlier sessions).
    func loadHistory(for entry: ModelEntry) {
        guard !isActive || modelID != entry.id else { return }
        guard let text = try? String(contentsOf: entry.url.appendingPathComponent(ModelPackage.log), encoding: .utf8) else { updates = []; return }
        let dec = TrainingJSON.decoder()
        updates = text.split(separator: "\n").compactMap { try? dec.decode(TrainingLogLine.self, from: Data($0.utf8)).rl }
    }

    /// When the last session of `modelID` ended (nil while one runs or before any).
    private(set) var lastSessionEnded: Date?
    /// Whether `entry`'s latest session, running or finished, is the one held here. A finished
    /// session's episodes stay on show until the next session starts.
    func showsSession(of entry: ModelEntry) -> Bool { modelID == entry.id && (isActive || lastSessionEnded != nil) }

    // MARK: Start / stop

    func toggle(model entry: ModelEntry?) async {
        if isActive { stop() } else if let entry { await start(model: entry) }
    }

    func start(model entry: ModelEntry) async {
        guard phase == .idle else { return }
        errorMessage = nil
        if runner.isRunning { errorMessage = "Stop the AI in the Run tab first: RL Training plays in the same window."; return }
        if runner.targets.isEmpty { await runner.refreshTargets() }
        guard runner.selectedTarget != nil else { errorMessage = "Choose the game's window or display in the Run tab first."; return }
        let dir = settings.paths.cacheRoot.appendingPathComponent("rl-sessions", isDirectory: true)
            .appendingPathComponent("\(entry.id.uuidString.prefix(8))-\(Int(Date().timeIntervalSince1970))", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir.appendingPathComponent("episodes"), withIntermediateDirectories: true)
        session = dir
        modelID = entry.id
        loadHistory(for: entry)
        episodes = []; lastSessionEnded = nil; pending = []; stepsThisBatch = 0; gate.reset(threshold: 0); logs = []; note = nil
        phase = .loading
        let req = RLSessionRequest(modelURL: entry.url, sessionDirectory: dir, pretrainedRoot: settings.paths.pretrainedRoot,
                                   memoryLimitGB: settings.stored.mlxMemoryLimitGB, startCheckpoint: entry.definition.activeCheckpoint)
        guard let data = try? JSONEncoder().encode(EngineJob.reinforce(req)) else { phase = .idle; return }
        engine()?.submit(data) { [weak self] id, err in
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    guard let self else { return }
                    if let err { self.fail(err) } else {
                        self.jobID = id.flatMap { String(data: $0, encoding: .utf8) }
                        // Keeps the engine at full priority until the job ends
                        // (see `EngineServiceProtocol.holdPriority`).
                        self.engine()?.holdPriority {}
                    }
                }
            }
        }
    }

    /// Stops playing and saves: the engine finishes any update in progress and writes a checkpoint.
    func stop() {
        guard phase != .idle, phase != .stopping else { return }
        phase = .stopping
        stopRuntime()
        if let id = jobID { engine()?.control(id, command: "stop") { _ in } } else { finish() }
    }

    private func fail(_ message: String) {
        errorMessage = message
        stopRuntime()
        finish()
    }

    private func finish() {
        if phase != .idle { lastSessionEnded = Date() }
        phase = .idle
        jobID = nil
        hud.hide()
        timer?.invalidate(); timer = nil
        models.refresh()
        // good moves learns from past sessions too: keep this one's episodes (pruned to its memory)
        if let s = session {
            if let id = modelID, let e = models.entry(id), e.definition.rlMethod == .goodMoves {
                pruneRemembered(e)
                let left = (try? FileManager.default.contentsOfDirectory(atPath: s.appendingPathComponent("episodes").path)) ?? []
                if left.isEmpty { try? FileManager.default.removeItem(at: s) }
            } else {
                try? FileManager.default.removeItem(at: s)
            }
        }
        session = nil
    }

    /// Good moves: this model's kept episodes (every session) beyond its "Play remembered" are deleted, oldest first.
    private func pruneRemembered(_ e: ModelEntry) {
        guard let s = session else { return }
        let fm = FileManager.default
        let prefix = String(e.id.uuidString.prefix(8)) + "-"
        let minutes = e.definition.reinforcement?.hyperparameters.episodeMemoryMinutes ?? 30
        var budget = minutes * 60 * Double(e.definition.architecture.stepRateHz) * 1.2   // a little spare: training picks the newest
        var all: [(Date, URL, Int)] = []
        for d in (try? fm.contentsOfDirectory(at: s.deletingLastPathComponent(), includingPropertiesForKeys: nil)) ?? [] where d.lastPathComponent.hasPrefix(prefix) {
            for ep in (try? fm.contentsOfDirectory(at: d.appendingPathComponent("episodes"), includingPropertiesForKeys: [.contentModificationDateKey])) ?? [] {
                let steps = (try? JSONSerialization.jsonObject(with: Data(contentsOf: ep.appendingPathComponent("meta.json")))) .flatMap { ($0 as? [String: Any])?["steps"] as? Int } ?? 0
                all.append(((try? ep.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast, ep, steps))
            }
        }
        for (_, url, steps) in all.sorted(by: { $0.0 > $1.0 }) {
            if budget > 0 { budget -= Double(steps) } else { try? fm.removeItem(at: url) }
        }
    }

    private func stopRuntime() {
        collector?.stop()
        if let rt = runtime {
            rt.stop()
            Task.detached { rt.waitUntilStopped() }
        }
        runtime = nil
        collector = nil
    }

    // MARK: Playing

    /// The engine has the model loaded: start playing with its weights.
    private func beginPlaying(weights: URL, update: Int) async {
        guard phase == .loading, let entry = models.entry(modelID), let target = runner.selectedTarget, let session else { return }
        do {
            let def = try ModelPackage.read(entry.url)
            let model: PolicyModel = try await Task.detached(priority: .userInitiated) {
                let m = PolicyModel(architecture: def.architecture, actions: def.actions, reinforcement: true)
                try m.loadWeights(from: weights)
                m.train(false)
                m.convert(to: .bfloat16)
                return m
            }.value
            var o = runner.runtimeOptions(target: target)
            o.asksForGoodMoves = true   // good moves learns from what it plays when asked (Run's toggle is for Run)
            // PPO learns from what the policy really chose: sample at temperature 1, keep its own history.
            o.temperature = 1
            o.dryRun = false
            o.humanInputAsHistory = false
            o.pauseOnHumanInput = true
            o.views = runner.windows.feedViews(for: def)
            let rt = try AgentRuntime(model: model, definition: def, target: target, options: o)
            let registry = InputRegistry(url: entry.url, settings: def.reinforcement ?? ReinforcementSettings())
            self.registry = registry
            let goKey = ElkbornProtocol.goKeyCode
            let c = RLCollector(directory: session.appendingPathComponent("episodes"), frameSize: def.architecture.frameSize, slotCount: def.actions.slotCount,
                                stepRateHz: def.architecture.stepRateHz, usesActionHistory: o.useActionHistory,
                                goKeyCode: goKey, assignSlots: { registry.slots(for: $0) }, pressGo: { [weak rt] in rt?.tapKey(goKey) })
            c.frameHeight = def.architecture.frameHeight
            if def.architecture.usesPlans { c.planLayout = (def.architecture.actStepsPerLook, def.actions.planWidth) }
            c.setPolicyVersion(update)
            // token-mode camera views are stored with each episode (tiled ones are in the main frames)
            if def.architecture.views?.mode == .tokens { c.viewSizes = Dictionary(uniqueKeysWithValues: def.architecture.extraViews.map { ($0.id, $0.size) }) }
            let threshold = (def.reinforcement ?? ReinforcementSettings()).hyperparameters.stepsPerUpdate
            gate.reset(threshold: threshold)
            let gate = self.gate
            c.onEpisode = { [weak self, weak c] meta, dir in
                // On the loop thread, right as the episode ends: hold the next one if the batch is full.
                if gate.add(meta.steps) { c?.setHold(true) }
                DispatchQueue.main.async { MainActor.assumeIsolated { self?.episodeFinished(meta, dir) } }
            }
            c.onDiscard = { [weak self] why in DispatchQueue.main.async { MainActor.assumeIsolated { self?.showNote(why) } } }
            c.onStatus = { [weak self] s in DispatchQueue.main.async { MainActor.assumeIsolated { self?.env = s } } }
            rt.rl = c
            viewImages = [:]
            rt.onViews = { [weak self] imgs in DispatchQueue.main.async { MainActor.assumeIsolated { self?.viewImages = imgs } } }
            rt.onWeightsLoaded = { [weak self, weak c] _, error in
                // New weights in use: play on.
                gate.reset(threshold: threshold)
                c?.setHold(false)
                DispatchQueue.main.async {
                    MainActor.assumeIsolated {
                        guard let self else { return }
                        if let error { self.showNote("Couldn't load the new weights: \(error.localizedDescription)") }
                        if self.phase == .updating { self.phase = .playing }
                        self.stepsThisBatch = 0
                    }
                }
            }
            rt.onStop = { [weak self] reason in MainActor.assumeIsolated { if let reason { self?.errorMessage = reason }; self?.stop() } }
            try await rt.start(excluding: runner.ownApps)
            runtime = rt
            collector = c
            phase = .playing
            startedAt = Date()
            showHUD(target: target)
        } catch {
            fail(error.localizedDescription)
        }
    }

    private func episodeFinished(_ meta: RLEpisodeMeta, _ dir: URL) {
        episodes.append(meta)
        pending.append(dir)
        stepsThisBatch += meta.steps
        if gate.isFull, phase == .playing, let id = jobID, !pending.isEmpty {
            let batch = pending
            pending = []
            phase = .updating
            updateStarted = Date()
            let json = (try? JSONEncoder().encode(RLUpdateRequest(episodes: batch))).flatMap { String(data: $0, encoding: .utf8) } ?? "{}"
            engine()?.control(id, command: "rl-update" + json) { [weak self] ok in
                if !ok { DispatchQueue.main.async { MainActor.assumeIsolated { self?.fail("The engine didn't take the episodes.") } } }
            }
        }
    }

    private func updated(_ s: RLUpdateStats) {
        updates.append(s)
        models.refresh()
        // the episodes are learned from: free the disk space (good moves keeps them, up to its memory)
        if let id = modelID, let e = models.entry(id), e.definition.rlMethod == .goodMoves {
            pruneRemembered(e)
        } else if let dir = session?.appendingPathComponent("episodes"),
           let used = try? FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil) {
            let keep = Set(pending.map(\.standardizedFileURL))
            for u in used where !keep.contains(u.standardizedFileURL) { try? FileManager.default.removeItem(at: u) }
        }
        collector?.setPolicyVersion(s.update)
        runtime?.loadWeights(s.weights)
    }

    /// You took over (or paused): hand control back to the model.
    func togglePause() {
        guard let rt = runtime else { return }
        rt.setPaused(!rt.isPaused, reason: rt.isPaused ? "" : "Paused")
    }

    var isPaused: Bool { runtime?.isPaused ?? false }

    private func showNote(_ s: String) {
        note = s
        noteTime = Date()
    }

    // MARK: HUD

    private func showHUD(target: CaptureTarget) {
        var options = runner.prefs.hud
        // a model that never touches the mouse doesn't need one on screen
        if let def = model?.definition, !def.actions.movesMouse, def.actions.pointerEvents.isEmpty { options.mouse = false }
        hud.show(mode: .rl, options: options, on: target.frame) { [weak self] in
            guard let self else { return }
            if let rt = self.runtime {
                self.hud.model.push(rt.output.snapshot)
                if let def = self.model?.definition {
                    self.hud.model.views = def.architecture.extraViews.map { v in HUDModel.ViewThumb(id: v.id, name: "\(v.number) \(v.name)", image: self.viewImages[v.id], ageMs: rt.currentStats.viewAgesMs[v.id]) }
                }
            }
            self.hud.model.rl = self.hudStats
        }
        timer?.invalidate()
        timer = Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated {
                guard let self, let rt = self.runtime else { return }
                self.decisionsPerSecond = rt.currentStats.fps
                if self.note != nil, Date().timeIntervalSince(self.noteTime) > 6 { self.note = nil }
            }
        }
    }

    var statusLine: String {
        switch phase {
        case .idle: return "Not training"
        case .loading: return "Loading the model"
        case .stopping: return "Saving"
        case .updating:
            let s = Int(Date().timeIntervalSince(updateStarted ?? Date()))
            return "Updating the model · \(s) s"
        case .playing:
            if runtime?.isPaused == true { return "Paused: you took over · \(settings.stored.pauseHotkey.display) hands back" }
            switch env.phase {
            case .searching: return "Looking for the game's data bar"
            case .readingInputs: return "Reading the game's inputs"
            case .waiting: return "Starting the next episode"
            case .holding: return "Waiting for the update"
            case .playing: return env.recording ? "Playing" : "Playing (not recorded)"
            }
        }
    }

    var hudStats: RLHUDStats {
        let best = bestEpisode
        return RLHUDStats(status: statusLine, update: model?.definition.reinforcement?.updates ?? updates.last?.update ?? 0,
                          episode: episodes.count + (env.phase == .playing ? 1 : 0), rate: decisionsPerSecond,
                          episodeReward: env.reward, timeLeft: env.timeLeft, average: recentAverage,
                          rewards: episodes.suffix(60).map(\.reward), best: best?.reward, bestEpisode: best?.index,
                          bestCheckpoint: model?.definition.reinforcement?.bestUpdate, note: note,
                          updating: phase == .updating, active: env.phase == .playing && phase == .playing)
    }

    // MARK: Engine

    private func engine() -> EngineServiceProtocol? {
        if connection == nil {
            let c = NSXPCConnection(serviceName: EngineXPC.serviceName)
            c.remoteObjectInterface = NSXPCInterface(with: EngineServiceProtocol.self)
            c.exportedInterface = NSXPCInterface(with: EngineClientProtocol.self)
            c.exportedObject = EngineEventReceiver { [weak self] e in DispatchQueue.main.async { MainActor.assumeIsolated { self?.handle(e) } } }
            c.setCodeSigningRequirement(EngineXPC.serviceRequirement)
            c.invalidationHandler = { [weak self] in DispatchQueue.main.async { MainActor.assumeIsolated { self?.engineLost() } } }
            c.interruptionHandler = { [weak self] in DispatchQueue.main.async { MainActor.assumeIsolated { self?.engineLost() } } }
            c.resume()
            connection = c
        }
        return connection?.remoteObjectProxyWithErrorHandler { [weak self] e in
            DispatchQueue.main.async { MainActor.assumeIsolated { self?.errorMessage = e.localizedDescription } }
        } as? EngineServiceProtocol
    }

    private func engineLost() {
        connection = nil
        if isActive { fail("The training engine stopped unexpectedly. The last saved checkpoint is kept.") }
    }

    private func handle(_ e: TrainingEvent) {
        switch e {
        case .rlReady(let weights, let update): Task { await beginPlaying(weights: weights, update: update) }
        case .rlUpdate(let s): updated(s)
        case .checkpoint: models.refresh()
        case .log(let s): logs.append(s); if logs.count > 200 { logs.removeFirst(logs.count - 200) }
        case .phase(let p, _) where p == .stopped || p == .finished: finish()
        case .failed(let m): fail(m)
        default: break
        }
    }

    // MARK: Helpers

    /// Counts the decisions in the current batch (thread-safe: used on the runtime's loop thread).
    final class Gate: @unchecked Sendable {
        private let lock = NSLock()
        private var steps = 0, threshold = 0, full = false
        func reset(threshold t: Int) { lock.lock(); steps = 0; threshold = t; full = false; lock.unlock() }
        /// Adds an episode's decisions; true once the batch is full.
        func add(_ n: Int) -> Bool { lock.lock(); defer { lock.unlock() }; steps += n; if threshold > 0, steps >= threshold { full = true }; return full }
        var isFull: Bool { lock.lock(); defer { lock.unlock() }; return full }
    }

    /// The model's input names: gives each new name a slot and saves the list with the model.
    final class InputRegistry: @unchecked Sendable {
        private let lock = NSLock()
        private let url: URL
        private var settings: ReinforcementSettings
        init(url: URL, settings: ReinforcementSettings) { self.url = url; self.settings = settings }
        func slots(for names: [String]) -> [Int?] {
            lock.lock(); defer { lock.unlock() }
            let before = settings.inputNames
            let out = settings.slots(for: names)
            if settings.inputNames != before, var def = try? ModelPackage.read(url) {
                var r = def.reinforcement ?? settings
                r.inputNames = settings.inputNames
                def.reinforcement = r
                try? ModelPackage.write(def, to: url)
            }
            return out
        }
    }
}

/// What the RL HUD shows.
struct RLHUDStats: Equatable {
    var status: String
    var update: Int
    var episode: Int
    var rate: Double
    var episodeReward: Double
    var timeLeft: Double?
    var average: Double?
    var rewards: [Double]
    var best: Double?
    var bestEpisode: Int?
    var bestCheckpoint: Int?
    var note: String?
    var updating: Bool
    var active: Bool
}
