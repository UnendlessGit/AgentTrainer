import AppKit
import ATCapture
import ATCore
import ATLanguage
import ATModel
import ATRuntime
import Foundation
import Observation
import ScreenCaptureKit

struct RunPreferences: Codable {
    var permissions = ActionPermissions()
    var temperature = 1.0
    var sensitivity = 1.0
    var mouseMode = MouseOutputMode.pointer
    var dryRun = false
    var focusGuard = true
    /// The correction shortcut saves what you did (plus the 10 s before it) as a recording.
    var saveCorrections = true
    /// Your input during a run (correcting or not) goes into the AI's action history as if it had
    /// done it, limited to what the AI may press. Only matters with `useActionHistory`.
    var correctionsAsHistory = true
    /// Off by default: with little training data, models fed their own past actions tend to repeat
    /// themselves (copycat). Pixel2Play feeds history; turn it on for large datasets.
    var useActionHistory = false
    /// Black out the bottom-left corner where Elkborn's replays draw their timecode strip, for
    /// models trained on Elkborn replays (those recordings have that corner blacked out).
    var maskElkbornCorner = false
    /// Models trained in a game: start the game's episodes by pressing its go key.
    var startGameEpisodes = true
    /// Models from RL Training with "good moves": ask for good moves (off = play as it would unasked).
    var asksForGoodMoves = true
    /// Exam: in a game with an AgentTrainer data bar, play this many episodes from their start, save
    /// their rewards and endings as an exam result, then stop (0 = off).
    var examEpisodes = 0
    var hud = HUDOptions()

    init() {}
    init(from d: Decoder) throws {
        let c = try d.container(keyedBy: CodingKeys.self)
        let x = RunPreferences()
        permissions = (try? c.decode(ActionPermissions.self, forKey: .permissions)) ?? x.permissions
        temperature = (try? c.decode(Double.self, forKey: .temperature)) ?? x.temperature
        sensitivity = (try? c.decode(Double.self, forKey: .sensitivity)) ?? x.sensitivity
        mouseMode = (try? c.decode(MouseOutputMode.self, forKey: .mouseMode)) ?? x.mouseMode
        dryRun = (try? c.decode(Bool.self, forKey: .dryRun)) ?? x.dryRun
        focusGuard = (try? c.decode(Bool.self, forKey: .focusGuard)) ?? x.focusGuard
        saveCorrections = (try? c.decode(Bool.self, forKey: .saveCorrections)) ?? x.saveCorrections
        correctionsAsHistory = (try? c.decode(Bool.self, forKey: .correctionsAsHistory)) ?? x.correctionsAsHistory
        useActionHistory = (try? c.decode(Bool.self, forKey: .useActionHistory)) ?? x.useActionHistory
        maskElkbornCorner = (try? c.decode(Bool.self, forKey: .maskElkbornCorner)) ?? x.maskElkbornCorner
        startGameEpisodes = (try? c.decode(Bool.self, forKey: .startGameEpisodes)) ?? x.startGameEpisodes
        asksForGoodMoves = (try? c.decode(Bool.self, forKey: .asksForGoodMoves)) ?? x.asksForGoodMoves
        examEpisodes = (try? c.decode(Int.self, forKey: .examEpisodes)) ?? x.examEpisodes
        hud = (try? c.decode(HUDOptions.self, forKey: .hud)) ?? x.hud
    }
}

@MainActor @Observable
final class RunController {
    private let settings: AppSettings
    private let models: ModelStore
    var selectedModelID: UUID?
    /// Where game exam results are saved (set by AppModel).
    var exams: ExamController?
    /// The game exam of this run (nil: no exam), and its model.
    private(set) var exam: ExamRecord?
    private var examModelURL: URL?
    /// The windows Record, Run and RL Training share (set by AppModel right after creation).
    var windows: WindowSelection!
    var targets: [CaptureTarget] { windows.targets }
    var thumbnails: [String: NSImage] { windows.thumbnails }
    var selectedTargetID: String? {
        get { windows.mainID }
        set { windows.mainID = newValue }
    }
    /// What each camera view last fed the model (view id → picture), for the HUD.
    var viewImages: [String: CGImage] = [:]
    var prefs: RunPreferences {
        didSet {
            if let d = try? JSONEncoder().encode(prefs) { UserDefaults.standard.set(d, forKey: "runPrefs") }
            // HUD and inside-view changes apply to a running model right away
            if isRunning, prefs.hud != oldValue.hud {
                hud.model.options = prefs.hud
                if prefs.hud.inside != oldValue.hud.inside, let url = runningModelURL {
                    let s = insightSettings(modelURL: url)
                    if s.mindMap != nil || !prefs.hud.inside.mindMap { hud.model.mindMap = s.mindMap }
                    if !prefs.hud.inside.enabled { hud.model.inside = nil }
                    runtime?.setInsight(prefs.hud.inside.enabled ? s : nil)
                }
            }
        }
    }
    /// The running model's package (for its mind map).
    private var runningModelURL: URL?

    /// The inside view's settings for the runtime, from the Run HUD options.
    func insightSettings(modelURL: URL) -> InsightSettings {
        let o = prefs.hud.inside
        var s = InsightSettings()
        s.heatmap = o.heatmap
        s.intents = o.intents
        s.memory = o.memory
        s.mindMap = o.mindMap ? MindMap.load(model: modelURL) : nil
        s.updatesPerSecond = o.rate.perSecond
        return s
    }
    var instruction = ""
    var appliedInstruction: String?
    var isRunning = false
    var isStarting = false
    var stats = RuntimeStats()
    var errorMessage: String?
    var loadedCheckpoint = ""
    var footerLine = ""
    var encoderStatus = ""
    let hud = HUDPanelController()
    private var runtime: AgentRuntime?
    /// AgentTrainer's own windows (never captured).
    var ownApps: [SCRunningApplication] { windows.ownApps }
    private var timer: Timer?
    private var corrections: CorrectionRecorder?
    /// The Record tab's "Save to" folder: where corrections are saved.
    var correctionDestination: (() -> URL)?
    /// Corrections saved during this run.
    var savedCorrections = 0
    /// Recording the AI (the record shortcut while it runs): since when, and recordings saved this run.
    private(set) var recordingSince: Date?
    var isRecording: Bool { recordingSince != nil }
    private(set) var savedRecordings = 0
    /// Trim presses during this run.
    private(set) var trimCount = 0
    /// The newest recording of the AI saved (shown in the Run tab).
    private(set) var lastRecording: URL?
    /// A recording being saved (and split) after it stopped.
    private(set) var savingRecording = false
    var isCorrecting: Bool { stats.correcting }
    private var encoder: InstructionEncoder?
    private var visionImage: CGImage?
    weak var library: LibraryStore?
    /// Why the AI can't start right now (another job plays in the window), if anything.
    var blockedReason: (() -> String?)?

    init(settings: AppSettings, models: ModelStore) {
        self.settings = settings
        self.models = models
        if let d = UserDefaults.standard.data(forKey: "runPrefs"), let p = try? JSONDecoder().decode(RunPreferences.self, from: d) { prefs = p } else { prefs = RunPreferences() }
        selectedModelID = models.models.first(where: { !$0.checkpoints.isEmpty })?.id
    }

    var selectedTarget: CaptureTarget? { targets.first { $0.id == selectedTargetID } }
    var selectedModel: ModelEntry? { models.entry(selectedModelID) }
    var isPaused: Bool { stats.paused }

    func refreshTargets() async {
        await windows.refresh()
        if let e = windows.errorMessage { errorMessage = e }
    }

    func toggle() async { if isRunning { stop() } else { await start() } }

    /// Starts the AI and records it from the first moment.
    func startRecordingRun() async {
        guard !isRunning else { toggleRecording(); return }
        pendingRecord = true
        await start()
        pendingRecord = false
    }

    func start() async {
        guard !isRunning, !isStarting else { return }
        if let why = blockedReason?() { errorMessage = why; return }
        guard let entry = selectedModel else { errorMessage = "Choose a trained model."; return }
        if targets.isEmpty { await refreshTargets() }
        guard let target = selectedTarget else { errorMessage = "Choose the window or display to control."; return }
        isStarting = true
        defer { isStarting = false }
        errorMessage = nil
        do {
            let url = entry.url, q = settings.stored.inferenceQuantized
            let (model, def, ckpt) = try await Task.detached(priority: .userInitiated) { try ModelLoader.load(url, quantized: q) }.value
            var o = runtimeOptions(target: target)
            o.humanInputAsHistory = prefs.correctionsAsHistory
            o.views = windows.feedViews(for: def)
            if prefs.hud.inside.enabled { o.insight = insightSettings(modelURL: entry.url) }
            let rt = try AgentRuntime(model: model, definition: def, target: target, options: o)
            // A model trained in a game reads the game's data bar: its inputs, and the bar blacked out.
            // An exam reads the bar for any model (episodes, rewards, endings).
            let examining = prefs.examEpisodes > 0
            exam = nil
            if def.reinforcement != nil || examining {
                let r = def.reinforcement
                let goKey = ElkbornProtocol.goKeyCode
                let c = RLCollector(directory: nil, frameSize: def.architecture.frameSize, slotCount: def.actions.slotCount,
                                    stepRateHz: def.architecture.stepRateHz, usesActionHistory: o.useActionHistory, goKeyCode: goKey,
                                    assignSlots: { names in names.map { r?.inputNames.firstIndex(of: $0) } },
                                    pressGo: { [weak rt] in rt?.tapKey(goKey) })
                c.frameHeight = def.architecture.frameHeight
                c.playsWithoutBar = true
                c.setAutoStart(prefs.startGameEpisodes || examining)
                if examining {
                    var s = ExamSettings()
                    s.episodes = prefs.examEpisodes
                    s.temperature = prefs.temperature
                    s.useActionHistory = o.useActionHistory
                    let name = target.info.title.flatMap { $0.isEmpty ? nil : $0 } ?? target.info.appName ?? "Game"
                    exam = ExamRecord(modelID: def.id, modelName: def.name, checkpoint: ckpt,
                                      checkpointStep: ModelPackage.checkpointState(entry.url, name: ckpt)?.step, kind: .game(name: name), settings: s)
                    examModelURL = entry.url
                    c.onEpisodeResult = { [weak self] res in
                        DispatchQueue.main.async { MainActor.assumeIsolated { self?.examEpisode(res) } }
                    }
                }
                rt.rl = c
            }
            rt.onVision = { [weak self] img in DispatchQueue.main.async { MainActor.assumeIsolated { self?.visionImage = img } } }
            hud.model.plan = nil
            rt.onPlan = { [weak self] p in DispatchQueue.main.async { MainActor.assumeIsolated { self?.hud.model.plan = p } } }
            viewImages = [:]
            rt.onViews = { [weak self] imgs in DispatchQueue.main.async { MainActor.assumeIsolated { self?.viewImages = imgs } } }
            runningModelURL = entry.url
            rt.onInsight = { [weak self] f in
                DispatchQueue.main.async { MainActor.assumeIsolated {
                    guard let self, self.prefs.hud.inside.enabled else { return }
                    var st = self.hud.model.inside ?? InsideState()
                    st.absorb(f)
                    self.hud.model.inside = st
                } }
            }
            rt.onStop = { [weak self] reason in MainActor.assumeIsolated { if let reason { self?.errorMessage = reason }; self?.stop() } }
            if def.usesInstructions || def.architecture.usesDecoderMemory { prepareEncoder() }
            rt.encoder = encoder
            if def.usesInstructions {
                rt.setInstruction(embedding(for: instruction), text: instruction.isEmpty ? nil : instruction)
                appliedInstruction = instruction.isEmpty ? nil : instruction
            }
            try await rt.start(excluding: ownApps)
            runtime = rt
            loadedCheckpoint = ckpt
            isRunning = true
            savedCorrections = 0; savedRecordings = 0; trimCount = 0
            if prefs.saveCorrections || pendingRecord { await startCorrections(target: target, model: def) }
            if pendingRecord { pendingRecord = false; _ = beginRecording() }
            hud.model.mindMap = prefs.hud.inside.mindMap ? MindMap.load(model: entry.url) : nil
            hud.model.stepRate = def.architecture.stepRateHz
            hud.show(mode: .run, options: prefs.hud, on: target.frame) { [weak self] in
                guard let self, let rt = self.runtime else { return }
                self.hud.model.push(rt.output.snapshot)
                self.hud.model.vision = self.visionImage
                self.hud.model.views = def.architecture.extraViews.map { v in HUDModel.ViewThumb(id: v.id, name: "\(v.number) \(v.name)", image: self.viewImages[v.id], ageMs: rt.currentStats.viewAgesMs[v.id]) }
                let a = def.architecture
                self.hud.model.visionCaption = "\(a.frameWidth)×\(a.frameHeight) \(a.grayscale ? "gray" : "RGB")"
                self.hud.model.paused = rt.isPaused
                self.hud.model.correcting = rt.isCorrecting
                self.hud.model.recordingSince = self.recordingSince
                self.hud.model.instruction = self.appliedInstruction
                if rt.isCorrecting {
                    self.hud.model.statusLine = "You're in control · \(self.settings.stored.correctionHotkey.display) hands back"
                } else {
                    self.hud.model.statusLine = String(format: "%.1f / %d decisions/s · %.0f ms", self.stats.fps, a.stepRateHz, self.stats.endToEndMs)
                }
            }
            timer = Timer.scheduledTimer(withTimeInterval: 0.25, repeats: true) { [weak self] _ in
                MainActor.assumeIsolated {
                    guard let self, let rt = self.runtime else { return }
                    self.stats = rt.currentStats
                    self.footerLine = rt.isCorrecting ? "You're correcting the AI" : rt.isPaused ? "AI paused" : String(format: "AI running · %.0f fps", self.stats.fps)
                }
            }
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    /// A game exam episode finished: add it, and save and stop once all are played.
    private func examEpisode(_ r: RLCollector.EpisodeResult) {
        guard var e = exam, isRunning else { return }
        e.episodes.append(ExamEpisode(score: r.reward, failures: r.endReason == .failure ? 1 : 0, steps: r.steps, seconds: r.seconds,
                                      endReason: r.endReason.label.isEmpty ? nil : r.endReason.label))
        e.msPerStep = stats.modelMs
        exam = e
        if e.episodes.count >= e.settings.episodes { stop() }
    }

    /// Saves the game exam (if any episode finished), noting when it was stopped early.
    private func finishExam() {
        guard var e = exam, let url = examModelURL else { return }
        exam = nil
        guard !e.episodes.isEmpty else { return }
        if e.episodes.count < e.settings.episodes { e.note = "Stopped after \(e.episodes.count) of \(e.settings.episodes) episodes" }
        exams?.save(e, model: url)
    }

    func stop() {
        guard isRunning else { return }
        finishExam()
        runtime?.stop()
        runtime?.waitUntilStopped()
        timer?.invalidate()
        hud.hide()
        isRunning = false
        runtime = nil
        stats = RuntimeStats()
        if recordingSince != nil { savingRecording = true }
        recordingSince = nil
        if let c = corrections {
            corrections = nil
            c.end()   // a correction still going when the AI stops is kept
            c.endRecording()   // and so is a recording of the AI
            Task.detached { await c.stop() }
        }
    }

    // MARK: Recording the AI

    /// Start pressed with the record shortcut before the AI was running: record from the start.
    private var pendingRecord = false

    /// Starts or stops recording the AI as it plays: saved as an ordinary recording (in the Record
    /// tab's "Save to" folder) whose actions are the AI's, ready for training.
    func toggleRecording() {
        guard isRunning else { return }
        if isRecording { endRecording() } else { Task { await startRecording() } }
    }

    private func startRecording() async {
        guard isRunning, !isRecording else { return }
        if corrections == nil, let target = selectedTarget, let def = selectedModel?.definition {
            await startCorrections(target: target, model: def)
        }
        if !beginRecording() { hud.flash("Couldn't start recording") }
    }

    private func beginRecording() -> Bool {
        guard let c = corrections, c.beginRecording() else { return false }
        recordingSince = Date()
        hud.flash("Recording the AI · \(settings.stored.recordAIHotkey.display) stops and saves")
        return true
    }

    private func endRecording() {
        guard let c = corrections, recordingSince != nil else { return }
        recordingSince = nil
        savingRecording = true
        c.endRecording()
        hud.flash("Saving the recording…")
    }

    /// Trim while the AI runs: leaves the seconds around now out of training in the recording of the
    /// AI. Corrections are never trimmed.
    func trim() {
        guard isRunning else { return }
        let w = settings.stored.trimWindow
        guard let c = corrections, isRecording else {
            hud.flash("Not recording: press \(settings.stored.recordAIHotkey.display) to record the AI, then trim")
            return
        }
        c.trim(window: w)
        trimCount += 1
        hud.flashTrim("Trimmed \(w.description)", count: trimCount)
    }

    /// Runtime options from the Run tab's settings (what the AI may do, safety, capture).
    func runtimeOptions(target: CaptureTarget) -> RuntimeOptions {
        var o = RuntimeOptions()
        o.permissions = prefs.permissions
        o.temperature = Float(prefs.temperature)
        o.mouseSensitivity = prefs.sensitivity
        o.mouseMode = prefs.mouseMode
        o.dryRun = prefs.dryRun
        o.focusGuard = prefs.focusGuard
        o.useActionHistory = prefs.useActionHistory
        o.asksForGoodMoves = prefs.asksForGoodMoves
        o.pauseOnHumanInput = settings.stored.pauseOnHumanInput
        o.captureMaxHeight = settings.stored.captureMaxHeight
        o.keepGPUWarm = settings.stored.keepGPUWarm
        if prefs.maskElkbornCorner { o.masks = [ElkbornCorner.mask(window: target.frame)] }
        o.hotkeys = settings.stored.appHotkeys.map { ($0.ignoreCode, $0.cgFlags) }
        return o
    }

    func togglePause() {
        guard let rt = runtime else { return }
        if rt.isCorrecting { toggleCorrection(); return }
        rt.setPaused(!rt.isPaused, reason: rt.isPaused ? "" : "Paused")
        stats = rt.currentStats
    }

    /// First press: the AI freezes and lets go of every key, and only you play. Second press: the AI
    /// carries on from where you left it, and what you did (with the 10 s before it) is saved.
    func toggleCorrection() {
        guard let rt = runtime else { return }
        if rt.isCorrecting {
            rt.setCorrecting(false)
            corrections?.end()
        } else {
            rt.setCorrecting(true)
            ActionExecutor().releaseAll()
            corrections?.begin()
        }
        stats = rt.currentStats
    }

    /// Stops immediately and releases every key and button.
    func emergencyStop() {
        stop()
        ActionExecutor().releaseAll()
    }

    // MARK: Instructions

    func prepareEncoder() {
        if encoder == nil { encoder = LanguageModels.instructionEncoder(pretrainedRoot: settings.paths.pretrainedRoot) }
        encoderStatus = encoder == nil ? "Download the instruction model (EmbeddingGemma) in Settings → Downloads to use instructions." : ""
    }

    func embedding(for text: String) -> [Float]? {
        let t = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !t.isEmpty else { return nil }
        prepareEncoder()
        return try? encoder?.embed([t]).first
    }

    func applyInstruction() {
        guard let rt = runtime else { return }
        rt.setInstruction(embedding(for: instruction), text: instruction.isEmpty ? nil : instruction)
        appliedInstruction = instruction.isEmpty ? nil : instruction
    }

    // MARK: Corrections (DAgger-style)

    /// Keeps the last seconds of the run on disk so each correction can be saved with the moments
    /// that led to it: those are kept as context for training (the AI's part), and your part is what it learns.
    private func startCorrections(target: CaptureTarget, model: ModelDefinition) async {
        let st = settings.stored
        let folder = correctionDestination?() ?? library?.fs.root ?? settings.paths.libraryRoot
        let scratch = settings.paths.cacheRoot.appendingPathComponent("correction-buffer", isDirectory: true)
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        var cfg = CorrectionRecorder.Config(target: target,
                                            // the pointer as the model sees it in Run, so corrections train on the same picture
                                            settings: CaptureSettings.fitting(target, maxHeight: st.captureMaxHeight, fps: st.captureFPS, showsCursor: model.capturesCursor),
                                            destination: folder, scratch: scratch,
                                            appVersion: Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "dev",
                                            modelName: model.name)
        cfg.input = st.input
        cfg.input.onlyWhenTargetFocused = false
        cfg.videoQuality = st.videoQuality
        cfg.task = appliedInstruction ?? ""
        cfg.ignoredHotkeys = st.appHotkeys.map { (code: $0.ignoreCode, modifiers: $0.cgFlags) }
        do {
            let c = try CorrectionRecorder(config: cfg)
            c.onSaved = { [weak self] url in
                DispatchQueue.main.async { MainActor.assumeIsolated {
                    guard let self else { return }
                    self.savedCorrections += 1
                    self.library?.refresh()
                    self.hud.flash("Correction saved · \(url.deletingPathExtension().lastPathComponent)")
                } }
            }
            c.onRecordingSaved = { [weak self] url in
                DispatchQueue.main.async { MainActor.assumeIsolated {
                    guard let self else { return }
                    self.savedRecordings += 1
                    self.lastRecording = url
                    self.library?.refresh()
                    let split = self.settings.stored.split
                    let seconds = (try? RecordingIO.readMeta(url).duration) ?? 0
                    if split.enabled, split.parts(forSeconds: seconds) > 1 {
                        self.hud.flash("Recording saved · splitting into \(split.parts(forSeconds: seconds)) parts")
                        self.library?.split(url, options: split) { [weak self] parts in
                            self?.savingRecording = false
                            if let p = parts?.first { self?.lastRecording = p }
                        }
                    } else {
                        self.savingRecording = false
                        self.hud.flash("Recording saved · \(url.deletingPathExtension().lastPathComponent)")
                    }
                } }
            }
            c.onError = { [weak self] msg in
                DispatchQueue.main.async { MainActor.assumeIsolated { self?.savingRecording = false; self?.hud.flash(msg) } }
            }
            try await c.start(excluding: ownApps)
            corrections = c
        } catch { errorMessage = "Couldn't keep corrections: \(error.localizedDescription)" }
    }

    // MARK: Mouse injection test

    /// Brings the target to the front and moves the mouse in a small square so you can see
    /// whether the game reacts to synthetic input. Only runs when you press the button.
    func mouseTest() async {
        guard let t = selectedTarget else { return }
        if let pid = t.processID { NSRunningApplication(processIdentifier: pid)?.activate() }
        try? await Task.sleep(for: .seconds(1))
        let ex = ActionExecutor()
        ex.mouseMode = prefs.mouseMode
        var perms = ActionPermissions(); perms.keyboard = false; perms.mouseButtons = false; perms.scroll = false
        for (dx, dy) in [(12.0, 0.0), (0, 12), (-12, 0), (0, -12)] {
            for _ in 0 ..< 15 {
                var a = TimestepAction(); a.dx = dx; a.dy = dy
                ex.apply(a, absolute: false, area: t.frame, permissions: perms)
                try? await Task.sleep(for: .milliseconds(33))
            }
        }
        ex.releaseAll()
    }
}
