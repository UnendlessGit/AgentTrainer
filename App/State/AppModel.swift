import ATCore
import ATModel
import ATRuntime
import Foundation
import Observation

enum AppTab: String, CaseIterable, Identifiable {
    case recordings, library, models, training, run, arena, settings
    var id: String { rawValue }
    var title: String {
        switch self {
        case .recordings: "Record"
        case .library: "Library"
        case .models: "Models"
        case .training: "Training"
        case .run: "Run"
        case .arena: "Test Arena"
        case .settings: "Settings"
        }
    }
    var symbol: String {
        switch self {
        case .recordings: "record.circle"
        case .library: "film.stack"
        case .models: "brain"
        case .training: "chart.line.uptrend.xyaxis"
        case .run: "play.circle"
        case .arena: "gamecontroller"
        case .settings: "gearshape"
        }
    }
}

/// Root state shared by every tab.
@MainActor @Observable
final class AppModel {
    static let shared = AppModel()
    let settings: AppSettings
    let library: LibraryStore
    let models: ModelStore
    let recorder: RecorderController
    let training: TrainingController
    let runner: RunController
    let reinforce: ReinforceController
    let replay: ReplayController
    let downloads: DownloadCenter
    let hub: HubDownloads
    let labels: LabelController
    /// The main window and numbered extra windows, shared by Record, Run and RL Training.
    let windows = WindowSelection()
    /// Models' mind maps (inside view).
    let mindMaps: MindMapController
    /// Exams and leaderboards.
    let exams: ExamController
    var tab: AppTab = .recordings
    var selectedModelID: UUID?
    /// Training tab: Behaviour Training (from recordings) or RL Training (from a game's rewards).
    var trainingMode = TrainingMode.behaviour
    /// Opens the model editor on this section next time it appears (e.g. Training → Choose folders).
    /// The section open in Models (kept when switching models, set by links from other tabs).
    var modelSection = ModelSection.general
    /// The section open in Settings.
    var settingsSection = SettingsSection.shortcuts
    /// Recordings the Auto Label sheet is open for (nil = closed).
    var autoLabelTarget: AutoLabelTarget?
    /// Library tab state kept here so it survives switching tabs.
    var libraryUI = LibraryUIState()

    init() {
        let s = AppSettings()
        settings = s
        try? s.paths.ensureExists()
        PolicyModel.pretrainedRoot = s.paths.pretrainedRoot
        ReplayInspector.cacheRoot = s.paths.cacheRoot
        library = LibraryStore(root: s.paths.libraryRoot)
        models = ModelStore(root: s.paths.modelsRoot)
        downloads = DownloadCenter(paths: s.paths)
        hub = HubDownloads(pretrainedRoot: s.paths.pretrainedRoot)
        labels = LabelController(settings: s)
        recorder = RecorderController(settings: s, library: library)
        training = TrainingController(settings: s, models: models, library: library)
        runner = RunController(settings: s, models: models)
        mindMaps = MindMapController(settings: s, models: models, training: training)
        exams = ExamController(settings: s, models: models, library: library)
        reinforce = ReinforceController(settings: s, models: models, runner: runner)
        recorder.windows = windows
        runner.windows = windows
        runner.exams = exams
        // Arena exams start out playing the way Run does.
        exams.arenaSettings.useActionHistory = runner.prefs.useActionHistory
        runner.blockedReason = { [weak reinforce] in
            reinforce?.isActive == true ? "RL Training is using this window. Stop it first (Training tab)." : nil
        }
        replay = ReplayController(settings: s, runner: runner)
        selectedModelID = models.models.first?.id
        runner.library = library
        library.stripOldMarks()
        runner.correctionDestination = { [weak recorder, weak library] in recorder?.destination ?? library?.fs.root ?? s.paths.libraryRoot }
        labels.onFinished = { [weak library] in library?.refresh() }
        labels.libraryRoot = { [weak library] in library?.fs.root ?? s.paths.libraryRoot }
        registerHotkeys()
    }

    func registerHotkeys() {
        // Snapshot and self-test copies of the app must never react to the user's shortcuts.
        if CommandLine.arguments.contains(where: { $0 == "--ui-snapshot" || $0.hasPrefix("--selftest") }) { return }
        let st = settings.stored
        HotkeyCenter.shared.register(1, st.recordHotkey) { [weak self] in Task { await self?.recorder.toggle() } }
        HotkeyCenter.shared.register(5, st.cancelRecordingHotkey) { [weak self] in Task { await self?.recorder.cancel() } }
        HotkeyCenter.shared.register(2, st.runHotkey) { [weak self] in Task { await self?.runner.toggle() } }
        HotkeyCenter.shared.register(3, st.pauseHotkey) { [weak self] in
            guard let self else { return }
            if self.reinforce.isActive { self.reinforce.togglePause() } else { self.runner.togglePause() }
        }
        HotkeyCenter.shared.register(4, st.emergencyHotkey) { [weak self] in self?.runner.emergencyStop(); self?.replay.stop() }
        HotkeyCenter.shared.register(6, st.replayHotkey) { [weak self] in self?.replay.toggle() }
        HotkeyCenter.shared.register(7, st.correctionHotkey) { [weak self] in self?.runner.toggleCorrection() }
        HotkeyCenter.shared.register(8, st.rlHotkey) { [weak self] in
            guard let self else { return }
            Task { await self.reinforce.toggle(model: self.models.entry(self.selectedModelID) ?? self.models.models.first) }
        }
        HotkeyCenter.shared.register(9, st.trimHotkey) { [weak self] in self?.trim() }
        HotkeyCenter.shared.register(11, st.recordAIHotkey) { [weak self] in self?.runner.toggleRecording() }
    }

    /// Trim: leaves the seconds around now out of training in whatever is being recorded (you in
    /// Record, or the AI in Run).
    func trim() {
        if recorder.phase == .recording { recorder.trim() } else if runner.isRunning { runner.trim() }
    }

    func applyStorageRoots() {
        let p = settings.paths
        try? p.ensureExists()
        PolicyModel.pretrainedRoot = p.pretrainedRoot
        ReplayInspector.cacheRoot = p.cacheRoot
        library.setRoot(p.libraryRoot)
        library.stripOldMarks()
        models.setRoot(p.modelsRoot)
        recorder.destination = p.libraryRoot
    }
}

/// Training tab modes: Behaviour Training learns from recordings, RL Training from a game's rewards.
enum TrainingMode: String, CaseIterable {
    case behaviour, rl
    var title: String { self == .behaviour ? "Behaviour Training" : "RL Training" }
}

/// The recordings the Auto Label sheet works on.
extension AppModel {
    /// Shows a recording in the Library tab at a moment (closing the Auto Label sheet).
    func show(recording url: URL, at time: Double) {
        autoLabelTarget = nil
        tab = .library
        libraryUI.search = ""
        libraryUI.selection = [url]
        libraryUI.anchor = url
        libraryUI.expanded.formUnion(library.ancestors(of: url))
        libraryUI.seek = SeekRequest(url: url, time: time)
    }
}

struct AutoLabelTarget: Identifiable, Equatable {
    let id = UUID()
    var recordings: [URL]
    /// Set when a whole folder is being labelled: its notes are the ones shown.
    var folder: URL? = nil
}

/// What the Library tab is showing: kept on the app model so leaving the tab and coming back restores it.
struct LibraryUIState {
    var selection = Set<URL>()
    var anchor: URL?
    var expanded = Set<URL>()
    var search = ""
    /// A moment to jump to in the selected recording (from Auto Label's review list).
    var seek: SeekRequest?
}

struct SeekRequest: Equatable {
    let url: URL
    let time: Double
    let id = UUID()
}
