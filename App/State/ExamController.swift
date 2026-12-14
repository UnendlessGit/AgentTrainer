import ATCapture
import ATCore
import ATLanguage
import ATRuntime
import ATTraining
import Foundation

/// Exams: closed-loop scores in the Test Arena and in data-bar games, offline scores on held-out
/// Library recordings. Results live in each model's `exams.jsonl` and make up the leaderboards.
/// Library recordings are only ever read here.
@MainActor @Observable
final class ExamController {
    let settings: AppSettings
    let models: ModelStore
    let library: LibraryStore

    /// The exam being run (model and a short description), nil when idle.
    private(set) var running: (modelID: UUID, title: String)?
    private(set) var progress: String?
    var errorMessage: String?
    /// The newest result, to show right away.
    private(set) var lastResult: ExamRecord?
    /// Bumped whenever results are added or removed (views re-read the logs).
    private(set) var revision = 0

    // Choices in the Exams section (kept while the app runs).
    var arenaMode = ArenaGame.Mode.chase
    var arenaSettings = ExamSettings()
    var recordingSettings = ExamSettings()
    /// Folders for the recordings exam by model (nil: the model's own training folders).
    var recordingFolders: [UUID: [String]] = [:]
    /// Checkpoint to examine by model (nil: the one Run uses).
    var checkpoint: [UUID: String] = [:]

    private let cancelFlag = CancelFlag()
    private var task: Task<Void, Never>?

    init(settings: AppSettings, models: ModelStore, library: LibraryStore) {
        self.settings = settings; self.models = models; self.library = library
    }

    var isRunning: Bool { running != nil }

    // MARK: Results

    func records(for entry: ModelEntry) -> [ExamRecord] {
        _ = revision
        return ExamLog.read(model: entry.url).sorted { $0.date > $1.date }
    }

    /// Every model's results of one kind, best first (a leaderboard).
    func leaderboard(_ key: String) -> [(entry: ModelEntry, record: ExamRecord)] {
        _ = revision
        return models.models.flatMap { e in ExamLog.read(model: e.url).filter { $0.kind.key == key }.map { (e, $0) } }
            .sorted { ($0.record.headline ?? -.infinity) > ($1.record.headline ?? -.infinity) }
    }

    func save(_ r: ExamRecord, model url: URL) {
        do { try ExamLog.append(r, model: url); lastResult = r; revision += 1 } catch { errorMessage = "Couldn't save the result: \(error.localizedDescription)" }
    }

    func delete(_ r: ExamRecord, model url: URL) {
        try? ExamLog.remove(r.id, model: url)
        if lastResult?.id == r.id { lastResult = nil }
        revision += 1
    }

    // MARK: Folders

    /// Library folders (relative keys) the recordings exam uses for a model.
    func folders(for entry: ModelEntry) -> [String] {
        recordingFolders[entry.id] ?? (entry.definition.dataFolders ?? [])
    }

    func recordingURLs(_ key: String) -> [URL] {
        let url = library.folderURL(key)
        return FileManager.default.fileExists(atPath: url.path) ? library.fs.recordings(in: url, recursive: false).map(\.url) : []
    }

    /// The held-out recordings scored for each chosen folder (see `TrainingSplit.examRecordings`).
    func heldOut(for entry: ModelEntry, folders: [String]) -> [(folder: String, all: [URL], scored: [URL], trained: Bool)] {
        let def = entry.definition
        let modelRecs = def.dataFolders.map { Set($0).sorted().flatMap(recordingURLs) }
        return folders.map { f in
            let all = recordingURLs(f)
            let trained = def.dataFolders?.contains(f) == true
            let scored = TrainingSplit.examRecordings(folder: all, modelFolders: trained ? modelRecs : nil,
                                                      fraction: def.training.validationFraction, seed: def.training.seed)
            return (f, all, scored, trained)
        }
    }

    // MARK: Running

    func cancel() { cancelFlag.set(true); progress = "Stopping after this episode…" }

    func runArena(_ entry: ModelEntry) {
        guard running == nil else { return }
        let mode = arenaMode, s = arenaSettings, url = entry.url, ck = checkpoint[entry.id], root = settings.paths.pretrainedRoot
        start(entry, title: "\(mode.title) · \(s.episodes) × \(Int(s.seconds)) s") { [weak self] flag in
            let enc = LanguageModels.instructionEncoder(pretrainedRoot: root)
            return try ArenaExam.run(modelURL: url, checkpoint: ck, mode: mode, settings: s, encoder: enc, progress: { done, all in
                Task { @MainActor in self?.progress = "Episode \(done) of \(all)" }
            }, cancelled: { flag.value })
        }
    }

    func runRecordings(_ entry: ModelEntry) {
        guard running == nil else { return }
        let chosen = folders(for: entry)
        let parts = heldOut(for: entry, folders: chosen)
        let scored = parts.flatMap(\.scored), all = parts.flatMap(\.all)
        guard !scored.isEmpty else {
            errorMessage = chosen.isEmpty ? "Choose one or more Library folders to score." : "Those folders have too few recordings to hold any out."
            return
        }
        let s = recordingSettings, url = entry.url, ck = checkpoint[entry.id], p = settings.paths
        start(entry, title: "\(scored.count) held-out recordings") { [weak self] _ in
            try RecordingExam.run(modelURL: url, checkpoint: ck, folders: chosen, heldOut: scored, frequencyRecordings: all, settings: s,
                                  cacheRoot: p.cacheRoot, encoderFactory: { LanguageModels.instructionEncoder(pretrainedRoot: p.pretrainedRoot) },
                                  log: { m in Task { @MainActor in self?.progress = m } })
        }
    }

    private func start(_ entry: ModelEntry, title: String, work: @escaping @Sendable (CancelFlag) throws -> ExamRecord) {
        errorMessage = nil
        progress = "Loading the model"
        running = (entry.id, title)
        cancelFlag.set(false)
        let flag = cancelFlag, url = entry.url
        task = Task {
            let result: Result<ExamRecord, Error> = await Task.detached(priority: .userInitiated) {
                do { return .success(try work(flag)) } catch { return .failure(error) }
            }.value
            switch result {
            case .success(let r): save(r, model: url)
            case .failure(let e): if !(e is CancellationError) { errorMessage = e.localizedDescription }
            }
            running = nil
            progress = nil
        }
    }
}
