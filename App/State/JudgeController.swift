import ATCore
import ATModel
import ATRuntime
import Foundation
import Observation

/// Trains and keeps models' Judges (see `JudgeTrainer`), one at a time, in the background.
@MainActor @Observable
final class JudgeController {
    private let settings: AppSettings
    private let models: ModelStore
    private let library: LibraryStore

    /// The model whose Judge is training now, how far along, and what it's doing.
    private(set) var training: UUID?
    private(set) var progress = 0.0
    private(set) var status = ""
    var errorMessage: String?
    private var infos: [UUID: JudgeInfo] = [:]
    private var loaded: Set<UUID> = []
    private let cancelFlag = CancelFlag()
    /// What the Judge would learn from, per model (worked out in the background).
    private(set) var summaries: [UUID: Summary] = [:]

    struct Summary: Equatable {
        var recordings = 0
        var marked = 0
        var good = 0.0
        var bad = 0.0
        var seconds = 0.0
    }

    init(settings: AppSettings, models: ModelStore, library: LibraryStore) {
        self.settings = settings; self.models = models; self.library = library
    }

    /// The model's trained Judge, if it has one.
    func info(for entry: ModelEntry) -> JudgeInfo? {
        if !loaded.contains(entry.id) {
            loaded.insert(entry.id)
            infos[entry.id] = JudgeInfo.load(model: entry.url)
        }
        return infos[entry.id]
    }

    /// Library folders the Judge learns from (its own choice, else the model's training folders).
    func folders(for def: ModelDefinition) -> [String] { def.judge?.folders ?? def.dataFolders ?? [] }

    func recordings(for def: ModelDefinition) -> [URL] {
        let fm = FileManager.default
        return Set(folders(for: def)).sorted().flatMap { key -> [URL] in
            let url = library.folderURL(key)
            return fm.fileExists(atPath: url.path) ? library.fs.recordings(in: url, recursive: false).map(\.url) : []
        }
    }

    /// Counts the marked recordings and seconds the Judge would learn from.
    func refreshSummary(_ entry: ModelEntry, definition: ModelDefinition? = nil) {
        let urls = recordings(for: definition ?? entry.definition), id = entry.id
        Task {
            let s = await Task.detached(priority: .utility) { () -> Summary in
                var s = Summary()
                s.recordings = urls.count
                for u in urls {
                    let a = RecordingIO.readAnnotations(u)
                    guard !a.feedback.isEmpty else { continue }
                    s.marked += 1
                    let t = a.feedbackSeconds
                    s.good += t.good; s.bad += t.bad
                    s.seconds += (try? RecordingIO.readMeta(u).duration) ?? 0
                }
                return s
            }.value
            summaries[id] = s
        }
    }

    func train(_ entry: ModelEntry) {
        guard training == nil else { return }
        guard !entry.checkpoints.isEmpty else { errorMessage = "Train \(entry.definition.name) first: the Judge looks at the game through the model's own trained eye."; return }
        let recs = recordings(for: entry.definition)
        guard !recs.isEmpty else { errorMessage = "Choose the folders the Judge learns from first."; return }
        training = entry.id
        progress = 0
        status = "Starting"
        errorMessage = nil
        cancelFlag.set(false)
        let url = entry.url, cache = settings.paths.cacheRoot, id = entry.id, flag = cancelFlag
        let actions = entry.definition.judge?.seesActions ?? false
        Task {
            do {
                let info = try await Task.detached(priority: .userInitiated) {
                    try JudgeTrainer.train(modelURL: url, recordings: recs, cacheRoot: cache, seesActions: actions, cancelled: { flag.value }) { p in
                        Task { @MainActor [weak self] in self?.progress = p.fraction; self?.status = p.status }
                    }
                }.value
                infos[id] = info
                loaded.insert(id)
                status = "Done"
            } catch is CancellationError {
                status = "Stopped"
            } catch {
                errorMessage = error.localizedDescription
            }
            training = nil
        }
    }

    func cancel() { cancelFlag.set(true) }

    // MARK: Checking a recording

    /// The Judge's verdict over a recording (Library), at its own rate.
    struct Curve: Equatable {
        var rate: Double
        var scores: [Float]
        var model: String
    }

    private(set) var curves: [URL: Curve] = [:]
    private(set) var checking: URL?

    func check(_ recording: URL, with entry: ModelEntry) {
        guard checking == nil else { return }
        checking = recording
        errorMessage = nil
        let url = entry.url, cache = settings.paths.cacheRoot, name = entry.definition.name
        Task {
            do {
                let c = try await Task.detached(priority: .userInitiated) { try JudgeReview.scores(modelURL: url, recording: recording, cacheRoot: cache) }.value
                curves[recording] = Curve(rate: c.rate, scores: c.scores, model: name)
            } catch {
                errorMessage = error.localizedDescription
            }
            checking = nil
        }
    }

    func clearCurve(_ recording: URL) { curves[recording] = nil }
}
