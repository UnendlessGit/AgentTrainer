import ATCore
import ATRuntime
import Foundation
import Observation

/// Builds and keeps models' mind maps (see `MindMap`), one build at a time, in the background.
@MainActor @Observable
final class MindMapController {
    private let settings: AppSettings
    private let models: ModelStore
    private let training: TrainingController

    /// The model being mapped now, how far along, and what it's doing.
    private(set) var building: UUID?
    private(set) var progress = 0.0
    private(set) var status = ""
    var errorMessage: String?
    private var maps: [UUID: MindMap] = [:]
    private var loaded: Set<UUID> = []
    private var task: Task<Void, Never>?
    private let cancelFlag = CancelFlag()

    init(settings: AppSettings, models: ModelStore, training: TrainingController) {
        self.settings = settings; self.models = models; self.training = training
    }

    /// The model's mind map, if it has one.
    func map(for entry: ModelEntry) -> MindMap? {
        if !loaded.contains(entry.id) {
            loaded.insert(entry.id)
            maps[entry.id] = MindMap.load(model: entry.url)
        }
        return maps[entry.id]
    }

    /// Whether the model trained since its map was built (its points no longer match its thinking).
    func isStale(_ entry: ModelEntry) -> Bool {
        guard let m = map(for: entry) else { return false }
        let name = entry.definition.activeCheckpoint ?? entry.checkpoints.last ?? m.checkpoint
        if name != m.checkpoint { return true }
        let weights = entry.url.appendingPathComponent(ModelPackage.checkpoints).appendingPathComponent(name).appendingPathComponent(ModelPackage.weights)
        let modified = (try? FileManager.default.attributesOfItem(atPath: weights.path)[.modificationDate]) as? Date
        if let a = modified, let b = m.weightsModified { return a.timeIntervalSince(b) > 1 }
        return false
    }

    /// Recordings the model learns from (its training folders).
    func recordings(for entry: ModelEntry) -> [URL] { training.recordings(for: entry.definition).map(\.url) }

    func build(_ entry: ModelEntry) {
        guard building == nil else { return }
        let recs = recordings(for: entry)
        guard !recs.isEmpty else { errorMessage = "Add training folders to \(entry.definition.name) first (Models › Data): the mind map is made from its recordings."; return }
        guard !entry.checkpoints.isEmpty else { errorMessage = "Train \(entry.definition.name) first: the mind map shows how a trained model thinks."; return }
        guard !entry.definition.architecture.usesPlans else { errorMessage = "The mind map works with Classic hands for now."; return }
        building = entry.id
        progress = 0
        status = "Starting"
        errorMessage = nil
        cancelFlag.set(false)
        let url = entry.url, cache = settings.paths.cacheRoot, id = entry.id, flag = cancelFlag
        task = Task {
            do {
                let map = try await Task.detached(priority: .userInitiated) {
                    let m = try MindMapBuilder.build(modelURL: url, recordings: recs, cacheRoot: cache, cancelled: { flag.value }) { p in
                        Task { @MainActor [weak self] in self?.progress = p.fraction; self?.status = p.status }
                    }
                    try m.save(model: url)
                    return m
                }.value
                maps[id] = map
                loaded.insert(id)
            } catch is CancellationError {
                status = "Stopped"
            } catch {
                errorMessage = error.localizedDescription
            }
            building = nil
        }
    }

    func cancel() { cancelFlag.set(true) }
}

/// A flag the background build checks.
final class CancelFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var v = false
    var value: Bool { lock.lock(); defer { lock.unlock() }; return v }
    func set(_ x: Bool) { lock.lock(); v = x; lock.unlock() }
}
