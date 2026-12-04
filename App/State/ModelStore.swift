import ATCore
import Foundation
import Observation

struct ModelEntry: Identifiable, Hashable {
    var id: UUID { definition.id }
    var url: URL
    var definition: ModelDefinition
    var checkpoints: [String]
}

/// Models on disk (`<Models>/<name>.atmodel`).
@MainActor @Observable
final class ModelStore {
    private(set) var root: URL
    private(set) var models: [ModelEntry] = []
    var lastError: String?

    init(root: URL) {
        self.root = root
        try? FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        refresh()
    }

    func setRoot(_ url: URL) { root = url; try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true); refresh() }

    func refresh() {
        let items = (try? FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: nil)) ?? []
        let found = items.filter { $0.pathExtension == ModelPackage.fileExtension }.compactMap { u in
            (try? ModelPackage.read(u)).map { ModelEntry(url: u, definition: $0, checkpoints: ModelPackage.checkpointNames(u)) }
        }
        let saved = loadOrder()
        models = Self.ordered(found, saved: saved)
        if models.map(\.id) != saved { saveOrder() }
    }

    /// The list order: models the saved order doesn't have yet (new, duplicated or copied in)
    /// on top, newest first, then the rest in the saved order (the user's drag order).
    static func ordered(_ found: [ModelEntry], saved: [UUID]) -> [ModelEntry] {
        let rank = Dictionary(saved.enumerated().map { ($1, $0) }, uniquingKeysWith: { a, _ in a })
        let fresh = found.filter { rank[$0.id] == nil }.sorted { $0.definition.createdAt > $1.definition.createdAt }
        let known = found.filter { rank[$0.id] != nil }.sorted { rank[$0.id]! < rank[$1.id]! }
        return fresh + known
    }

    /// Moves a model to where `target` is (dragging in the list) and saves the order.
    func move(_ id: UUID, to target: UUID) {
        guard id != target, let from = models.firstIndex(where: { $0.id == id }), let to = models.firstIndex(where: { $0.id == target }) else { return }
        models.move(fromOffsets: IndexSet(integer: from), toOffset: to > from ? to + 1 : to)
        saveOrder()
    }

    /// Kept in the Models folder, so the order goes with the folder.
    private var orderURL: URL { root.appendingPathComponent(".model-order.json") }

    private func loadOrder() -> [UUID] {
        (try? Data(contentsOf: orderURL)).flatMap { try? JSONDecoder().decode([UUID].self, from: $0) } ?? []
    }

    private func saveOrder() {
        try? JSONEncoder().encode(models.map(\.id)).write(to: orderURL, options: .atomic)
    }

    func entry(_ id: UUID?) -> ModelEntry? { models.first { $0.id == id } }

    private func uniqueURL(_ name: String) -> URL {
        let safe = name.replacingOccurrences(of: "/", with: "-")
        var u = root.appendingPathComponent(safe).appendingPathExtension(ModelPackage.fileExtension), n = 2
        while FileManager.default.fileExists(atPath: u.path) { u = root.appendingPathComponent("\(safe) \(n)").appendingPathExtension(ModelPackage.fileExtension); n += 1 }
        return u
    }

    @discardableResult
    func create(_ def: ModelDefinition) -> ModelEntry? {
        do {
            let url = uniqueURL(def.name)
            try ModelPackage.write(def, to: url)
            refresh()
            return entry(def.id)
        } catch { lastError = error.localizedDescription; return nil }
    }

    func save(_ def: ModelDefinition) {
        guard let e = entry(def.id) else { return }
        do { try ModelPackage.write(def, to: e.url); refresh() } catch { lastError = error.localizedDescription }
    }

    /// Saves settings changed in the model editor without undoing what training wrote to disk since
    /// the editor opened: steps trained, the active checkpoint, the mouse scale and RL progress.
    func saveEdits(_ edited: ModelDefinition) {
        guard let e = entry(edited.id) else { return }
        var d = edited
        if let disk = try? ModelPackage.read(e.url) {
            d.trainedSteps = disk.trainedSteps
            d.lastTrainedAt = disk.lastTrainedAt
            d.activeCheckpoint = disk.activeCheckpoint
            d.architectureLocked = d.architectureLocked || disk.architectureLocked
            if disk.isTrained { d.actions.mouseUnitScale = disk.actions.mouseUnitScale }
            if var r = disk.reinforcement {
                if let mine = edited.reinforcement { r.hyperparameters = mine.hyperparameters }
                d.reinforcement = r
            }
        }
        save(d)
    }

    /// Autosaved `step-…` checkpoints a brain-only duplicate leaves out: all but the newest (where
    /// training resumes) and the one Run uses.
    func extraAutosaves(_ e: ModelEntry) -> [String] {
        // From disk: training may have saved checkpoints since the list was read.
        let active = (try? ModelPackage.read(e.url))?.activeCheckpoint ?? e.definition.activeCheckpoint
        let steps = ModelPackage.checkpointNames(e.url).filter { $0.hasPrefix("step-") }
        return steps.filter { $0 != steps.last && $0 != active }
    }

    /// An exact copy under a new name: the brain (every named checkpoint, the one Run uses and the
    /// newest autosave, which holds the optimizer that training resumes from), the training log
    /// and metrics, RL progress and every setting. `allCheckpoints` also copies the older
    /// autosaves. Files are cloned on APFS, so the copy is quick and takes no extra space until
    /// either model trains on.
    func duplicate(_ e: ModelEntry, allCheckpoints: Bool) async -> ModelEntry? {
        let name = ((try? ModelPackage.read(e.url))?.name ?? e.definition.name) + " copy"
        let dst = uniqueURL(name)
        let skip = allCheckpoints ? [] : extraAutosaves(e)
        let src = e.url
        var def = (try? ModelPackage.read(e.url)) ?? e.definition
        def.id = UUID(); def.name = name
        let result: Result<Void, Error> = await Task.detached(priority: .userInitiated) {
            let fm = FileManager.default
            let tmp = dst.deletingLastPathComponent().appendingPathComponent(".duplicating-\(UUID().uuidString)")
            do {
                try fm.copyItem(at: src, to: tmp)
                let ck = tmp.appendingPathComponent(ModelPackage.checkpoints)
                for n in (try? fm.contentsOfDirectory(atPath: ck.path)) ?? [] where n.hasPrefix(".") || skip.contains(n) {
                    try fm.removeItem(at: ck.appendingPathComponent(n))   // half-written checkpoints and left-out autosaves
                }
                try ModelPackage.write(def, to: tmp)
                try fm.moveItem(at: tmp, to: dst)
                return .success(())
            } catch {
                try? fm.removeItem(at: tmp)
                return .failure(error)
            }
        }.value
        switch result {
        case .success:
            lastError = nil
            refresh()
            return entry(def.id)
        case .failure(let error):
            lastError = "Couldn't duplicate \(e.definition.name): \(error.localizedDescription)"
            return nil
        }
    }

    /// Forgets everything the model learned: its checkpoints, training log and metrics go to the
    /// Trash, and every setting that training froze can be changed again. Returns the new definition.
    func resetBrain(_ e: ModelEntry) -> ModelDefinition? {
        let fm = FileManager.default
        do {
            for name in [ModelPackage.checkpoints, ModelPackage.log, ModelPackage.metrics] {
                let u = e.url.appendingPathComponent(name)
                if fm.fileExists(atPath: u.path) { try fm.trashItem(at: u, resultingItemURL: nil) }
            }
            var d = e.definition
            d.architectureLocked = false; d.trainedSteps = 0; d.activeCheckpoint = nil; d.lastTrainedAt = nil
            // RL progress goes too; its settings and the game's input names stay.
            if var r = d.reinforcement {
                r.updates = 0; r.episodes = 0; r.bestReward = nil; r.bestUpdate = nil; r.bestScore = nil; r.lastExplainedVariance = nil; r.rewardScale = nil; r.rewardScaleSamples = 0
                d.reinforcement = r
            }
            try ModelPackage.write(d, to: e.url)
            refresh()
            lastError = nil
            return d
        } catch {
            lastError = "Couldn't reset \(e.definition.name): \(error.localizedDescription)"
            refresh()
            return nil
        }
    }

    func trash(_ e: ModelEntry) {
        do { try FileManager.default.trashItem(at: e.url, resultingItemURL: nil); refresh() } catch { lastError = error.localizedDescription }
    }
}
