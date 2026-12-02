import ATCore
import ATLanguage
import Foundation
import Observation

/// Auto Label: a vision-language model on a model server (Splash, LM Studio, Ollama…) watches
/// recordings and writes their instructions, with variations, following each folder's notes.
/// Runs in the app; the server does the heavy work, so training can carry on meanwhile.
@MainActor @Observable
final class LabelController {
    struct Progress: Equatable {
        var recording = 0
        var count = 0
        var fraction = 0.0
        var secondsLeft: Double?
        var status = ""
    }

    /// One instruction written in this run, for review.
    struct Item: Identifiable, Equatable {
        var id: UUID { segment.id }
        let recording: URL
        var segment: TextSegment
        /// Kept by you (now one of your own instructions), so a later run won't replace it.
        var kept: Bool { segment.source == .user }
    }

    private let settings: AppSettings
    let servers: LabelServers
    /// The library's root, for folder notes.
    var libraryRoot: () -> URL = { URL(fileURLWithPath: "/") }

    // Labelling
    private(set) var running = false
    private(set) var progress = Progress()
    /// Recordings in the current (or last) run.
    private(set) var recordings: [URL] = []
    /// Recordings skipped because they already had instructions.
    private(set) var skipped = 0
    var written: Int { items.count }
    var lastError: String?
    /// Every instruction written in this run, in the order they came (a merged one replaces its earlier version).
    private(set) var items: [Item] = []
    /// Bumped each time an instruction is written to a recording, so open views can reload it.
    private(set) var revisions: [URL: Int] = [:]
    var onFinished: (() -> Void)?
    private var task: Task<Void, Never>?

    // Drafting notes
    private(set) var describing = false
    private(set) var draft: String?
    var describeError: String?
    private var describeTask: Task<Void, Never>?

    init(settings: AppSettings) {
        self.settings = settings
        servers = LabelServers(settings: settings)
    }

    /// Whether a recording already has instructions (yours, Auto Label's or its task); typing doesn't count.
    nonisolated static func hasInstructions(_ url: URL) -> Bool {
        RecordingIO.readAnnotations(url).segments.contains { [.user, .auto, .task].contains($0.source) }
    }

    func isLabelling(_ url: URL) -> Bool { running && recordings.contains(url) }
    func revision(_ url: URL) -> Int { revisions[url] ?? 0 }

    // MARK: Labelling

    func label(_ urls: [URL], options: LabelOptions? = nil) {
        guard !running, !urls.isEmpty else { return }
        let o = options ?? settings.stored.labelOptions
        var todo = urls
        if o.onlyUnlabelled {
            todo = urls.filter { !Self.hasInstructions($0) }
        }
        skipped = urls.count - todo.count
        running = true; lastError = nil; items = []; recordings = urls
        progress = Progress(recording: 0, count: todo.count, status: "Connecting to the model server")
        let root = libraryRoot()
        task = Task { [weak self] in
            await self?.run(todo, o, root: root)
        }
    }

    /// Stops now (the clip being labelled is dropped; everything already written stays).
    func stop() {
        progress.status = "Stopping…"
        task?.cancel()
    }

    private func run(_ urls: [URL], _ o: LabelOptions, root: URL) async {
        defer {
            running = false
            task = nil
            onFinished?()
        }
        guard !urls.isEmpty else { progress.status = skipped > 0 ? "Every recording already had instructions" : "Nothing to label"; return }
        if !servers.ready { await servers.refresh() }
        guard servers.ready else {
            lastError = { if case .offline(let m) = servers.status { return m } else { return LabelServerError.noModel.localizedDescription } }()
            return
        }
        let labeler = AutoLabeler(client: servers.client())
        durations = urls.map { (try? RecordingIO.readMeta($0).duration) ?? 0 }
        footage = max(durations.reduce(0, +), 0.01)
        doneSeconds = [:]; finished = 0; started = Date(); clipTimes = []

        var failure: String?
        await withTaskGroup(of: (Int, String?).self) { group in
            var next = 0
            func add() {
                guard next < urls.count else { return }
                let i = next, url = urls[i]
                next += 1
                var opts = AutoLabelOptions()
                opts.detail = o.detail
                opts.variations = o.variations
                opts.doubleCheck = o.doubleCheck
                opts.maxPixels = o.video.maxPixels
                opts.notes = FolderNotes.combined(for: url, root: root)
                let replace = o.replaceAutomatic
                group.addTask { [weak self] in
                    do {
                        let oldAuto = Set(RecordingIO.readAnnotations(url).segments.filter { $0.source == .auto }.map(\.id))
                        try await labeler.label(recording: url, options: opts, progress: { p in
                            await self?.report(i, p)
                        }, onSegment: { seg in
                            await self?.save(seg, to: url, replacing: replace ? oldAuto : [])
                        })
                        // Finished the whole recording: no earlier automatic instruction is left over.
                        if replace, !Task.isCancelled {
                            var ann = RecordingIO.readAnnotations(url)
                            ann.segments.removeAll { oldAuto.contains($0.id) }
                            try? RecordingIO.writeAnnotations(ann, to: url)
                            await self?.bump(url)
                        }
                        return (i, nil)
                    } catch is CancellationError {
                        return (i, nil)
                    } catch let e as URLError where e.code == .cancelled {
                        return (i, nil)
                    } catch {
                        return (i, error.localizedDescription)
                    }
                }
            }
            for _ in 0 ..< max(1, min(o.parallel, 4)) { add() }
            for await (i, err) in group {
                finished += 1
                doneSeconds[i] = durations[i]
                if let err, failure == nil {
                    failure = err
                    group.cancelAll()
                } else if !Task.isCancelled {
                    add()
                }
            }
        }
        if !clipTimes.isEmpty { settings.stored.labelSecondsPerClip = clipTimes.reduce(0, +) / Double(clipTimes.count) }
        if let failure { lastError = failure; progress.status = "Stopped by an error"; return }
        let stopped = Task.isCancelled
        progress.fraction = stopped ? progress.fraction : 1
        progress.status = stopped ? "Stopped" : "Labelled \(urls.count) recording\(urls.count == 1 ? "" : "s")"
        progress.secondsLeft = nil
    }

    // Bookkeeping for the run in progress.
    private var durations: [Double] = []
    private var footage = 0.01
    private var doneSeconds: [Int: Double] = [:]
    private var finished = 0
    private var started = Date()
    private var clipTimes: [Double] = []

    private func report(_ i: Int, _ p: AutoLabeler.Progress) {
        guard i < durations.count else { return }
        doneSeconds[i] = p.fraction * durations[i]
        if let c = p.clipSeconds, p.fraction < 1 { clipTimes.append(c) }
        let doneNow = doneSeconds.values.reduce(0, +)
        let elapsed = Date().timeIntervalSince(started)
        progress = Progress(recording: finished, count: durations.count, fraction: min(1, doneNow / footage),
                            secondsLeft: doneNow > 1 && elapsed > 15 ? (footage - doneNow) * elapsed / doneNow : nil,
                            status: p.status)
    }

    /// Writes an instruction into its recording as soon as it's settled (read again each time: you
    /// may be editing the recording meanwhile).
    private func save(_ seg: TextSegment, to url: URL, replacing oldAuto: Set<UUID>) {
        var ann = RecordingIO.readAnnotations(url)
        if !oldAuto.isEmpty { ann.segments.removeAll { oldAuto.contains($0.id) && $0.start < seg.end } }
        if let k = ann.segments.firstIndex(where: { $0.id == seg.id }) { ann.segments[k] = seg } else { ann.segments.append(seg) }
        ann.segments.sort { $0.start < $1.start }
        try? RecordingIO.writeAnnotations(ann, to: url)
        if let k = items.firstIndex(where: { $0.id == seg.id }) { items[k].segment = seg } else { items.append(Item(recording: url, segment: seg)) }
        bump(url)
    }

    private func bump(_ url: URL) { revisions[url, default: 0] += 1 }

    // MARK: Review

    /// Keeps an instruction: it becomes one of yours, so a later run won't replace it.
    func keep(_ item: Item) { update(item) { $0.source = .user } }

    func keepAll() { for i in items where !i.kept { keep(i) } }

    /// Changes an instruction's wording (it becomes yours).
    func edit(_ item: Item, text: String) {
        let t = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !t.isEmpty, t != item.segment.text else { return }
        update(item) { $0.text = t; $0.source = .user }
    }

    func delete(_ item: Item) {
        var ann = RecordingIO.readAnnotations(item.recording)
        ann.segments.removeAll { $0.id == item.id }
        try? RecordingIO.writeAnnotations(ann, to: item.recording)
        items.removeAll { $0.id == item.id }
        bump(item.recording)
    }

    private func update(_ item: Item, _ change: (inout TextSegment) -> Void) {
        var ann = RecordingIO.readAnnotations(item.recording)
        guard let k = ann.segments.firstIndex(where: { $0.id == item.id }) else { items.removeAll { $0.id == item.id }; return }
        change(&ann.segments[k])
        try? RecordingIO.writeAnnotations(ann, to: item.recording)
        if let j = items.firstIndex(where: { $0.id == item.id }) { items[j].segment = ann.segments[k] }
        bump(item.recording)
    }

    // MARK: Notes

    /// Asks the model for a first draft of notes about these recordings; `draft` grows as it writes.
    func describe(_ urls: [URL], notes: String, done: @escaping (String) -> Void) {
        guard !describing, !urls.isEmpty else { return }
        describing = true; describeError = nil; draft = ""
        describeTask = Task { [weak self] in
            guard let self else { return }
            defer { self.describing = false; self.describeTask = nil }
            if !self.servers.ready { await self.servers.refresh() }
            guard self.servers.ready else {
                self.describeError = { if case .offline(let m) = self.servers.status { return m } else { return LabelServerError.noModel.localizedDescription } }()
                self.draft = nil
                return
            }
            do {
                let text = try await AutoLabeler(client: self.servers.client()).describe(recordings: urls, notes: notes) { t in
                    Task { @MainActor [weak self] in if self?.describing == true { self?.draft = t } }
                }
                self.draft = nil
                done(text)
            } catch is CancellationError {
                self.draft = nil
            } catch {
                self.draft = nil
                if (error as? URLError)?.code != .cancelled { self.describeError = error.localizedDescription }
            }
        }
    }

    func stopDescribing() { describeTask?.cancel() }

    // MARK: Snapshots

    /// UI snapshots only: shows sample results without a server.
    func previewForSnapshot(recordings urls: [URL], live: Bool) {
        guard live, let first = urls.first else { return }
        running = true
        recordings = urls
        progress = Progress(recording: 0, count: urls.count, fraction: 0.42, secondsLeft: 380, status: "Downtown run · clip 5 of 12")
        items = [
            Item(recording: first, segment: TextSegment(start: 0, end: 10.9, text: "Stop at the red light, then drive on when it turns green", source: .user,
                                                        variants: ["Wait for the green light before driving on", "Halt at the red signal and go on green"],
                                                        observation: "Night-time city street; the car brakes at a red light and pulls away when it turns green.")),
            Item(recording: first, segment: TextSegment(start: 10.9, end: 19.9, text: "Follow the minimap route to the passenger", source: .auto,
                                                        variants: ["Drive to the passenger marker on the minimap", "Head to the pickup point"],
                                                        observation: "The car turns onto a wide avenue; the minimap shows a marker ahead.")),
        ]
    }
}
