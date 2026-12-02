import ATCapture
import ATCore
import Foundation
import Observation

/// The recordings library: the folder tree on disk and every recording in it.
///
/// Scans are one walk of the library with decoded metadata cached by file identity, so a rescan
/// of a thousand recordings is mostly `stat` calls. Everything the Library tab looks up per row
/// (recordings in a folder, folder totals, the flat folder list) is built once per scan.
@MainActor @Observable
final class LibraryStore {
    private(set) var fs: LibraryFileSystem
    private(set) var tree: LibraryFolder
    /// Every recording in the library, newest first.
    private(set) var all: [LibraryRecording] = []
    /// Recordings directly in each folder (newest first), by standardized folder path.
    private(set) var byFolder: [String: [LibraryRecording]] = [:]
    /// Recordings in each folder and its subfolders, by standardized folder path.
    private(set) var totals: [String: Int] = [:]
    /// Every folder as (url, display name, depth), for pickers. The root comes first as "Unsorted".
    private(set) var flatFolders: [(url: URL, name: String, depth: Int)] = []
    var lastError: String?

    @ObservationIgnored private let cache = LibraryMetaCache()
    /// Bumped by every scan; a background scan only lands if nothing newer started after it.
    @ObservationIgnored private var generation = 0

    init(root: URL) {
        try? FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let f = LibraryFileSystem(root: root)
        fs = f
        tree = LibraryFolder(url: f.root, children: [], recordingCount: 0)
        apply(f.scan(cache: cache), force: true)
    }

    func setRoot(_ url: URL) {
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        fs = LibraryFileSystem(root: url)
        refresh()
    }

    /// Rescans now (cheap: unchanged recordings come from the cache).
    func refresh() {
        generation += 1
        apply(fs.scan(cache: cache))
    }

    /// Rescans off the main thread, e.g. when the Library tab opens, so the tab never waits on disk.
    func refreshInBackground() {
        generation += 1
        let g = generation, fs = fs, cache = cache
        Task {
            let r = await Task.detached(priority: .userInitiated) { fs.scan(cache: cache) }.value
            guard g == generation, fs.root == self.fs.root else { return }
            apply(r)
        }
    }

    /// Only publishes what changed, so an unchanged rescan doesn't redraw anything.
    private func apply(_ r: (tree: LibraryFolder, recordings: [LibraryRecording]), force: Bool = false) {
        if force || r.tree != tree {
            tree = r.tree
            var flat: [(URL, String, Int)] = [(r.tree.url, "Unsorted", 0)]
            var sums: [String: Int] = [:]
            func walk(_ f: LibraryFolder, _ depth: Int) -> Int {
                if f.url.standardizedFileURL != r.tree.url.standardizedFileURL { flat.append((f.url, f.name, depth)) }
                let n = f.recordingCount + f.children.reduce(0) { $0 + walk($1, f.url.standardizedFileURL == r.tree.url.standardizedFileURL ? 0 : depth + 1) }
                sums[f.url.standardizedFileURL.path] = n
                return n
            }
            _ = walk(r.tree, 0)
            flatFolders = flat
            totals = sums
        }
        if force || r.recordings != all {
            all = r.recordings
            byFolder = Dictionary(grouping: r.recordings) { $0.folder.standardizedFileURL.path }
        }
    }

    // MARK: Lookups

    /// Recordings directly in `folder`, newest first.
    func recordings(in folder: URL) -> [LibraryRecording] { byFolder[folder.standardizedFileURL.path] ?? [] }

    /// Recordings in `folder` and everything inside it.
    func totalCount(_ folder: URL) -> Int { totals[folder.standardizedFileURL.path] ?? 0 }

    /// The folders (as the tree spells their URLs) that must be open for `url` to show.
    func ancestors(of url: URL) -> [URL] {
        let p = url.standardizedFileURL.path
        var out: [URL] = []
        var level = tree.children
        while let f = level.first(where: { p.hasPrefix($0.url.standardizedFileURL.path + "/") }) {
            out.append(f.url)
            level = f.children
        }
        // Loose recordings live in the root, shown as "Unsorted".
        if url.deletingLastPathComponent().standardizedFileURL.path == tree.url.standardizedFileURL.path { out.append(tree.url) }
        return out
    }

    func allRecordings() -> [LibraryRecording] { all }

    /// A folder as stored in a model's training data: its path inside the library ("" is the root).
    func folderKey(_ url: URL) -> String? {
        let r = fs.root.standardizedFileURL.path, p = url.standardizedFileURL.path
        if p == r { return "" }
        return p.hasPrefix(r + "/") ? String(p.dropFirst(r.count + 1)) : nil
    }

    func folderURL(_ key: String) -> URL { key.isEmpty ? fs.root : fs.root.appendingPathComponent(key, isDirectory: true) }

    func relativeName(_ folder: URL) -> String {
        let r = fs.root.standardizedFileURL.path, p = folder.standardizedFileURL.path
        return p == r ? "Unsorted" : String(p.dropFirst(r.count + 1))
    }

    private func perform(_ body: () throws -> Void) {
        do { try body(); lastError = nil } catch { lastError = error.localizedDescription }
        refresh()
    }

    /// Returns the new folder, or nil (with `lastError` set) if it couldn't be made.
    @discardableResult
    func createFolder(_ name: String, in parent: URL) -> URL? {
        var made: URL?
        perform { made = try fs.createFolder(named: name, in: parent) }
        return made
    }
    func rename(_ url: URL, to name: String) { perform { _ = try fs.rename(url, to: name) } }
    func move(_ url: URL, into folder: URL) { perform { _ = try fs.move(url, into: folder) } }
    func trash(_ url: URL) { perform { try fs.trash(url) } }

    // MARK: Several recordings at once

    func move(_ urls: [URL], into folder: URL) { perform { for u in urls where u.deletingLastPathComponent().standardizedFileURL != folder.standardizedFileURL { _ = try fs.move(u, into: folder) } } }
    func trash(_ urls: [URL]) { perform { for u in urls { try fs.trash(u) } } }

    /// Renames to "name 1", "name 2", … in the given order. Returns the new URLs.
    @discardableResult
    func rename(_ urls: [URL], base: String) -> [URL] {
        var out: [URL] = []
        perform { for (i, u) in urls.enumerated() { out.append(try fs.rename(u, to: urls.count == 1 ? base : "\(base) \(i + 1)")) } }
        return out
    }

    // MARK: Splitting into parts

    /// Recordings being split now, with how far along.
    private(set) var splitting: [URL: Double] = [:]
    /// The last split's outcome, e.g. "Split “Drive 1” into 5 parts" (shown briefly by the caller).
    private(set) var splitMessage: String?

    /// Cuts a recording into parts of about `options.minutes` in the background (keyframe cuts, no
    /// re-encoding); the original goes to the Trash once every part is saved. `done` gets the parts
    /// (just the recording when it's too short to split), or nil if it failed.
    func split(_ url: URL, options: SplitOptions, done: (([URL]?) -> Void)? = nil) {
        guard splitting[url] == nil else { return }
        splitting[url] = 0
        let name = (try? RecordingIO.readMeta(url))?.name ?? url.deletingPathExtension().lastPathComponent
        Task {
            do {
                let parts = try await Task.detached(priority: .utility) {
                    try await RecordingSplitter.split(url, options: options) { p in
                        Task { @MainActor [weak self] in if self?.splitting[url] != nil { self?.splitting[url] = p.fraction } }
                    }
                }.value
                splitting[url] = nil
                splitMessage = parts.count > 1 ? "Split “\(name)” into \(parts.count) parts" : nil
                refresh()
                done?(parts)
            } catch {
                splitting[url] = nil
                lastError = "Couldn't split “\(name)”: \(error.localizedDescription)"
                refresh()
                done?(nil)
            }
        }
    }

    /// Good and bad marks (from 1.9) are gone from AgentTrainer: removes any still saved in the
    /// library's recordings, in the background. Everything else in their annotations stays.
    func stripOldMarks() {
        let urls = all.map(\.url)
        Task.detached(priority: .utility) {
            var n = 0
            for u in urls {
                let file = u.appendingPathComponent(RecordingPackage.annotations)
                guard let data = try? Data(contentsOf: file),
                      let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any], obj["feedback"] != nil else { continue }
                // annotations no longer read marks, so writing them back leaves them out
                if (try? RecordingIO.writeAnnotations(RecordingIO.readAnnotations(u), to: u)) != nil { n += 1 }
            }
            if n > 0 { NSLog("AgentTrainer: removed good / bad marks from \(n) recording(s)") }
        }
    }

    /// Sets one instruction for the whole of each recording (replacing any previous whole-recording one).
    func setInstruction(_ text: String, for urls: [URL]) {
        perform {
            for u in urls {
                var ann = RecordingIO.readAnnotations(u)
                ann.segments.removeAll { $0.source == .task }
                let t = text.trimmingCharacters(in: .whitespacesAndNewlines)
                if !t.isEmpty, let meta = try? RecordingIO.readMeta(u) {
                    ann.segments.insert(TextSegment(start: 0, end: meta.duration + 1, text: t, source: .task), at: 0)
                }
                try RecordingIO.writeAnnotations(ann, to: u)
            }
        }
    }

}
