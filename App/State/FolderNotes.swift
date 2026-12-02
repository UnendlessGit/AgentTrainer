import Foundation

/// Notes about the footage in a library folder (the game, the goals, what to call things). Auto
/// Label follows them for every recording inside. Kept as a hidden file in the folder itself, so
/// they move with it and the library scan ignores them.
enum FolderNotes {
    static let fileName = ".autolabel-notes.md"

    static func url(_ folder: URL) -> URL { folder.appendingPathComponent(fileName) }

    static func read(_ folder: URL) -> String {
        (try? String(contentsOf: url(folder), encoding: .utf8)) ?? ""
    }

    static func write(_ text: String, to folder: URL) {
        let t = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if t.isEmpty { try? FileManager.default.removeItem(at: url(folder)) } else { try? t.write(to: url(folder), atomically: true, encoding: .utf8) }
    }

    /// The notes that apply to a recording: those of every library folder it's in, outermost
    /// first (notes on "Roblox" apply inside "Roblox/Blade Ball" too).
    static func combined(for recording: URL, root: URL) -> String {
        let rootPath = root.standardizedFileURL.path
        var folder = recording.deletingLastPathComponent().standardizedFileURL
        var chain: [URL] = []
        while folder.path.hasPrefix(rootPath) {
            chain.insert(folder, at: 0)
            if folder.path == rootPath { break }
            folder = folder.deletingLastPathComponent()
        }
        return chain.map(read).filter { !$0.isEmpty }.joined(separator: "\n\n")
    }
}
