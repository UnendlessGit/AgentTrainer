import AppKit
import Foundation

/// `--selftest-windows <dir>`: the window list updates by itself. Opens a window, checks it shows
/// up in the shared list without a refresh, closes it, checks it goes away; reports how long each took.
enum WindowWatchSelfTest {
    @MainActor static func runIfRequested(app: AppModel) async {
        guard let i = CommandLine.arguments.firstIndex(of: "--selftest-windows"), i + 1 < CommandLine.arguments.count else { return }
        let dir = URL(fileURLWithPath: CommandLine.arguments[i + 1])
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        var report: [String] = []
        func log(_ s: String) { report.append(s); try? report.joined(separator: "\n").write(to: dir.appendingPathComponent("report.txt"), atomically: true, encoding: .utf8) }
        defer { log("done"); exit(0) }
        let w = app.windows
        w.startWatching()
        try? await Task.sleep(for: .seconds(2))
        log("watching · \(w.targets.count) windows")
        let t0 = Date()
        let sig = Date()
        _ = WindowSelection.signature()
        log(String(format: "signature check: %.2f ms", Date().timeIntervalSince(sig) * 1000))
        let window = NSWindow(contentRect: NSRect(x: 200, y: 200, width: 420, height: 300), styleMask: [.titled, .closable], backing: .buffered, defer: false)
        window.title = "AgentTrainer Test Arena (watch test)"
        window.isReleasedWhenClosed = false
        window.makeKeyAndOrderFront(nil)
        var seen: Double?
        for _ in 0 ..< 50 {
            try? await Task.sleep(for: .milliseconds(100))
            if w.targets.contains(where: { $0.name.contains("watch test") }) { seen = Date().timeIntervalSince(t0); break }
        }
        log(seen.map { String(format: "PASS opened window listed after %.1f s", $0) } ?? "FAIL opened window never listed")
        let t1 = Date()
        window.close()
        var gone: Double?
        for _ in 0 ..< 50 {
            try? await Task.sleep(for: .milliseconds(100))
            if !w.targets.contains(where: { $0.name.contains("watch test") }) { gone = Date().timeIntervalSince(t1); break }
        }
        log(gone.map { String(format: "PASS closed window removed after %.1f s", $0) } ?? "FAIL closed window still listed")
        w.stopWatching()
    }
}
