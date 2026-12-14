import AppKit
import ATCapture
import ATCore
import ATModel
import ATRuntime
import Foundation

/// `--selftest-inside <model name part> <window title part> <dir>`: the inside view end to end on a
/// real trained model: builds its mind map, looks inside it over a recording (Library), runs the
/// occlusion test, then runs it live in dry run (nothing is sent) with each heatmap mode and
/// reports speed and cost. Saves heatmap pictures for a look.
enum InsideSelfTest {
    @MainActor static func runIfRequested(app: AppModel) async {
        guard let i = CommandLine.arguments.firstIndex(of: "--selftest-inside"), i + 3 < CommandLine.arguments.count else { return }
        let match = CommandLine.arguments[i + 1].lowercased(), windowMatch = CommandLine.arguments[i + 2].lowercased()
        let dir = URL(fileURLWithPath: CommandLine.arguments[i + 3])
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        var report: [String] = []
        func log(_ s: String) { report.append(s); try? report.joined(separator: "\n").write(to: dir.appendingPathComponent("report.txt"), atomically: true, encoding: .utf8) }
        defer { log("done"); exit(0) }

        guard let entry = app.models.models.first(where: { $0.definition.name.lowercased().contains(match) && !$0.checkpoints.isEmpty }) else { log("FAIL: no trained model matching \(match)"); return }
        let recs = app.mindMaps.recordings(for: entry)
        log("model \(entry.definition.name) · \(entry.definition.parameterCount / 1_000_000)M · \(recs.count) recordings")

        // 1. Mind map
        let t0 = Date()
        if MindMap.load(model: entry.url) != nil { log("MIND MAP: already built (kept)") } else { do {
            let url = entry.url, cache = app.settings.paths.cacheRoot
            let map = try await Task.detached { try MindMapBuilder.build(modelURL: url, recordings: recs, cacheRoot: cache) }.value
            try map.save(model: entry.url)
            let xs = map.points.map(\.x), ys = map.points.map(\.y)
            log(String(format: "MIND MAP: %d states, %d recordings, %.1f s · labels %@ · x %.2f…%.2f y %.2f…%.2f", map.states, map.recordings, Date().timeIntervalSince(t0),
                       map.labels.joined(separator: " | "), xs.min() ?? 0, xs.max() ?? 0, ys.min() ?? 0, ys.max() ?? 0))
        } catch { log("MIND MAP FAIL: \(error.localizedDescription)") } }

        // 2. Library: inside view over 10 s of a recording
        if let rec = recs.max(by: { ((try? RecordingIO.readMeta($0))?.frameCount ?? 0) < ((try? RecordingIO.readMeta($1))?.frameCount ?? 0) }) {
            let t1 = Date()
            do {
                let url = entry.url
                let r = try await Task.detached { try ReplayInspector.compare(modelURL: url, recording: rec, from: 3, seconds: 10, insight: true) }.value
                let ins = r.insights.compactMap { $0 }
                let sums = ins.map { $0.memory.reduce(0, +) }
                let heatSpread = ins.compactMap(\.heat).map { h in Float(h.filter { $0 > 0.5 }.count) / Float(max(h.count, 1)) }
                log(String(format: "LIBRARY: %d steps, %d inside views in %.1f s · memory sums %.3f…%.3f · hot share %.2f avg · per-action maps %d avg · mind %d/%d",
                           r.model.count, ins.count, Date().timeIntervalSince(t1), sums.min() ?? 0, sums.max() ?? 0,
                           heatSpread.reduce(0, +) / Float(max(heatSpread.count, 1)), ins.map(\.actionHeats.count).reduce(0, +) / max(ins.count, 1),
                           r.mind.compactMap { $0 }.count, ins.count))
                if let first = ins.first {
                    log("LIBRARY sample: keys \(first.keys.prefix(3).map { "\($0.label) \(Int($0.p * 100))%" }) · confidence \(Int(first.confidence * 100)) · mouse \(first.mouse.map { String(format: "%.2f,%.2f", $0.x, $0.y) } ?? "-")")
                    if let h = first.heat { save(h, grid: first.grid, columns: first.columns, to: dir.appendingPathComponent("heat-decision.png")) }
                    if let h = first.encoding { save(h, grid: first.grid, columns: first.columns, to: dir.appendingPathComponent("heat-encoding.png")) }
                }
                let t2 = Date()
                if let o = try await Task.detached(operation: { try ReplayInspector.occlusion(modelURL: url, recording: rec, at: 6) }).value, let map = o.occlusion {
                    log(String(format: "OCCLUSION: %d cells in %.1f s · rerun matches step: %@", map.count, Date().timeIntervalSince(t2),
                               abs((o.rerunProbability ?? -1) - (o.chosenProbability ?? -2)) < 1e-3 ? "yes" : "NO"))
                    save(map, grid: o.grid, columns: o.columns, to: dir.appendingPathComponent("heat-occlusion.png"))
                }
            } catch { log("LIBRARY FAIL: \(error.localizedDescription)") }
        }

        // 3. Live, dry run, each mode
        guard let (targets, own) = try? await CaptureTargets.load(), let target = targets.first(where: { !$0.isDisplay && $0.name.lowercased().contains(windowMatch) }) ?? (windowMatch == "display" ? targets.first(where: \.isDisplay) : nil) else {
            log("LIVE skipped: no window matching \(windowMatch)"); return
        }
        log("LIVE on \(target.name)")
        for mode in [InsightHeatmapMode.off, .encoding, .decision, .perAction] {
            do {
                let url = entry.url
                let (model, def, _) = try await Task.detached { try ModelLoader.load(url) }.value
                var o = RuntimeOptions()
                o.dryRun = true; o.focusGuard = false; o.pauseOnHumanInput = false
                var s = InsightSettings()
                s.heatmap = mode; s.mindMap = MindMap.load(model: url); s.updatesPerSecond = 10
                o.insight = s
                let rt = try AgentRuntime(model: model, definition: def, target: target, options: o)
                var updates = 0
                rt.onInsight = { _ in updates += 1 }
                try await rt.start(excluding: own)
                try await Task.sleep(for: .seconds(8))
                let st = rt.currentStats
                rt.stop()
                _ = rt.waitUntilStopped()
                log(String(format: "LIVE %@: %.1f decisions/s · model step %.1f ms (late %.1f) · inside %.1f ms per update · %d updates",
                           mode.rawValue, st.fps, st.modelMs, st.lateStepMs, st.insightMs, updates))
            } catch { log("LIVE \(mode.rawValue) FAIL: \(error.localizedDescription)") }
        }
    }

    @MainActor static func save(_ values: [Float], grid: Int, columns: Int = 0, to url: URL) {
        guard let img = HeatImage.single(values, grid: grid, columns: columns) else { return }
        let big = NSImage(size: NSSize(width: 192, height: 192))
        big.lockFocus()
        NSGraphicsContext.current?.imageInterpolation = .high
        NSColor.black.setFill(); NSRect(x: 0, y: 0, width: 192, height: 192).fill()
        NSImage(cgImage: img, size: NSSize(width: img.width, height: img.height)).draw(in: NSRect(x: 0, y: 0, width: 192, height: 192))
        big.unlockFocus()
        if let tiff = big.tiffRepresentation, let rep = NSBitmapImageRep(data: tiff) { try? rep.representation(using: .png, properties: [:])?.write(to: url) }
    }
}
