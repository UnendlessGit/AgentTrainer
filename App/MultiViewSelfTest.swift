import AppKit
import ATCapture
import ATCore
import ATModel
import ATRuntime
import ATTraining
import Foundation
import MLX
import ScreenCaptureKit

/// `--selftest-multiview <window title part> <dir>`: camera views end to end on real windows.
/// The first matching window is the main view, the next two are camera views. Runs an untrained
/// tiny model with two token views in dry run (nothing is sent) and records a few seconds with
/// the views, then checks the recording's views line up with the model's steps.
enum MultiViewSelfTest {
    @MainActor static func runIfRequested() async {
        guard let i = CommandLine.arguments.firstIndex(of: "--selftest-multiview"), i + 2 < CommandLine.arguments.count else { return }
        let match = CommandLine.arguments[i + 1].lowercased()
        let dir = URL(fileURLWithPath: CommandLine.arguments[i + 2])
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        var report: [String] = []
        func log(_ s: String) { report.append(s); try? report.joined(separator: "\n").write(to: dir.appendingPathComponent("report.txt"), atomically: true, encoding: .utf8) }
        defer { log("done"); exit(0) }

        guard let (targets, own) = try? await CaptureTargets.load() else { log("FAIL: no capture access"); return }
        let windows = targets.filter { !$0.isDisplay && ($0.name.lowercased().contains(match)) }.sorted { ($0.info.windowID ?? 0) < ($1.info.windowID ?? 0) }
        log("matching windows: \(windows.map { "\($0.name) #\($0.info.windowID ?? 0)" })")
        guard windows.count >= 3 else { log("FAIL: need 3 windows"); return }
        let main = windows[0]
        var arch = PolicyArchitecture.tiny5M
        arch.views = ViewsConfig(mode: .tokens, extras: [ExtraView(id: "rear", name: "Rear", size: 128), ExtraView(id: "side", name: "Side", size: 64)])
        var def = ModelDefinition(name: "multiview-test", initialization: .blank, architecture: arch, actions: .gameDefault, training: TrainingHyperparameters())
        def.usesInstructions = false
        let feedViews = [ViewFeed.View(spec: arch.extraViews[0], target: windows[1]), ViewFeed.View(spec: arch.extraViews[1], target: windows[2])]

        // 1. Run (dry): the model gets both views every step.
        do {
            let model = PolicyModel(architecture: arch, actions: def.actions)
            model.train(false)
            model.convert(to: .bfloat16)
            var o = RuntimeOptions()
            o.dryRun = true
            o.focusGuard = false
            o.pauseOnHumanInput = false
            o.views = feedViews
            let rt = try AgentRuntime(model: model, definition: def, target: main, options: o)
            var saved = Set<String>()
            rt.onViews = { imgs in
                for (id, img) in imgs where !saved.contains(id) {
                    saved.insert(id)
                    let rep = NSBitmapImageRep(cgImage: img)
                    try? rep.representation(using: .png, properties: [:])?.write(to: dir.appendingPathComponent("view-\(id).png"))
                }
            }
            try await rt.start(excluding: own)
            try await Task.sleep(for: .seconds(8))
            let st = rt.currentStats
            rt.stop()
            _ = rt.waitUntilStopped()
            log(String(format: "RUN: %d steps · %.1f decisions/s · model %.1f ms · dropped %d · view ages %@", st.steps, st.fps, st.modelMs, st.droppedTicks,
                       st.viewAgesMs.map { "\($0.key) \(Int($0.value)) ms" }.sorted().joined(separator: ", ")))
            log("RUN: view pictures saved: \(saved.sorted())")
        } catch {
            log("RUN FAIL: \(error.localizedDescription)")
        }

        // 2. Record with views, then check they line up with the model's steps.
        do {
            var cfg = RecordingConfig(target: main, settings: CaptureSettings.fitting(main, maxHeight: 480, fps: 30, showsCursor: false),
                                      input: InputCaptureOptions(), name: "multiview-test", task: "", destination: dir, appVersion: "selftest")
            cfg.views = feedViews.map { (spec: $0.spec, target: $0.target) }
            let session = try RecordingSession(config: cfg)
            try await session.start(excluding: own)
            try await Task.sleep(for: .seconds(6))
            let url = try await session.stop()
            let meta = try RecordingIO.readMeta(url)
            log("RECORD: \(meta.frameCount) main frames · views \(meta.views?.map(\.name) ?? [])")
            for v in arch.extraViews {
                let pkg = RecordingPackage.view(url, id: v.id)
                let vm = try? RecordingIO.readMeta(pkg)
                log("RECORD: view \(v.name): \(vm?.frameCount ?? -1) frames, proxies \(vm?.proxySizes ?? [])")
            }
            let r = try ViewCoverage.check(recording: url, model: def, cacheRoot: dir.appendingPathComponent("cache"))
            log("DATASET: \(r.steps) steps · views present: \(r.present.map { "\($0.key) \($0.value)" }.sorted().joined(separator: ", "))")
        } catch {
            log("RECORD FAIL: \(error.localizedDescription)")
        }
    }
}
