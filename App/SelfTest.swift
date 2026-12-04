import AppKit
import ATCapture
import ATCore
import ATModel
import MLX
import ATRuntime
import ScreenCaptureKit

/// `--selftest-capture <dir>`: records AgentTrainer's own Sync Check window with the real
/// capture pipeline while pressing a harmless key into it, then analyzes sync. Synthetic keys are
/// only posted while that window is the key window of the active app, so nothing reaches other apps.
@MainActor
enum CaptureSelfTest {
    static func runIfRequested() async {
        guard let i = CommandLine.arguments.firstIndex(of: "--selftest-capture"), i + 1 < CommandLine.arguments.count else { return }
        let out = URL(fileURLWithPath: CommandLine.arguments[i + 1])
        try? FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
        var report: [String] = []
        defer {
            try? report.joined(separator: "\n").write(to: out.appendingPathComponent("report.txt"), atomically: true, encoding: .utf8)
            NSApp.terminate(nil)
        }
        let view = SyncCheckView()
        ArenaWindows.show(view, title: "AgentTrainer Sync Check")
        NSApp.activate(ignoringOtherApps: true)
        try? await Task.sleep(for: .seconds(1.5))
        guard let window = ArenaWindows.open.last else { report.append("FAIL: no window"); return }
        do {
            let (targets, own) = try await CaptureTargets.load()
            guard let target = targets.first(where: { $0.info.title == "AgentTrainer Sync Check" }) else {
                report.append("FAIL: Sync Check window not offered as a capture target (\(targets.count) targets)"); return
            }
            var cfg = RecordingConfig(target: target, settings: CaptureSettings.fitting(target, maxHeight: 480, fps: 60, showsCursor: false),
                                      input: InputCaptureOptions(), name: "selftest-\(Int(Date().timeIntervalSince1970))", task: "", destination: out, appVersion: "selftest")
            cfg.input.onlyWhenTargetFocused = false
            let session = try RecordingSession(config: cfg)
            try await session.start(excluding: own)
            report.append("recording started: \(cfg.settings.width)x\(cfg.settings.height) @ \(cfg.settings.fps)")
            try? await Task.sleep(for: .seconds(1))
            var posted = 0
            for _ in 0 ..< 8 {
                guard NSApp.isActive, window.isKeyWindow else { report.append("skipped a key: test window not in front"); try? await Task.sleep(for: .milliseconds(700)); continue }
                for down in [true, false] {
                    let e = CGEvent(keyboardEventSource: nil, virtualKey: 0x28 /* k */, keyDown: down)
                    e?.setIntegerValueField(.eventSourceUserData, value: SyntheticInput.userData)
                    e?.post(tap: .cghidEventTap)
                    try? await Task.sleep(for: .milliseconds(60))
                }
                posted += 1
                try? await Task.sleep(for: .milliseconds(640))
            }
            try? await Task.sleep(for: .seconds(0.5))
            let url = try await session.stop()
            let meta = try RecordingIO.readMeta(url)
            report.append("posted \(posted) key presses")
            report.append("recording: \(meta.frameCount) frames, \(meta.eventCount) events, \(String(format: "%.1f", meta.duration)) s, clock \(meta.eventClock), encoder drops \(meta.droppedFrames)")
            report.append("sync: " + (try SyncCheck.analyze(recording: url)).summary)
            report.append("package: \(url.path)")
        } catch {
            report.append("FAIL: \(error.localizedDescription)")
        }
    }
}


/// `--selftest-run <model.atmodel> <dir>`: a trained model plays AgentTrainer's own arena window live
/// (real capture → model → synthetic keys). Keys are only sent while that window is in front.
@MainActor
enum RunSelfTest {
    static func runIfRequested() async {
        guard let i = CommandLine.arguments.firstIndex(of: "--selftest-run"), i + 2 < CommandLine.arguments.count else { return }
        let modelURL = URL(fileURLWithPath: CommandLine.arguments[i + 1]), out = URL(fileURLWithPath: CommandLine.arguments[i + 2])
        try? FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
        var report: [String] = []
        func mark(_ s: String) { report.append(s); try? report.joined(separator: "\n").write(to: out.appendingPathComponent("run-report.txt"), atomically: true, encoding: .utf8) }
        defer {
            try? report.joined(separator: "\n").write(to: out.appendingPathComponent("run-report.txt"), atomically: true, encoding: .utf8)
            NSApp.terminate(nil)
        }
        mark("stage: start")
        let view = ArenaGameView(mode: .chase)
        ArenaWindows.show(view, title: "AgentTrainer Test Arena — selftest")
        NSApp.activate(ignoringOtherApps: true)
        try? await Task.sleep(for: .seconds(1.5))
        do {
            mark("stage: loading model")
            let (model, def, ckpt) = try await Task.detached { try ModelLoader.load(modelURL) }.value
            let bench: Double = await Task.detached {
                let st = PolicyStepper(model: model)
                let frames = PolicyModel.randomFrames(4, size: def.architecture.frameSize)
                for i in 0 ..< 40 { _ = st.step(frame: frames[i % 4], text: nil) }
                var total = 0.0
                for i in 0 ..< 120 {
                    let t0 = Date()
                    _ = st.step(frame: frames[i % 4], text: nil)
                    total += Date().timeIntervalSince(t0)
                    Thread.sleep(forTimeInterval: 0.018)
                }
                return total / 120 * 1000
            }.value
            mark(String(format: "in-app stepper only (paced): %.1f ms/step", bench))
            mark("stage: listing targets")
            let (targets, own) = try await CaptureTargets.load()
            guard let target = targets.first(where: { ($0.info.title ?? "").hasPrefix("AgentTrainer Test Arena") }) else { report.append("FAIL: arena window not found"); return }
            var o = RuntimeOptions()
            o.permissions.mouseMovement = false; o.permissions.mouseButtons = false; o.permissions.scroll = false
            o.pauseOnHumanInput = false
            o.focusGuard = true
            o.useActionHistory = !CommandLine.arguments.contains("--no-history")
            if CommandLine.arguments.contains("--dry") { o.dryRun = true }
            if let j = CommandLine.arguments.firstIndex(of: "--capture-fps"), let f = Int(CommandLine.arguments[j + 1]) { o.captureFPS = f }
            if let j = CommandLine.arguments.firstIndex(of: "--capture-height"), let h = Int(CommandLine.arguments[j + 1]) { o.captureMaxHeight = h }
            if CommandLine.arguments.contains("--no-warm") { o.keepGPUWarm = false }
            let rt = try AgentRuntime(model: model, definition: def, target: target, options: o)
            mark("stage: starting runtime")
            try await rt.start(excluding: own)
            mark("stage: running")
            let start = view.game.score
            try? await Task.sleep(for: .seconds(30))
            let s = rt.currentStats
            rt.stop()
            rt.waitUntilStopped()
            report.append("model \(def.name) \(ckpt), \(def.architecture.stepRateHz) Hz, history \(o.useActionHistory), GPU warm \(o.keepGPUWarm)")
            report.append(String(format: "live: %.1f decisions/s, model step %.1f ms, preprocess %.1f ms, frame age %.1f ms, screen→action %.1f ms, missed ticks %d, steps %d",
                                 s.fps, s.modelMs, s.preprocessMs, s.frameAgeMs, s.endToEndMs, s.droppedTicks, s.steps))
            report.append(String(format: "step time: %.1f ms (steps 50-150), %.1f ms (last 100)", s.earlyStepMs, s.lateStepMs))
            report.append(String(format: "MLX memory: active %.0f MB, cache %.0f MB, peak %.0f MB", Double(MLX.GPU.activeMemory) / 1e6, Double(MLX.GPU.cacheMemory) / 1e6, Double(MLX.GPU.peakMemory) / 1e6))
            report.append("score in 30 s: \(view.game.score - start)")
            if !s.pauseReason.isEmpty { report.append("note: \(s.pauseReason)") }
        } catch {
            report.append("FAIL: \(error.localizedDescription)")
        }
    }
}

/// `--selftest-train <data dir> <dir>`: submits a short training job to the XPC engine, like the Training tab.
@MainActor
enum EngineTrainSelfTest {
    static func runIfRequested(app: AppModel) async {
        guard let i = CommandLine.arguments.firstIndex(of: "--selftest-train"), i + 2 < CommandLine.arguments.count else { return }
        let data = URL(fileURLWithPath: CommandLine.arguments[i + 1]), out = URL(fileURLWithPath: CommandLine.arguments[i + 2])
        try? FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
        var report: [String] = []
        defer {
            try? report.joined(separator: "\n").write(to: out.appendingPathComponent("train-report.txt"), atomically: true, encoding: .utf8)
            NSApp.terminate(nil)
        }
        var def = ModelDefinition.make(.compact, name: "selftest")
        def.training.totalSteps = 20
        def.training.validateEverySteps = 20
        def.architecture.memorySeconds = 4
        // Optional: train a copy of an existing model's definition (speed comparisons).
        if i + 3 < CommandLine.arguments.count, let d = try? ModelPackage.read(URL(fileURLWithPath: CommandLine.arguments[i + 3])) {
            def = d; def.id = UUID(); def.name = "selftest"; def.architectureLocked = false; def.trainedSteps = 0; def.activeCheckpoint = nil
            def.training.totalSteps = 25; def.training.validateEverySteps = 1000
            // --selftest-steps N: a longer run (speed over time, engine priority).
            if let j = CommandLine.arguments.firstIndex(of: "--selftest-steps"), j + 1 < CommandLine.arguments.count, let n = Int(CommandLine.arguments[j + 1]) {
                def.training.totalSteps = n
            }
            report.append("using the definition of \(d.name)")
        }
        let modelURL = out.appendingPathComponent("selftest.atmodel")
        try? FileManager.default.removeItem(at: modelURL)
        do { try ModelPackage.write(def, to: modelURL) } catch { report.append("FAIL: \(error)"); return }
        let recs = LibraryFileSystem(root: data).recordings(in: data, recursive: true).map(\.url)
        let entry = ModelEntry(url: modelURL, definition: def, checkpoints: [])
        app.training.start(model: entry, recordings: Array(recs.prefix(3)))
        let t0 = Date()
        var pausedOnce = false
        while Date().timeIntervalSince(t0) < 600 + 6 * Double(def.training.totalSteps) {
            try? await Task.sleep(for: .seconds(1))
            if let p = app.training.phase, [.finished, .failed, .stopped].contains(p) { break }
            // Exercise pause/resume over XPC once training is under way.
            if !pausedOnce, app.training.phase == .training, (app.training.progress.last?.step ?? 0) >= 3 {
                pausedOnce = true
                let before = app.training.progress.last?.step ?? 0
                app.training.control("pause")
                var sawPaused = false
                for _ in 0 ..< 30 { try? await Task.sleep(for: .seconds(1)); if app.training.phase == .paused { sawPaused = true; break } }
                let during = app.training.progress.last?.step ?? 0
                try? await Task.sleep(for: .seconds(4))
                let after = app.training.progress.last?.step ?? 0
                report.append("pause: phase paused \(sawPaused), steps \(before)→\(during)→\(after) while paused (should not advance)")
                app.training.control("resume")
            }
        }
        report.append("phase: \(app.training.phase?.rawValue ?? "none") · \(app.training.message)")
        if let e = app.training.errorMessage { report.append("error: \(e)") }
        if let p = app.training.progress.last { report.append(String(format: "steps %d, loss %.3f, %.0f frames/s, %.2f s/step", p.step, p.loss, p.framesPerSecond, p.secondsPerStep)) }
        let late = app.training.progress.suffix(10)
        if !late.isEmpty { report.append(String(format: "mean of last %d steps: %.2f s/step", late.count, late.map(\.secondsPerStep).reduce(0, +) / Double(late.count))) }
        if let v = app.training.validation.last { report.append(String(format: "validation key F1 %.2f", v.keyF1)) }
        report.append("checkpoints: \(ModelPackage.checkpointNames(modelURL))")
    }
}

/// `--selftest-label <recording.atrec> <dir>`: Auto Label end to end through the model server in
/// Settings on a copy of a recording (the original is never touched): a drafted description of the
/// footage, then labelling of its first 25 seconds with 3 variations. Writes report.txt and the
/// labelled copy into <dir>.
@MainActor
enum LabelSelfTest {
    static func runIfRequested(app: AppModel) async {
        guard let i = CommandLine.arguments.firstIndex(of: "--selftest-label"), i + 2 < CommandLine.arguments.count else { return }
        let source = URL(fileURLWithPath: CommandLine.arguments[i + 1])
        let out = URL(fileURLWithPath: CommandLine.arguments[i + 2])
        var report: [String] = []
        defer {
            try? report.joined(separator: "\n").write(to: out.appendingPathComponent("report.txt"), atomically: true, encoding: .utf8)
            NSApp.terminate(nil)
        }
        let fm = FileManager.default
        try? fm.createDirectory(at: out, withIntermediateDirectories: true)
        let copy = out.appendingPathComponent("labelled.atrec")
        try? fm.removeItem(at: copy)
        do { try fm.copyItem(at: source, to: copy) } catch { report.append("FAIL: copy: \(error)"); return }
        var ann = RecordingIO.readAnnotations(copy)
        let duration = (try? RecordingIO.readMeta(copy).duration) ?? 0
        ann.segments.removeAll { $0.source == .auto }
        if duration > 25 { ann.excluded.append(TimeRange(start: 25, end: duration + 1)) }
        try? RecordingIO.writeAnnotations(ann, to: copy)

        let labels = app.labels
        await labels.servers.refresh()
        if !labels.servers.ready, labels.servers.canStart(labels.servers.config.kind) {
            let t = Date()
            await labels.servers.start()
            report.append(String(format: "started %@ in %.1f s%@", labels.servers.config.kind.title, Date().timeIntervalSince(t),
                                 labels.servers.startError.map { " (error: \($0))" } ?? ""))
        }
        guard labels.servers.ready else { report.append("FAIL: server \(labels.servers.config.url): \(labels.servers.status)"); return }
        report.append("server: \(labels.servers.config.kind.title) \(labels.servers.config.url) · model \(labels.servers.model)")

        // Drafting notes
        let t0 = Date()
        var drafted: String?
        labels.describe([copy], notes: "") { drafted = $0 }
        while labels.describing, Date().timeIntervalSince(t0) < 300 { try? await Task.sleep(for: .milliseconds(200)) }
        if let e = labels.describeError { report.append("FAIL: describe: \(e)"); return }
        guard let notes = drafted, !notes.isEmpty else { report.append("FAIL: no description"); return }
        report.append(String(format: "described in %.1f s:\n%@", Date().timeIntervalSince(t0), notes))

        // Labelling
        var o = LabelOptions()
        o.variations = 3
        let t2 = Date()
        labels.label([copy], options: o)
        var revisions = 0, sawProgress = false
        while labels.running, Date().timeIntervalSince(t2) < 900 {
            try? await Task.sleep(for: .milliseconds(250))
            revisions = labels.revision(copy)
            if labels.progress.fraction > 0 { sawProgress = true }
        }
        if labels.running { report.append("FAIL: labelling still running after 15 min"); labels.stop(); return }
        if let e = labels.lastError { report.append("FAIL: labelling: \(e)"); return }
        let result = RecordingIO.readAnnotations(copy).segments.filter { $0.source == .auto }
        report.append(String(format: "labelled in %.1f s: %d instructions, %d live updates, progress seen: %@", Date().timeIntervalSince(t2), result.count, revisions, sawProgress ? "yes" : "no"))
        for s in result {
            report.append(String(format: "  %5.1f–%5.1f  %@  (%d variations)", s.start, s.end, s.text, s.variants?.count ?? 0))
            if let ob = s.observation { report.append("      seen: \(ob)") }
            for v in s.variants ?? [] { report.append("      · \(v)") }
        }
        let ok = !result.isEmpty && result.allSatisfy { $0.end <= 25.01 } && result.contains { ($0.variants?.count ?? 0) > 0 } && revisions >= result.count
        report.append(ok ? "PASS" : "FAIL: expected instructions with variations inside the first 25 s, each reported live")
    }
}

/// `--selftest-rl <window title part> <dir> [minutes]`: reinforcement learning end to end in a real
/// game window (e.g. Roblox Studio playing the PadTrainer scene). Creates "RL Pad Walker (test)",
/// plays keyboard-only for the given minutes (default 10), stops and saves, and writes report.txt.
/// Your Run tab settings are restored afterwards.
@MainActor
enum RLSelfTest {
    static func runIfRequested(app: AppModel) async {
        guard let i = CommandLine.arguments.firstIndex(of: "--selftest-rl"), i + 2 < CommandLine.arguments.count else { return }
        let match = CommandLine.arguments[i + 1].lowercased()
        let out = URL(fileURLWithPath: CommandLine.arguments[i + 2])
        let minutes = i + 3 < CommandLine.arguments.count ? Double(CommandLine.arguments[i + 3]) ?? 10 : 10
        try? FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
        var report: [String] = []
        func write() { try? report.joined(separator: "\n").write(to: out.appendingPathComponent("report.txt"), atomically: true, encoding: .utf8) }
        let savedPrefs = app.runner.prefs
        let savedTarget = app.runner.selectedTargetID
        defer {
            app.runner.prefs = savedPrefs
            app.runner.selectedTargetID = savedTarget
            write()
            NSApp.terminate(nil)
        }
        // window
        await app.runner.refreshTargets()
        guard let target = app.runner.targets.filter({ !$0.isDisplay && (($0.info.title ?? "") + " " + ($0.info.appName ?? "")).lowercased().contains(match) })
            .max(by: { $0.frame.width * $0.frame.height < $1.frame.width * $1.frame.height }) else {
            report.append("FAIL: no window matching \"\(match)\" among \(app.runner.targets.count)"); return
        }
        app.runner.selectedTargetID = target.id
        report.append("window: \(target.info.appName ?? "?") — \(target.info.title ?? "?") \(Int(target.frame.width))x\(Int(target.frame.height))")
        // keyboard only: nothing that could click Studio's own interface
        var p = savedPrefs
        p.permissions.mouseMovement = false; p.permissions.mouseButtons = false; p.permissions.scroll = false
        p.focusGuard = true
        app.runner.prefs = p
        // model
        let name = "RL Pad Walker (test)"
        // Only what the pad scene needs: walking and jumping. No chat key, no mouse.
        let keys = ["w", "a", "s", "d", "space"]
        var entry = app.models.models.first { $0.definition.name == name }
        if let e = entry, e.definition.actions.keys != keys {
            app.models.trash(e)
            entry = nil
        }
        if entry == nil {
            var def = ModelDefinition.make(.tiny, name: name)
            def.actions = ActionSpaceConfig(keys: keys, keySlots: 2, pointerEvents: [], pointerSlots: 1)
            def.actions.movesMouse = false
            def.usesInstructions = false
            var r = ReinforcementSettings()
            r.hyperparameters = .forNewModel
            r.hyperparameters.stepsPerUpdate = 1024
            r.hyperparameters.learningRate = 3e-5
            def.reinforcement = r
            entry = app.models.create(def)
        }
        guard let entry else { report.append("FAIL: couldn't create the model"); return }
        report.append("model: \(entry.definition.name), \(entry.definition.architecture.stepRateHz) Hz, \(entry.definition.architecture.frameSize) px, keys \(entry.definition.actions.keys.joined(separator: " "))")
        if let pid = target.processID { NSRunningApplication(processIdentifier: pid)?.activate() }
        try? await Task.sleep(for: .seconds(1.5))
        let rl = app.reinforce
        await rl.start(model: entry)
        let t0 = Date()
        var lastLog = Date.distantPast
        while Date().timeIntervalSince(t0) < minutes * 60 {
            try? await Task.sleep(for: .seconds(1))
            if !rl.isActive, rl.phase == .idle { report.append("stopped early: \(rl.errorMessage ?? "?")"); break }
            if Date().timeIntervalSince(lastLog) > 30 {
                lastLog = Date()
                let s = rl.env
                report.append(String(format: "%4.0f s  %@ · bar %@ · episodes %d · updates %d · avg20 %@ · paused %@", Date().timeIntervalSince(t0), rl.statusLine,
                                     s.phase.rawValue, rl.episodes.count, rl.updates.count, rl.recentAverage.map { String(format: "%.2f", $0) } ?? "-",
                                     rl.isPaused ? "yes" : "no"))
                write()
            }
        }
        rl.stop()
        let t1 = Date()
        while rl.isActive, Date().timeIntervalSince(t1) < 180 { try? await Task.sleep(for: .milliseconds(500)) }
        let eps = rl.episodes
        report.append("episodes: \(eps.count) · successes \(eps.filter { $0.endReason == .success }.count) · failures \(eps.filter { $0.endReason == .failure }.count) · time-ups \(eps.filter { $0.endReason == .timeout }.count)")
        for chunk in stride(from: 0, to: eps.count, by: 20) {
            let part = eps[chunk ..< min(eps.count, chunk + 20)]
            report.append(String(format: "  episodes %d-%d: avg reward %.2f, success %d/%d, avg %.1f s", chunk + 1, chunk + part.count,
                                 part.map(\.reward).reduce(0, +) / Double(part.count), part.filter { $0.endReason == .success }.count, part.count,
                                 part.map(\.seconds).reduce(0, +) / Double(part.count)))
        }
        for u in rl.updates { report.append(String(format: "  update %d: %d episodes, reward %.2f, kl %.4f, clip %.2f, ev %.2f, %.0f s%@", u.update, u.episodes, u.meanReward, u.kl, u.clipFraction, u.explainedVariance, u.seconds, u.valueWarmup ? " (value warm-up)" : "")) }
        if let e = rl.errorMessage { report.append("error: \(e)") }
        report.append(contentsOf: rl.logs.suffix(10).map { "log: \($0)" })
        report.append(eps.isEmpty ? "FAIL: no episodes" : "DONE")
    }
}

/// `--selftest-duplicate <models dir> <dir>`: duplicates every model in a scratch models folder
/// (brain only, then with all autosaves) and checks each copy matches its original byte for byte
/// except the id and name in model.json and the left-out autosaves. Writes duplicate-report.txt.
@MainActor
enum DuplicateSelfTest {
    static func runIfRequested() async {
        guard let i = CommandLine.arguments.firstIndex(of: "--selftest-duplicate"), i + 2 < CommandLine.arguments.count else { return }
        let root = URL(fileURLWithPath: CommandLine.arguments[i + 1]), out = URL(fileURLWithPath: CommandLine.arguments[i + 2])
        try? FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
        var report: [String] = []
        defer {
            try? report.joined(separator: "\n").write(to: out.appendingPathComponent("duplicate-report.txt"), atomically: true, encoding: .utf8)
            NSApp.terminate(nil)
        }
        let store = ModelStore(root: root)
        for original in store.models where !original.definition.name.hasSuffix(" copy") {
            for all in [false, true] {
                let skipped = all ? [] : store.extraAutosaves(original)
                guard let copy = await store.duplicate(original, allCheckpoints: all) else { report.append("FAIL \(original.definition.name): \(store.lastError ?? "?")"); continue }
                var a = original.definition, b = copy.definition
                let sameDef = b.name == a.name + " copy" && b.id != a.id && { a.id = b.id; a.name = b.name; return a == b }()
                let files = Self.files(original.url).filter { f in !skipped.contains { f.hasPrefix("checkpoints/\($0)/") } && f != ModelPackage.definition }
                let copied = Self.files(copy.url).filter { $0 != ModelPackage.definition }
                let mismatched = files.filter { f in
                    FileManager.default.contentsEqual(atPath: original.url.appendingPathComponent(f).path, andPath: copy.url.appendingPathComponent(f).path) == false
                }
                let onTop = store.models.first?.id == copy.id
                let ok = sameDef && Set(files) == Set(copied) && mismatched.isEmpty && onTop
                report.append("\(ok ? "PASS" : "FAIL") on top: \(onTop), \(original.definition.name) \(all ? "with all autosaves" : "brain only"): checkpoints \(original.checkpoints) -> \(copy.checkpoints), \(copied.count) files identical, definition same except id/name: \(sameDef)\(mismatched.isEmpty ? "" : ", differ: \(mismatched)")\(Set(files) == Set(copied) ? "" : ", file sets differ")")
                try? FileManager.default.removeItem(at: copy.url); store.refresh()
            }
        }
        // Dragging: move the last model to the top, then the second to the bottom; a fresh store
        // (the next launch) must read the same order back.
        if store.models.count >= 2 {
            let before = store.models.map(\.definition.name)
            store.move(store.models.last!.id, to: store.models.first!.id)
            store.move(store.models[1].id, to: store.models.last!.id)
            let after = store.models.map(\.definition.name)
            let reread = ModelStore(root: root).models.map(\.definition.name)
            let expected = { var a = before; a.insert(a.removeLast(), at: 0); a.append(a.remove(at: 1)); return a }()
            report.append("\(after == expected && reread == after ? "PASS" : "FAIL") move: \(before) -> \(after), next launch reads \(reread)")
        }
    }

    private static func files(_ root: URL) -> [String] {
        let e = FileManager.default.enumerator(at: root, includingPropertiesForKeys: [.isRegularFileKey])
        var r: [String] = []
        while let u = e?.nextObject() as? URL {
            if (try? u.resourceValues(forKeys: [.isRegularFileKey]))?.isRegularFile == true {
                r.append(String(u.path.dropFirst(root.path.count + 1)))
            }
        }
        return r.sorted()
    }
}
