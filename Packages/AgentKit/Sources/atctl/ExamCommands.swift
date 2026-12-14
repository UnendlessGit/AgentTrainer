import ATCapture
import ATCore
import ATLanguage
import ATRuntime
import ATTraining
import CoreGraphics
import Foundation
import ImageIO

enum ExamCommands {
    /// atctl arena-check --mode drive [--seconds 60] [--episodes 5] [--rate 30] [--png <file>]
    /// Scripted expert vs random input on the exam seeds (no model): checks a game is winnable,
    /// that the expert rarely fails, and that random play is clearly worse.
    static func arenaCheck(_ args: [String]) throws {
        let o = Options(args)
        let mode = try arenaMode(o)
        let rate = o.int("--rate", 30), seconds = o.double("--seconds", 60)
        let n = Int(seconds * Double(rate))
        for e in 0 ..< o.int("--episodes", 5) {
            let seed = UInt64(50_000 + e)
            let expert = ArenaGame(mode: mode, seed: seed)
            var pressed = 0
            for k in 0 ..< n {
                let a = expert.expertAction()
                if o.flag("--trace"), e == 0, k % 15 == 0 { print("  t=\(k) \(a.keys.sorted()) \(expert.debugState)") }
                if !a.keys.isEmpty { pressed += 1 }
                expert.step(a, dt: 1 / Double(rate))
            }
            let random = ArenaGame(mode: mode, seed: seed)
            var rng = SplitMix64(seed &+ 99)
            for _ in 0 ..< n {
                var a = TimestepAction()
                a.keys = Set(mode.keys.filter { _ in rng.next() % 3 == 0 })
                random.step(a, dt: 1 / Double(rate))
            }
            print("seed \(seed): expert \(expert.score) (failures \(expert.failures), keys down \(pressed * 100 / max(n, 1))% of steps) · random \(random.score) (failures \(random.failures))")
        }
        if let png = o.value("--png") {
            let g = ArenaGame(mode: mode, seed: 50_000)
            for _ in 0 ..< Int(o.double("--png-at", 3) * Double(rate)) { g.step(g.expertAction(), dt: 1 / Double(rate)) }
            let size = 480
            let ctx = CGContext(data: nil, width: size, height: size, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)!
            g.render(ctx, width: CGFloat(size), height: CGFloat(size))
            let dest = CGImageDestinationCreateWithURL(URL(fileURLWithPath: png) as CFURL, "public.png" as CFString, 1, nil)!
            CGImageDestinationAddImage(dest, ctx.makeImage()!, nil)
            CGImageDestinationFinalize(dest)
            print("wrote \(png)")
        }
    }

    /// atctl exam --model m.atmodel --mode drive [--episodes 10] [--seconds 60] [--checkpoint X]
    ///            [--temperature 1] [--history] [--write]
    static func arena(_ args: [String]) throws {
        let o = Options(args)
        let url = URL(fileURLWithPath: o.value("--model") ?? "model.atmodel")
        let mode = try arenaMode(o)
        var s = ExamSettings()
        s.episodes = o.int("--episodes", s.episodes)
        s.seconds = o.double("--seconds", s.seconds)
        s.temperature = o.double("--temperature", s.temperature)
        s.useActionHistory = o.flag("--history")
        let enc = LanguageModels.instructionEncoder(pretrainedRoot: AppPaths.standard.pretrainedRoot)
        let t0 = Date()
        let r = try ArenaExam.run(modelURL: url, checkpoint: o.value("--checkpoint"), mode: mode, settings: s, encoder: enc) { done, all in
            print("  episode \(done)/\(all)")
        }
        for e in r.episodes {
            print(String(format: "seed %llu: model %.0f (failures %d) · expert %.0f · random %.0f", e.seed ?? 0, e.score, e.failures, e.expertScore ?? 0, e.randomScore ?? 0))
        }
        print(summary(r) + String(format: " · %.0f s", Date().timeIntervalSince(t0)))
        if o.flag("--write") { try ExamLog.append(r, model: url); print("saved to \(url.lastPathComponent)/\(ExamLog.file)") }
    }

    /// atctl benchmark --model m.atmodel --folder "Freerunning" [--folder …] [--dir /any/folder …] [--checkpoint X] [--clips 64] [--write]
    /// Offline exam on held-out Library recordings (only read; see TrainingSplit.examRecordings).
    static func recordings(_ args: [String]) throws {
        let o = Options(args)
        let url = URL(fileURLWithPath: o.value("--model") ?? "model.atmodel")
        let folders = args.indices.filter { args[$0] == "--folder" && $0 + 1 < args.count }.map { args[$0 + 1] }
        let dirs = args.indices.filter { args[$0] == "--dir" && $0 + 1 < args.count }.map { args[$0 + 1] }
        guard !folders.isEmpty || !dirs.isEmpty else { throw CLIError("Give at least one --folder (relative to the Library) or --dir (any folder of recordings).") }
        let def = try ModelPackage.read(url)
        let paths = AppPaths.standard
        let fs = LibraryFileSystem(root: paths.libraryRoot)
        func recs(_ key: String) -> [URL] {
            fs.recordings(in: key.isEmpty ? paths.libraryRoot : paths.libraryRoot.appendingPathComponent(key, isDirectory: true), recursive: false).map(\.url)
        }
        let modelRecs: [URL]? = def.dataFolders.map { Set($0).sorted().flatMap(recs) }
        var heldOut: [URL] = [], all: [URL] = []
        for f in folders {
            let r = recs(f)
            guard !r.isEmpty else { throw CLIError("No recordings in Library/\(f)") }
            let trained = def.dataFolders?.contains(f) == true
            let h = TrainingSplit.examRecordings(folder: r, modelFolders: trained ? modelRecs : nil,
                                                  fraction: def.training.validationFraction, seed: def.training.seed)
            print("\(f): \(r.count) recordings, scoring \(h.count) \(trained ? "this model held out" : "(default held-out share; the model never trained on this folder)")")
            heldOut += h; all += r
        }
        for d in dirs {
            let r = fs.recordings(in: URL(fileURLWithPath: d, isDirectory: true), recursive: false).map(\.url)
            guard !r.isEmpty else { throw CLIError("No recordings in \(d)") }
            let h = TrainingSplit.examRecordings(folder: r, modelFolders: nil, fraction: def.training.validationFraction, seed: def.training.seed)
            print("\(d): \(r.count) recordings, scoring \(h.count)")
            heldOut += h; all += r
        }
        var s = ExamSettings()
        s.maxClips = o.int("--clips", s.maxClips)
        let t0 = Date()
        let r = try RecordingExam.run(modelURL: url, checkpoint: o.value("--checkpoint"), folders: folders, heldOut: heldOut, frequencyRecordings: all,
                                      settings: s, cacheRoot: paths.cacheRoot,
                                      encoderFactory: { LanguageModels.instructionEncoder(pretrainedRoot: paths.pretrainedRoot) },
                                      log: { print("· \($0)") })
        print(summary(r) + String(format: " · %.0f s", Date().timeIntervalSince(t0)))
        if o.flag("--write") { try ExamLog.append(r, model: url); print("saved to \(url.lastPathComponent)/\(ExamLog.file)") }
    }

    /// atctl leaderboard [--models <folder>]: every saved exam, grouped by what was examined.
    static func leaderboard(_ args: [String]) throws {
        let o = Options(args)
        let root = o.value("--models").map { URL(fileURLWithPath: $0) } ?? AppPaths.standard.modelsRoot
        let models = ((try? FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: nil)) ?? [])
            .filter { $0.pathExtension == ModelPackage.fileExtension }
        let records = models.flatMap { ExamLog.read(model: $0) }
        for (key, group) in Dictionary(grouping: records, by: { $0.kind.key }).sorted(by: { $0.key < $1.key }) {
            print("\n\(key)")
            for r in group.sorted(by: { ($0.headline ?? -.infinity) > ($1.headline ?? -.infinity) }) {
                print("  \(r.modelName) [\(r.checkpoint)] " + summary(r))
            }
        }
    }

    static func summary(_ r: ExamRecord) -> String {
        if let m = r.offline {
            var s = String(format: "loss %.3f (history hidden +%.3f) · keyF1 %.2f · causality %.3f", m.loss ?? 0, m.historyReliance ?? 0, m.keyF1, m.causality ?? 0)
            if let v = m.onsetErrorMs { s += String(format: " · onset ±%.0f ms", v) }
            if let v = m.missedPresses { s += String(format: " · missed %.0f%%", v * 100) }
            if let v = m.holdErrorMs { s += String(format: " · hold ±%.0f ms", v) }
            if let v = m.mouseErrorPointsPerSecond { s += String(format: " · mouse err %.0f pt/s", v) }
            if let v = m.mouseJerkRatio { s += String(format: " · jerk ×%.2f", v) }
            return s + " · \(m.clips) clips"
        }
        var s = String(format: "score %.2f ± %.2f · failures %.2f", r.meanScore, r.scoreStandardError, r.meanFailures)
        if let rel = r.relativeToExpert { s += String(format: " · %.0f%% ± %.0f%% of expert", rel * 100, (r.relativeStandardError ?? 0) * 100) }
        if let sr = r.successRate { s += String(format: " · success %.0f%%", sr * 100) }
        return s + " · \(r.episodes.count) episodes"
    }

    static func arenaMode(_ o: Options) throws -> ArenaGame.Mode {
        let raw = o.value("--mode") ?? "chase"
        guard let m = ArenaGame.Mode(rawValue: raw) else {
            throw CLIError("Unknown --mode \(raw); one of \(ArenaGame.Mode.allCases.map(\.rawValue).joined(separator: ", "))")
        }
        return m
    }
}

struct CLIError: LocalizedError {
    let message: String
    init(_ m: String) { message = m }
    var errorDescription: String? { message }
}
