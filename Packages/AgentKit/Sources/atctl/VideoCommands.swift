import ATCapture
import ATCore
import ATRuntime
import Foundation

/// Videos without input: import them, and guess their inputs with a labeller model.
enum VideoCommands {
    /// atctl import-video --file video.mp4 [--file …] --into <folder>
    static func importVideos(_ args: [String]) throws {
        let o = Options(args)
        let files = args.indices.filter { args[$0] == "--file" && $0 + 1 < args.count }.map { URL(fileURLWithPath: args[$0 + 1]) }
        guard !files.isEmpty, let into = o.value("--into") else { throw CLIError("Give --file and --into") }
        let folder = URL(fileURLWithPath: into, isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        for f in files {
            let pkg = try VideoImporter.importVideo(f, into: folder)
            let meta = try RecordingIO.readMeta(pkg)
            print(String(format: "%@: %d × %d, %d fps, %.0f s, %d frames → %@", f.lastPathComponent, meta.captureWidth, meta.captureHeight,
                         meta.captureFPS, meta.duration, meta.frameCount, pkg.lastPathComponent))
        }
    }

    /// atctl pseudo-label --model labeller.atmodel --dir <folder of video-only recordings> [--truth <folder>]
    /// --truth: the same videos' original recordings (matched by name), to score the guesses.
    static func label(_ args: [String]) throws {
        let o = Options(args)
        guard let m = o.value("--model"), let d = o.value("--dir") else { throw CLIError("Give --model and --dir") }
        let model = URL(fileURLWithPath: m), dir = URL(fileURLWithPath: d, isDirectory: true)
        let recs = LibraryFileSystem(root: dir).recordings(in: dir, recursive: false).map(\.url)
            .filter { (try? RecordingIO.readMeta($0))?.isVideoOnly == true }
        guard !recs.isEmpty else { throw CLIError("No imported videos in \(d)") }
        let truth = o.value("--truth").map { URL(fileURLWithPath: $0, isDirectory: true) }
        var agreeSum = 0.0, agreeN = 0
        for r in recs {
            let t0 = Date()
            let res = try PseudoLabeller.label(recording: r, modelURL: model, cacheRoot: AppPaths.standard.cacheRoot)
            var line = String(format: "%@: %d steps, %.0f%% confident, keys/buttons held in %.0f%% of steps (%.0f s)", r.lastPathComponent, res.steps,
                              res.info.confidentShare * 100, res.activeShare * 100, Date().timeIntervalSince(t0))
            if let truth, let a = try? agreement(video: r, original: truth.appendingPathComponent(r.lastPathComponent), model: model) {
                line += String(format: " · matches the real inputs on %.1f%% of steps", a * 100)
                agreeSum += a; agreeN += 1
            }
            print(line)
        }
        if agreeN > 0 { print(String(format: "mean agreement with the real inputs: %.1f%%", agreeSum / Double(agreeN) * 100)) }
    }

    /// Share of steps where the guessed held keys equal the recording's real ones (keys the model knows).
    static func agreement(video: URL, original: URL, model: URL) throws -> Double {
        let def = try ModelPackage.read(model)
        let rate = def.architecture.stepRateHz, allowed = Set(def.actions.keys)
        let vm = try RecordingIO.readMeta(video), om = try RecordingIO.readMeta(original)
        guard let guessed = try RecordingIO.readTrainingEvents(video, meta: vm) else { return 0 }
        let a = TimelineBuilder.build(frames: try RecordingIO.readFrames(video), events: guessed, meta: vm, annotations: RecordingAnnotations(), rateHz: rate)
        let b = TimelineBuilder.build(frames: try RecordingIO.readFrames(original), events: try RecordingIO.readEvents(original), meta: om,
                                      annotations: RecordingAnnotations(), rateHz: rate)
        let n = min(a.count, b.count)
        guard n > 0 else { return 0 }
        return Double((0 ..< n).filter { a[$0].action.keys.intersection(allowed) == b[$0].action.keys.intersection(allowed) }.count) / Double(n)
    }
}

/// atctl proxy-check --recording r.atrec [--size 192]: the recording's own proxy vs one rebuilt from
/// its video (what models of other sizes train on): mean difference per channel, and frame alignment.
enum ProxyCheckCommand {
    static func run(_ args: [String]) throws {
        let o = Options(args)
        guard let r = o.value("--recording") else { throw CLIError("Give --recording") }
        let rec = URL(fileURLWithPath: r), size = o.int("--size", 192)
        let own = try ProxyReader(url: rec.appendingPathComponent(RecordingPackage.proxy(size: size)))
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("proxycheck-\(UUID().uuidString).atproxy")
        defer { try? FileManager.default.removeItem(at: tmp) }
        try ProxyBuilder.build(recording: rec, size: size, to: tmp)
        let rebuilt = try ProxyReader(url: tmp)
        print("frames: own \(own.frameCount), rebuilt \(rebuilt.frameCount)")
        // which rebuilt frame matches each own frame best (−6 ... +6)
        func diff(_ i: Int, _ j: Int) throws -> Double {
            let a = [UInt8](try own.frame(i)), b = [UInt8](try rebuilt.frame(j))
            var s = 0.0
            for p in stride(from: 0, to: a.count, by: 7) { s += abs(Double(a[p]) - Double(b[p])) }
            return s / Double(a.count / 7)
        }
        var offsets: [Int: Int] = [:]
        for i in stride(from: 10, to: min(own.frameCount, rebuilt.frameCount) - 10, by: max(1, own.frameCount / 60)) {
            var best = (0, Double.infinity)
            for k in -6 ... 6 { let d = try diff(i, i + k); if d < best.1 { best = (k, d) } }
            offsets[best.0, default: 0] += 1
        }
        print("best-matching offset (rebuilt − own) over 60 frames:", offsets.sorted { $0.key < $1.key }.map { "\($0.key): \($0.value)" }.joined(separator: ", "))
        for i in [0, own.frameCount / 3, own.frameCount / 2, own.frameCount - 1] where i < min(own.frameCount, rebuilt.frameCount) {
            let a = [UInt8](try own.frame(i)), b = [UInt8](try rebuilt.frame(i))
            var d = [0.0, 0.0, 0.0], swapped = 0.0, shifted = 0.0
            for p in stride(from: 0, to: a.count, by: 3) {
                for c in 0 ..< 3 { d[c] += abs(Double(a[p + c]) - Double(b[p + c])) }
                swapped += abs(Double(a[p]) - Double(b[p + 2])) + abs(Double(a[p + 2]) - Double(b[p]))
            }
            if i + 1 < rebuilt.frameCount {
                let c = [UInt8](try rebuilt.frame(i + 1))
                for p in 0 ..< a.count { shifted += abs(Double(a[p]) - Double(c[p])) }
            }
            let px = Double(a.count / 3)
            print(String(format: "frame %d: |R| %.1f |G| %.1f |B| %.1f · R↔B swapped %.1f · vs next rebuilt frame %.1f · mean own %.0f rebuilt %.0f", i,
                         d[0] / px, d[1] / px, d[2] / px, swapped / (2 * px), shifted / (3 * px),
                         a.map(Double.init).reduce(0, +) / Double(a.count), b.map(Double.init).reduce(0, +) / Double(b.count)))
        }
    }
}
