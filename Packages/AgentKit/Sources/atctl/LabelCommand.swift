import ATCore
import ATLanguage
import Foundation

/// atctl label <recording.atrec> [--server http://127.0.0.1:8000] [--kind splash|lmStudio|ollama|custom]
///                                [--model <id>] [--detail fine|normal|broad] [--variations 5] [--check]
///                                [--notes "what the footage is"] [--seconds 60] [--fps 2] [--write]
/// Labels through a model server and prints what it writes, with timings. Writes the recording
/// only with --write.
enum LabelCommand {
    static func run(_ args: [String]) throws {
        let o = Options(args)
        guard let path = args.first, !path.hasPrefix("--") else {
            print("usage: atctl label <recording.atrec> [--server URL] [--model ID] [--write]"); return
        }
        var config = LabelServerConfig(kind: LabelServerConfig.Kind(rawValue: o.value("--kind") ?? "") ?? .splash)
        if let s = o.value("--server") { config.url = s }
        config.model = o.value("--model") ?? ""
        let url = URL(fileURLWithPath: path)
        var opts = AutoLabelOptions()
        opts.detail = LabelDetail(rawValue: o.value("--detail") ?? "") ?? .normal
        opts.variations = o.int("--variations", 5)
        opts.doubleCheck = o.flag("--check")
        opts.notes = o.value("--notes") ?? ""
        opts.framesPerSecond = o.double("--fps", opts.framesPerSecond)
        let limit = o.double("--seconds", .infinity)

        let done = DispatchSemaphore(value: 0)
        nonisolated(unsafe) var failure: Error?
        Task {
            defer { done.signal() }
            do {
                let client = LabelServerClient(config)
                if config.model.isEmpty {
                    let models = try await client.models()
                    guard let m = models.first(where: { $0.vision != false }) else { throw LabelServerError.noModel }
                    config.model = m.id
                }
                print("server \(config.url) · model \(config.model)")
                let labeler = AutoLabeler(client: LabelServerClient(config))

                // Labels only the first `--seconds` by leaving the rest out.
                var scratch = url
                if limit.isFinite, let meta = try? RecordingIO.readMeta(url), meta.duration > limit {
                    scratch = FileManager.default.temporaryDirectory.appendingPathComponent("label-\(UUID().uuidString).atrec")
                    try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
                    for f in try FileManager.default.contentsOfDirectory(atPath: url.path) where f != RecordingPackage.annotations {
                        try FileManager.default.createSymbolicLink(at: scratch.appendingPathComponent(f), withDestinationURL: url.appendingPathComponent(f))
                    }
                    var ann = RecordingIO.readAnnotations(url)
                    ann.excluded.append(TimeRange(start: limit, end: meta.duration + 1))
                    try RecordingIO.writeAnnotations(ann, to: scratch)
                }
                defer { if scratch != url { try? FileManager.default.removeItem(at: scratch) } }

                let t1 = Date()
                let segs = try await labeler.label(recording: scratch, options: opts, progress: { p in
                    print(String(format: "  %3.0f%% %@%@", p.fraction * 100, p.status, p.clipSeconds.map { String(format: " (last clip %.1f s)", $0) } ?? ""))
                }, onSegment: { s in
                    print(String(format: "  %5.1f–%5.1f  %@", s.start, s.end, s.text))
                    if let ob = s.observation { print("      seen: \(ob)") }
                    for v in s.variants ?? [] { print("      · \(v)") }
                })
                print(String(format: "labelled %d instructions in %.1f s", segs.count, Date().timeIntervalSince(t1)))
                if o.flag("--write") {
                    var ann = RecordingIO.readAnnotations(url)
                    ann.segments.removeAll { $0.source == .auto }
                    ann.segments = (ann.segments + segs).sorted { $0.start < $1.start }
                    try RecordingIO.writeAnnotations(ann, to: url)
                    print("written to \(url.lastPathComponent)")
                }
            } catch { failure = error }
        }
        done.wait()
        if let failure { throw failure }
    }
}
