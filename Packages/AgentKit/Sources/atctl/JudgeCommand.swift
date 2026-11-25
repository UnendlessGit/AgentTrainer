import ATCapture
import ATCore
import ATRuntime
import Foundation

/// `atctl judge-test <model.atmodel> <recordings folder> <scratch dir> [max recordings]`: trains a
/// Judge on copies (model and recordings are copied to the scratch dir, nothing original changes).
/// Synthetic marks: holding D (steer right) is "good", holding A (steer left) is "bad", so the
/// Judge must learn it from the picture (the road bending). Then scores a held-out recording.
enum JudgeCommand {
    static func run(_ args: [String]) throws {
        guard args.count >= 3 else { print("usage: atctl judge-test <model.atmodel> <recordings folder> <scratch dir> [max]"); exit(1) }
        let model = URL(fileURLWithPath: args[0]), folder = URL(fileURLWithPath: args[1]), out = URL(fileURLWithPath: args[2])
        let maxRecs = args.count > 3 ? Int(args[3]) ?? 10 : 10
        let fm = FileManager.default
        try? fm.removeItem(at: out)
        try fm.createDirectory(at: out, withIntermediateDirectories: true)
        // the model: definition and its active (or newest) checkpoint
        let def = try ModelPackage.read(model)
        let names = ModelPackage.checkpointNames(model)
        guard let ck = def.activeCheckpoint.flatMap({ names.contains($0) ? $0 : nil }) ?? names.last else { print("untrained model"); exit(1) }
        let mcopy = out.appendingPathComponent("model.atmodel")
        try fm.createDirectory(at: mcopy.appendingPathComponent(ModelPackage.checkpoints), withIntermediateDirectories: true)
        try fm.copyItem(at: model.appendingPathComponent("model.json"), to: mcopy.appendingPathComponent("model.json"))
        try fm.copyItem(at: model.appendingPathComponent(ModelPackage.checkpoints).appendingPathComponent(ck),
                        to: mcopy.appendingPathComponent(ModelPackage.checkpoints).appendingPathComponent(ck))
        // the recordings, longest first, without their videos; synthetic marks from A / D
        let all = try fm.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil).filter { $0.pathExtension == RecordingPackage.fileExtension }
        let picked = all.compactMap { u -> (URL, Double)? in (try? RecordingIO.readMeta(u)).map { (u, $0.duration) } }.sorted { $0.1 > $1.1 }.prefix(maxRecs)
        var copies: [URL] = []
        var held: URL?
        for (i, (u, _)) in picked.enumerated() {
            let c = out.appendingPathComponent("rec-\(i).atrec")
            try fm.createDirectory(at: c, withIntermediateDirectories: true)
            for f in try fm.contentsOfDirectory(atPath: u.path) where f != RecordingPackage.video && f != RecordingPackage.viewsFolder {
                try fm.copyItem(at: u.appendingPathComponent(f), to: c.appendingPathComponent(f))
            }
            let meta = try RecordingIO.readMeta(c)
            let steps = TimelineBuilder.build(frames: try RecordingIO.readFrames(c), events: try RecordingIO.readEvents(c), meta: meta, annotations: RecordingAnnotations(), rateHz: 10)
            var ann = RecordingAnnotations()
            var run: (FeedbackMark.Kind, Double)?
            let points = steps.map { ($0.time, $0.action.keys) } + [(meta.duration, Set<String>())]
            for (time, keys) in points {
                let k: FeedbackMark.Kind? = keys.contains("d") && !keys.contains("a") ? .good : keys.contains("a") && !keys.contains("d") ? .bad : nil
                if let r = run, r.0 != k {
                    if time - r.1 >= 0.3 { ann.addFeedback(FeedbackMark(start: r.1, end: time, kind: r.0, source: .painted)) }
                    run = nil
                }
                if run == nil, let k { run = (k, time) }
            }
            try RecordingIO.writeAnnotations(ann, to: c)
            let t = ann.feedbackSeconds
            print(String(format: "rec-%d %@ · %.0f s · good %.0f s · bad %.0f s", i, meta.name, meta.duration, t.good, t.bad))
            if i == picked.count - 1 { held = c } else { copies.append(c) }
        }
        let t0 = Date()
        let info = try JudgeTrainer.train(modelURL: mcopy, recordings: copies, cacheRoot: out.appendingPathComponent("cache"),
                                          seesActions: ProcessInfo.processInfo.environment["JUDGE_ACTIONS"] != nil) { p in
            if Int(p.fraction * 100) % 10 == 0 { print(String(format: "  %3.0f%% %@", p.fraction * 100, p.status)) }
        }
        print(String(format: "JUDGE: trained in %.0f s · %d steps · good recall %@ · bad recall %@ · false alarms %@ · score %@",
                     Date().timeIntervalSince(t0), info.steps, pct(info.goodRecall), pct(info.badRecall), pct(info.falseAlarms), pct(info.score)))
        // a recording it never saw: does its verdict follow the marks?
        if let h = held {
            let t1 = Date()
            let (rate, scores) = try JudgeReview.scores(modelURL: mcopy, recording: h, cacheRoot: out.appendingPathComponent("cache"))
            let ann = RecordingIO.readAnnotations(h)
            var right = [0, 0, 0], seen = [0, 0, 0]
            for (k, s) in scores.enumerated() {
                let truth = ann.feedback(at: Double(k) / rate)
                let c = truth == .bad ? 0 : truth == .good ? 2 : 1
                seen[c] += 1
                let p = s > 0.25 ? 2 : s < -0.25 ? 0 : 1
                if p == c { right[c] += 1 }
            }
            print(String(format: "UNSEEN RECORDING: %d moments scored in %.1f s · good caught %d/%d · bad caught %d/%d · neutral kept neutral %d/%d",
                         scores.count, Date().timeIntervalSince(t1), right[2], seen[2], right[0], seen[0], right[1], seen[1]))
        }
    }

    static func pct(_ v: Double?) -> String { v.map { "\(Int(($0 * 100).rounded()))%" } ?? "–" }
}

enum JudgeReviewCommand {
    static func run(_ args: [String]) throws {
        let (rate, s) = try JudgeReview.scores(modelURL: URL(fileURLWithPath: args[0]), recording: URL(fileURLWithPath: args[1]), cacheRoot: URL(fileURLWithPath: args[2]))
        print("rate \(rate) · \(s.count) scores · min \(s.min() ?? 0) max \(s.max() ?? 0)")
    }
}
