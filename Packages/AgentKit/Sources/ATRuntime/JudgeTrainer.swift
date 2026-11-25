import ATCapture
import ATCore
import ATModel
import Foundation
import MLX
import MLXNN
import MLXOptimizers

/// Trains a model's Judge from the good and bad marks in recordings.
///
/// It copies the model's current vision stem (frozen), looks at each marked recording at about 10
/// frames a second, and learns to tell good, bad and neutral (unmarked) moments apart from the last
/// second of frames. The last 15% of each recording is held out to check it; the best check is kept.
public enum JudgeTrainer {
    public struct Progress: Sendable {
        public var fraction: Double
        public var status: String
    }

    public enum TrainError: Error, LocalizedError {
        case noMarks, tooFew(good: Double, bad: Double)
        public var errorDescription: String? {
            switch self {
            case .noMarks: "None of these recordings have good or bad marks yet. Mark some (reward / punish while recording, or G and B in the Library), then train the Judge."
            case .tooFew(let g, let b): "Not enough marked moments yet (\(String(format: "%.1f", g)) s good, \(String(format: "%.1f", b)) s bad). Mark at least a few seconds of good or bad."
            }
        }
    }

    /// Frames of context (at about 10 a second).
    public static let context = 8

    public static func train(modelURL: URL, recordings: [URL], cacheRoot: URL, seesActions: Bool = false, cancelled: @Sendable () -> Bool = { false },
                             progress: @Sendable (Progress) -> Void = { _ in }) throws -> JudgeInfo {
        let started = Date()
        let (policy, def, ckpt) = try ModelLoader.load(modelURL, fp32: true)
        let a = def.architecture
        let every = max(1, Int((Double(a.stepRateHz) / 10).rounded()))
        let hz = Double(a.stepRateHz) / Double(every)
        let actionDim = seesActions ? def.actions.judgeFeatureCount : 0
        let judge = JudgeModel(frameSize: a.frameSize, context: context, grayscale: a.grayscale, actionDim: actionDim)
        judge.copyStem(from: policy)
        judge.train(false)

        // 1. Which recordings, and their marks
        struct Rec { let url: URL; let meta: RecordingMeta; let frames: [FrameRecord]; let ann: RecordingAnnotations }
        var recs: [Rec] = []
        for url in recordings {
            let ann = RecordingIO.readAnnotations(url)
            guard !ann.feedback.isEmpty, let meta = try? RecordingIO.readMeta(url), let frames = try? RecordingIO.readFrames(url), frames.count > 10 else { continue }
            recs.append(Rec(url: url, meta: meta, frames: frames, ann: ann))
        }
        guard !recs.isEmpty else { throw TrainError.noMarks }
        let marked = recs.reduce((0.0, 0.0)) { acc, r in let s = r.ann.feedbackSeconds; return (acc.0 + s.good, acc.1 + s.bad) }
        guard marked.0 + marked.1 >= 2 else { throw TrainError.tooFew(good: marked.0, bad: marked.1) }

        // 2. Features for every sampled moment (pooled stem grid, fp16 to keep memory small)
        var feats: [MLXArray] = []      // one [n, p, p, C] block per recording
        var actionRows: [Float] = []    // [rows, actionDim]: what was pressed at each moment
        var offsets: [Int] = []         // first row of each recording
        var samples: [Sample] = []
        var rows = 0
        let totalSeconds = recs.reduce(0) { $0 + $1.meta.duration }
        var doneSeconds = 0.0
        for r in recs {
            if cancelled() { throw CancellationError() }
            let proxy = try MindMapBuilder.proxyURL(r.url, meta: r.meta, size: a.frameSize, cacheRoot: cacheRoot) { s in
                progress(Progress(fraction: 0.6 * doneSeconds / max(totalSeconds, 1), status: s))
            }
            let reader = try ProxyReader(url: proxy)
            let t0 = r.frames[0].timeNs
            let n = Int(r.meta.duration * hz)
            guard n > context else { continue }
            var frameIdx: [Int] = []
            var f = 0
            for k in 0 ..< n {
                let t = Int64(Double(k) / hz * 1e9) + t0
                while f + 1 < r.frames.count, r.frames[f + 1].timeNs <= t { f += 1 }
                frameIdx.append(min(f, reader.frameCount - 1))
            }
            var block: [MLXArray] = []
            let batch = 64
            for s in stride(from: 0, to: n, by: batch) {
                if cancelled() { throw CancellationError() }
                let idx = Array(frameIdx[s ..< min(n, s + batch)])
                var data = Data(capacity: idx.count * reader.frameBytes)
                for i in idx { data.append(try reader.frame(i)) }
                let x = judge.features(MLXArray(data, [idx.count, reader.height, reader.width, 3], dtype: .uint8)).asType(.float16)
                eval(x)
                block.append(x)
                doneSeconds += Double(idx.count) / hz
                progress(Progress(fraction: 0.6 * doneSeconds / max(totalSeconds, 1), status: "Looking at \(r.meta.name)"))
            }
            feats.append(concatenated(block, axis: 0))
            offsets.append(rows)
            if actionDim > 0 {
                actionRows += actionFeatures(recording: r.url, meta: r.meta, frames: r.frames, space: def.actions, rate: a.stepRateHz, hz: hz, count: n)
            }
            // held out: every 6th stretch of 4 s (spread over the recording, not just its end)
            let heldBlock = max(1, Int(4 * hz))
            for k in 0 ..< n {
                let isValidation = (k / heldBlock) % 6 == 5
                let t = Double(k) / hz
                if r.ann.excluded.contains(where: { $0.contains(t) }) { continue }
                let label: Int = switch r.ann.feedback(at: t) { case .bad: 0; case .good: 2; case nil: 1 }
                samples.append(Sample(row: rows + k, first: rows, label: label, validation: isValidation))
            }
            rows += n
            MLX.GPU.clearCache()
        }
        let all = concatenated(feats, axis: 0)
        eval(all)
        feats = []
        let allActions = actionDim > 0 ? MLXArray(actionRows, [rows, actionDim]) : nil

        // 3. Training samples: every marked moment, neutral ones thinned out to keep the classes balanced
        var train = samples.filter { !$0.validation }
        let valid = samples.filter(\.validation)
        let markedCount = train.filter { $0.label != 1 }.count
        let neutral = train.filter { $0.label == 1 }
        if neutral.count > markedCount * 4, markedCount > 0 {
            train = train.filter { $0.label != 1 } + Array(neutral.shuffled().prefix(markedCount * 4))
        }
        guard train.contains(where: { $0.label != 1 }) else { throw TrainError.tooFew(good: marked.0, bad: marked.1) }
        var counts = [0, 0, 0]
        for s in train { counts[s.label] += 1 }
        // class weights: rarer classes count more (capped)
        let total = Float(train.count)
        let classWeights = MLXArray((0 ..< 3).map { c in counts[c] == 0 ? 0 : min(8, total / (3 * Float(counts[c]))) })

        func windows(_ batch: [Sample], jitter: Bool) -> (MLXArray, MLXArray?) {
            var idx: [Int32] = []
            for s in batch {
                let shift = jitter ? Int.random(in: -1 ... 1) : 0
                let end = max(s.first, min(s.row + shift, s.row))
                for j in stride(from: context - 1, through: 0, by: -1) { idx.append(Int32(max(s.first, end - j))) }
            }
            let ix = MLXArray(idx)
            let x = all[ix].reshaped(batch.count, context, all.dim(1), all.dim(2), all.dim(3))
            return (x, allActions.map { $0[ix].reshaped(batch.count, context, actionDim) })
        }

        // 4. Learn (only the judging part; the eye stays as it is)
        let optimizer = AdamW(learningRate: 1e-3, weightDecay: 0.05)
        let batchSize = 128
        let steps = max(300, min(3000, train.count * 25 / batchSize))
        // inputs: [frames, labels] or [frames, labels, actions]
        func loss(_ m: JudgeModel, _ xs: [MLXArray]) -> [MLXArray] {
            let y = xs[1]
            let l = m.logits(xs[0], actions: xs.count > 2 ? xs[2] : nil)
            let ce = crossEntropy(logits: l, targets: y, reduction: .none)
            let w = classWeights[y]
            return [(ce * w).sum() / w.sum()]
        }
        let lg = valueAndGrad(model: judge, loss)
        var best: (score: Double, params: [String: MLXArray], metrics: (Double?, Double?, Double?))?
        var order = train.shuffled()
        var cursor = 0
        judge.train(true)
        for step in 1 ... steps {
            if cancelled() { throw CancellationError() }
            if cursor + batchSize > order.count { order.shuffle(); cursor = 0 }
            let batch = Array(order[cursor ..< min(order.count, cursor + batchSize)])
            cursor += batchSize
            let (x, act) = windows(batch, jitter: true)
            let (_, g) = lg(judge, [x, MLXArray(batch.map { Int32($0.label) })] + (act.map { [$0] } ?? []))
            optimizer.learningRate = 1e-3 * Float(0.5 * (1 + cos(Double.pi * Double(step) / Double(steps))))
            optimizer.update(model: judge, gradients: g)
            eval(judge, optimizer)
            if step % 50 == 0 || step == steps {
                judge.train(false)
                let m = check(judge, valid, windows)
                judge.train(true)
                let score = m.map { ($0.0 ?? 0.5) / 2 + ($0.1 ?? 0.5) / 2 - ($0.2 ?? 0) / 2 } ?? Double(step) / Double(steps)
                if best == nil || score >= best!.score {
                    best = (score, Dictionary(uniqueKeysWithValues: judge.parameters().flattened().map { ($0.0, $0.1 + 0) }), m ?? (nil, nil, nil))
                }
                progress(Progress(fraction: 0.6 + 0.38 * Double(step) / Double(steps), status: "Learning · step \(step) of \(steps)"))
            }
        }
        judge.train(false)
        if let b = best { judge.update(parameters: ModuleParameters.unflattened(b.params.map { ($0.key, $0.value) })) }

        // 5. Save into the model package
        let dir = JudgeInfo.url(model: modelURL)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let tmp = dir.appendingPathComponent("weights.partial.safetensors")
        try judge.save(to: tmp)
        let dest = dir.appendingPathComponent(JudgeInfo.weights)
        try? FileManager.default.removeItem(at: dest)
        try FileManager.default.moveItem(at: tmp, to: dest)
        let secs = samples.reduce(into: [0.0, 0.0, 0.0]) { $0[$1.label] += 1 / hz }
        var info = JudgeInfo(checkpoint: ckpt, frameSize: a.frameSize, grayscale: a.grayscale, every: every, context: context, rateHz: hz,
                             recordings: recs.count, goodSeconds: secs[2], badSeconds: secs[0], neutralSeconds: secs[1],
                             steps: steps, seconds: Date().timeIntervalSince(started))
        info.actionFeatures = actionDim > 0 ? actionDim : nil
        if let m = best?.metrics { info.goodRecall = m.0; info.badRecall = m.1; info.falseAlarms = m.2 }
        try info.save(model: modelURL)
        progress(Progress(fraction: 1, status: "Done"))
        return info
    }

    struct Sample { let row: Int; let first: Int; let label: Int; let validation: Bool }

    /// What was pressed at each of the Judge's `count` moments of a recording (the decisions since the
    /// moment before it, up to and including the one made on this frame), as the model's own classes.
    static func actionFeatures(recording url: URL, meta: RecordingMeta, frames: [FrameRecord], space: ActionSpaceConfig, rate: Int, hz: Double, count: Int) -> [Float] {
        let dim = space.judgeFeatureCount
        guard let events = try? RecordingIO.readEvents(url) else { return Array(repeating: 0, count: count * dim) }
        let steps = TimelineBuilder.build(frames: frames, events: events, meta: meta, annotations: RecordingAnnotations(), rateHz: rate)
        let feats = steps.map { space.judgeFeatures(space.encode($0.action)) }
        var out: [Float] = []
        out.reserveCapacity(count * dim)
        var j = 0
        for k in 0 ..< count {
            let t = Double(k) / hz
            var group: [[Float]] = []
            while j < steps.count, steps[j].time <= t + 1e-6 {
                if steps[j].time > t - 1 / hz + 1e-6 { group.append(feats[j]) }
                j += 1
            }
            out += ActionSpaceConfig.foldJudgeFeatures(group) ?? Array(repeating: 0, count: dim)
        }
        return out
    }

    /// Held-out check: share of good moments called good, bad called bad, and neutral called either (false alarms).
    static func check(_ judge: JudgeModel, _ valid: [Sample], _ windows: ([Sample], Bool) -> (MLXArray, MLXArray?)) -> (Double?, Double?, Double?)? {
        guard valid.count >= 10 else { return nil }
        var hit = [0, 0, 0], seen = [0, 0, 0]
        for s in stride(from: 0, to: valid.count, by: 256) {
            let batch = Array(valid[s ..< min(valid.count, s + 256)])
            let (x, act) = windows(batch, false)
            let pred = argMax(judge.logits(x, actions: act), axis: -1).asArray(Int32.self)
            for (b, p) in zip(batch, pred) {
                seen[b.label] += 1
                if b.label == 1 { if p != 1 { hit[1] += 1 } } else if Int(p) == b.label { hit[b.label] += 1 }
            }
        }
        func share(_ c: Int) -> Double? { seen[c] >= 5 ? Double(hit[c]) / Double(seen[c]) : nil }
        return (share(2), share(0), share(1))
    }
}

/// The Judge's verdict over a whole recording, to compare with your marks in the Library.
public enum JudgeReview {
    /// Scores (-1 bad … 1 good) at the Judge's rate from the start of the recording.
    public static func scores(modelURL: URL, recording url: URL, cacheRoot: URL) throws -> (rate: Double, scores: [Float]) {
        let (judge, info) = try JudgeModel.load(model: modelURL)
        let def = try ModelPackage.read(modelURL)
        let meta = try RecordingIO.readMeta(url)
        let frames = try RecordingIO.readFrames(url)
        guard let first = frames.first else { return (info.rateHz, []) }
        let proxy = try MindMapBuilder.proxyURL(url, meta: meta, size: info.frameSize, cacheRoot: cacheRoot) { _ in }
        let reader = try ProxyReader(url: proxy)
        let n = Int(meta.duration * info.rateHz)
        var idx: [Int] = []
        var f = 0
        for k in 0 ..< max(0, n) {
            let t = Int64(Double(k) / info.rateHz * 1e9) + first.timeNs
            while f + 1 < frames.count, frames[f + 1].timeNs <= t { f += 1 }
            idx.append(min(f, reader.frameCount - 1))
        }
        guard !idx.isEmpty else { return (info.rateHz, []) }
        var feats: [MLXArray] = []
        for s in stride(from: 0, to: idx.count, by: 64) {
            let part = Array(idx[s ..< min(idx.count, s + 64)])
            var data = Data(capacity: part.count * reader.frameBytes)
            for i in part { data.append(try reader.frame(i)) }
            let x = judge.features(MLXArray(data, [part.count, reader.height, reader.width, 3], dtype: .uint8)).asType(.float16)
            eval(x)
            feats.append(x)
        }
        let all = concatenated(feats, axis: 0)
        let dim = info.actionFeatures ?? 0
        let acts = dim > 0 && def.actions.judgeFeatureCount == dim
            ? MLXArray(JudgeTrainer.actionFeatures(recording: url, meta: meta, frames: frames, space: def.actions, rate: def.architecture.stepRateHz, hz: info.rateHz, count: idx.count), [idx.count, dim])
            : nil
        var out: [Float] = []
        let T = info.context
        for s in stride(from: 0, to: idx.count, by: 256) {
            let rows = Array(s ..< min(idx.count, s + 256))
            var w: [Int32] = []
            for r in rows { for j in stride(from: T - 1, through: 0, by: -1) { w.append(Int32(max(0, r - j))) } }
            let ix = MLXArray(w)
            let x = all[ix].reshaped(rows.count, T, all.dim(1), all.dim(2), all.dim(3))
            let p = softmax(judge.logits(x, actions: acts.map { $0[ix].reshaped(rows.count, T, dim) }), axis: -1)
            out += (p[0..., 2] - p[0..., 0]).asArray(Float.self)
        }
        return (info.rateHz, out)
    }
}
