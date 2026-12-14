import ATCore
import ATModel
import Foundation
import MLX
import MLXNN
import MLXRandom

/// Held-out evaluation focused on what predicts real play, not just loss.
final class Validator {
    let dataset: TrainingDataset
    let clips: [ClipRef]
    let loader: ClipLoader
    let space: ActionSpaceConfig
    /// Label frequencies per head from the training data (for RCE).
    let frequencies: [[Double]]

    init(dataset: TrainingDataset, space: ActionSpaceConfig, frequencies: [[Double]], maxClips: Int = 32) {
        self.dataset = dataset
        self.space = space
        self.frequencies = frequencies
        clips = dataset.validationClips(limit: maxClips)
        loader = ClipLoader(dataset: dataset, seed: 1)
    }

    static func labelFrequencies(_ recs: [PreparedRecording], space: ActionSpaceConfig) -> [[Double]] {
        labelFrequencies(recs.map { ($0.classes, $0.lossMask) }, space: space)
    }

    /// Label frequencies from per-step classes and loss masks (one pair per recording).
    static func labelFrequencies(_ recs: [(classes: [[Int32]], mask: [Bool])], space: ActionSpaceConfig) -> [[Double]] {
        let ks = space.keySlots, ps = space.pointerSlots
        var counts = [[Double]](repeating: [], count: 4)
        counts[0] = Array(repeating: 1, count: space.keyClasses); counts[1] = Array(repeating: 1, count: space.pointerClasses)
        counts[2] = Array(repeating: 1, count: space.xClasses); counts[3] = Array(repeating: 1, count: space.yClasses)
        for r in recs {
            for (c, m) in zip(r.classes, r.mask) where m {
                for s in 0 ..< ks { counts[0][Int(c[s])] += 1 }
                for s in ks ..< ks + ps { counts[1][Int(c[s])] += 1 }
                counts[2][Int(c[ks + ps])] += 1
                counts[3][Int(c[ks + ps + 1])] += 1
            }
        }
        return counts.map { row in let t = row.reduce(0, +); return row.map { $0 / t } }
    }

    func run(model: PolicyModel, embed: (ClipData) -> (MLXArray, MLXArray), language: (ClipData) -> LanguageInputs?, views: (ClipData) -> ViewInputs? = { _ in nil }, step: Int) -> ValidationMetrics? {
        guard !clips.isEmpty else { return nil }
        let wasTraining = model.training
        model.train(false)
        defer { if wasTraining { model.setTraining() } }
        let ks = space.keySlots, ps = space.pointerSlots, ps_ = space.pointerSlots, S = space.slotCount
        var ceSum = [Double](repeating: 0, count: 4), baseSum = [Double](repeating: 0, count: 4)
        var shuffledCE = 0.0, normalCE = 0.0, blindCE = 0.0, textCE = 0.0, noTextCE = 0.0, textSteps = 0
        var nSteps = 0
        var keyStats = OnsetStats(), clickStats = OnsetStats()
        var mx: [(Double, Double)] = []
        let rate = Double(model.architecture.stepRateHz)
        var timing = PressTiming(window: max(1, Int((0.25 * rate).rounded())))
        var causalSum = 0.0
        var mouseErr = 0.0, mouseErrN = 0, jerkPred = 0.0, jerkTrue = 0.0
        let xCenters = binCenters(space.mouseXEdges), yCenters = binCenters(space.mouseYEdges)

        for ref in clips {
            guard let clip = try? loader.load(ref) else { continue }
            let T = dataset.length, Sz = dataset.frameSize, Szh = dataset.frameHeight
            let cached = !clip.features.isEmpty
            let frames = cached ? MLXArray.zeros([1, T, 1, 1, 3], dtype: .uint8) : MLXArray(clip.frames, [1, T, Szh, Sz, 3], dtype: .uint8)
            let acts = MLXArray(clip.classes, [1, T, S])
            let mask = MLXArray(clip.mask, [1, T])
            let (text, present) = embed(clip)
            let lang = language(clip)
            // The vision stem runs once per clip; all passes below reuse its tokens (eval mode is
            // deterministic, and rolling frames in time just rolls their tokens).
            let vin = views(clip)
            let shown = model.architecture.views.map { ViewTiling.compose(main: frames, views: $0, inputs: vin) } ?? frames
            let img = cached ? Trainer.framesOrTokens(model, MLXArray(clip.features, [1, T, ViTEyes.cachedTokens, clip.features.count / (T * ViTEyes.cachedTokens * 2)], dtype: .float16), cached: true).1!
                : model.clipImageTokens(shown)
            let logits = model(frames: frames, actionsIn: acts, text: text, textPresent: present, language: lang, imageTokens: img, views: vin)
            let parts = PolicyLoss.compute(logits, actions: acts, mask: mask, space: space, zWeight: 0)
            // Visual reliance: same clip with frames rolled half a clip in time.
            let rolled = concatenated([img[0..., (T / 2)..., 0..., 0...], img[0..., 0 ..< (T / 2), 0..., 0...]], axis: 1)
            let shuffledLogits = model(frames: frames, actionsIn: acts, text: text, textPresent: present, language: lang, imageTokens: rolled, views: vin)
            let shuffled = PolicyLoss.compute(shuffledLogits, actions: acts, mask: mask, space: space, zWeight: 0)
            // Causality (Pixel2Play): KL(policy with the real frames ‖ with frames from another moment), summed over slots.
            let kl = Self.klPerStep(logits, shuffledLogits)
            let blind = PolicyLoss.compute(model(frames: frames, actionsIn: acts, text: text, textPresent: present, historyKeep: MLXArray.zeros([1, T], dtype: .bool), language: lang, imageTokens: img, views: vin),
                                           actions: acts, mask: mask, space: space, zWeight: 0)
            var textParts: PolicyLoss.Parts?
            let hasText = clip.text.contains { $0 >= 0 }
            if hasText {
                var noLang = lang
                if let b = lang?.typingBytes { noLang?.typingBytes = MLXArray.full(b.shape, values: MLXArray(Int32(256))) }
                textParts = PolicyLoss.compute(model(frames: frames, actionsIn: acts, text: text, textPresent: MLXArray.zeros([1, T], dtype: .bool), language: noLang, imageTokens: img, views: vin),
                                               actions: acts, mask: mask, space: space, zWeight: 0)
            }
            let keyPred = argMax(logits.keys, axis: -1), ptrPred = argMax(logits.pointer, axis: -1)
            let xProb = softmax(logits.x.asType(.float32), axis: -1), yProb = softmax(logits.y.asType(.float32), axis: -1)
            let xSample = categorical(logits.x.asType(.float32)), ySample = categorical(logits.y.asType(.float32))
            eval(parts.total, shuffled.total, blind.total, keyPred, ptrPred, xProb, yProb, kl, xSample, ySample)
            if let tp = textParts { eval(tp.total) }

            let m = clip.mask.filter { $0 }.count
            guard m > 0 else { continue }
            nSteps += m
            let klv = kl.asArray(Float.self)
            for t in 0 ..< T where clip.mask[t] { causalSum += Double(klv[t]) }
            for h in 0 ..< 4 { ceSum[h] += Double(parts.perHead[h].item(Float.self)) * Double(m) }
            normalCE += Double(parts.total.item(Float.self)) * Double(m)
            shuffledCE += Double(shuffled.total.item(Float.self)) * Double(m)
            blindCE += Double(blind.total.item(Float.self)) * Double(m)
            if let tp = textParts {
                let tm = zip(clip.text, clip.mask).filter { $0.0 >= 0 && $0.1 }.count
                textCE += Double(parts.total.item(Float.self)) * Double(tm)
                noTextCE += Double(tp.total.item(Float.self)) * Double(tm)
                textSteps += tm
            }
            // Baseline cross-entropy from label frequencies.
            for t in 0 ..< T where clip.mask[t] {
                let c = Array(clip.classes[t * S ..< (t + 1) * S])
                baseSum[0] += (0 ..< ks).map { -log(frequencies[0][Int(c[$0])]) }.reduce(0, +) / Double(ks)
                baseSum[1] += (ks ..< ks + ps).map { -log(frequencies[1][Int(c[$0])]) }.reduce(0, +) / Double(max(ps, 1))
                baseSum[2] += -log(frequencies[2][Int(c[ks + ps])])
                baseSum[3] += -log(frequencies[3][Int(c[ks + ps + 1])])
            }
            // Onset F1 and mouse quality.
            let kp = keyPred.asArray(Int32.self), pp = ptrPred.asArray(Int32.self)
            let xp = xProb.asArray(Float.self), yp = yProb.asArray(Float.self)
            var predKeys: [Set<Int32>] = [], trueKeys: [Set<Int32>] = [], predPtr: [Set<Int32>] = [], truePtr: [Set<Int32>] = []
            for t in 0 ..< T {
                predKeys.append(Set(kp[t * ks ..< (t + 1) * ks].filter { $0 > 0 }))
                trueKeys.append(Set(clip.classes[t * S ..< t * S + ks].filter { $0 > 0 }))
                predPtr.append(Set(pp[t * ps ..< (t + 1) * ps].filter { $0 > 0 }))
                truePtr.append(Set(clip.classes[t * S + ks ..< t * S + ks + ps].filter { $0 > 0 }))
                if clip.mask[t], space.mouseMode == .relative {
                    let gx = Int(clip.classes[t * S + ks + ps]), gy = Int(clip.classes[t * S + ks + ps + 1])
                    let ex = zip(xp[t * space.xClasses ..< (t + 1) * space.xClasses], xCenters).map { Double($0) * $1 }.reduce(0, +)
                    let ey = zip(yp[t * space.yClasses ..< (t + 1) * space.yClasses], yCenters).map { Double($0) * $1 }.reduce(0, +)
                    if gx != space.zeroXClass { mx.append((ex, xCenters[gx])) }
                    if gy != space.zeroYClass { mx.append((ey, yCenters[gy])) }
                }
            }
            keyStats.add(pred: predKeys, truth: trueKeys, mask: clip.mask)
            clickStats.add(pred: predPtr, truth: truePtr, mask: clip.mask)
            // Timing of presses (keys, and buttons as their own classes).
            timing.add(pred: zip(predKeys, predPtr).map { k, p in k.union(p.map { $0 + 10_000 }) },
                       truth: zip(trueKeys, truePtr).map { k, p in k.union(p.map { $0 + 10_000 }) }, mask: clip.mask)
            // Mouse path: expected movement vs yours (points per second), and how jerky sampled movement is.
            if space.mouseMode == .relative, space.movesMouse {
                let xs = xSample.asArray(Int32.self), ys = ySample.asArray(Int32.self)
                var pe: [(Double, Double)] = [], ps: [(Double, Double)] = [], tr: [(Double, Double)] = []
                for t in 0 ..< T {
                    let ex = zip(xp[t * space.xClasses ..< (t + 1) * space.xClasses], xCenters).map { Double($0) * $1 }.reduce(0, +)
                    let ey = zip(yp[t * space.yClasses ..< (t + 1) * space.yClasses], yCenters).map { Double($0) * $1 }.reduce(0, +)
                    pe.append((ex, ey))
                    ps.append((xCenters[Int(xs[t])], yCenters[Int(ys[t])]))
                    tr.append((xCenters[Int(clip.classes[t * S + ks + ps_])], yCenters[Int(clip.classes[t * S + ks + ps_ + 1])]))
                }
                let toPoints = rate / max(space.mouseUnitScale, 1e-6)
                for t in 0 ..< T where clip.mask[t] {
                    mouseErr += (abs(pe[t].0 - tr[t].0) + abs(pe[t].1 - tr[t].1)) / 2 * toPoints
                    mouseErrN += 1
                    if t >= 1, t + 1 < T, clip.mask[t - 1], clip.mask[t + 1] {
                        func j(_ a: [(Double, Double)]) -> Double {
                            abs(a[t + 1].0 - 2 * a[t].0 + a[t - 1].0) + abs(a[t + 1].1 - 2 * a[t].1 + a[t - 1].1)
                        }
                        jerkPred += j(ps); jerkTrue += j(tr)
                    }
                }
            }
        }
        guard nSteps > 0 else { return nil }
        let nll = ceSum.map { $0 / Double(nSteps) }
        let base = baseSum.map { $0 / Double(nSteps) }
        let classes = [space.keyClasses, space.pointerClasses, space.xClasses, space.yClasses]
        let ppl = exp(zip(nll, classes).map { $0 * ActionSpaceConfig.lossScale(classes: $1) }.reduce(0, +))
        let rce = zip(nll, base).map { b in b.1 > 0 ? max(-100, 100 * (b.1 - b.0) / b.1) : 0 }
        let dirAcc = mx.isEmpty ? 0 : Double(mx.filter { ($0.0 > 0) == ($0.1 > 0) }.count) / Double(mx.count)
        let metrics = ValidationMetrics(step: step, nll: nll, perplexity: ppl, rce: rce, keyF1: keyStats.f1, clickF1: clickStats.f1,
                                 mouseDirectionAccuracy: dirAcc, mouseCorrelation: pearson(mx),
                                 visualReliance: (shuffledCE - normalCE) / Double(nSteps),
                                 languageReliance: textSteps > 0 ? (noTextCE - textCE) / Double(textSteps) : nil,
                                 historyReliance: (blindCE - normalCE) / Double(nSteps), clips: clips.count)
        var out = metrics
        out.loss = normalCE / Double(nSteps)
        out.causality = causalSum / Double(nSteps)
        out.onsetErrorMs = timing.meanOffset.map { $0 * 1000 / rate }
        out.missedPresses = timing.missedShare
        out.holdErrorMs = timing.meanHoldError.map { $0 * 1000 / rate }
        out.mouseErrorPointsPerSecond = mouseErrN > 0 ? mouseErr / Double(mouseErrN) : nil
        out.mouseJerkRatio = jerkTrue > 0 ? jerkPred / jerkTrue : nil
        return out
    }

    /// Σ over slots of KL(softmax(a) ‖ softmax(b)) per step: `[T]` for a batch of one clip.
    static func klPerStep(_ a: PolicyLogits, _ b: PolicyLogits) -> MLXArray {
        func kl(_ x: MLXArray, _ y: MLXArray) -> MLXArray {
            let lp = logSoftmax(x.asType(.float32), axis: -1), lq = logSoftmax(y.asType(.float32), axis: -1)
            return (exp(lp) * (lp - lq)).sum(axis: -1).sum(axis: -1) // [B, T]
        }
        return (kl(a.keys, b.keys) + kl(a.pointer, b.pointer) + kl(a.x, b.x) + kl(a.y, b.y)).reshaped(-1)
    }

    func binCenters(_ edges: [Double]) -> [Double] {
        (0 ... edges.count).map { i in
            if i == 0 { return edges[0].rounded(.down) }
            if i == edges.count { return edges.last!.rounded(.down) + 1 }
            return ((edges[i - 1].rounded(.down) + 1) + edges[i].rounded(.down)) / 2
        }
    }

    func pearson(_ p: [(Double, Double)]) -> Double {
        guard p.count > 2 else { return 0 }
        let n = Double(p.count)
        let ma = p.map(\.0).reduce(0, +) / n, mb = p.map(\.1).reduce(0, +) / n
        var cov = 0.0, va = 0.0, vb = 0.0
        for (a, b) in p { cov += (a - ma) * (b - mb); va += (a - ma) * (a - ma); vb += (b - mb) * (b - mb) }
        return va > 0 && vb > 0 ? cov / (va * vb).squareRoot() : 0
    }
}

/// Precision / recall of press onsets (a class appearing that wasn't held the step before), ±2 steps.
struct OnsetStats {
    var tp = 0, fp = 0, fn = 0

    mutating func add(pred: [Set<Int32>], truth: [Set<Int32>], mask: [Bool]) {
        func onsets(_ s: [Set<Int32>]) -> [(Int, Int32)] {
            var out: [(Int, Int32)] = []
            for t in s.indices where mask[t] { for c in s[t] where t == 0 || !s[t - 1].contains(c) { out.append((t, c)) } }
            return out
        }
        let p = onsets(pred), g = onsets(truth)
        var used = Set<Int>()
        for (t, c) in p {
            if let j = g.indices.first(where: { !used.contains($0) && g[$0].1 == c && abs(g[$0].0 - t) <= 2 }) { used.insert(j); tp += 1 } else { fp += 1 }
        }
        fn += g.count - used.count
    }

    var f1: Double {
        let p = tp + fp > 0 ? Double(tp) / Double(tp + fp) : 0, r = tp + fn > 0 ? Double(tp) / Double(tp + fn) : 0
        return p + r > 0 ? 2 * p * r / (p + r) : 0
    }
}

/// Timing of presses (greedy predictions vs truth): each true press onset is matched to the nearest
/// predicted onset of the same class within `window` steps; matched pairs give the onset offset and
/// the difference in how long the press is held.
struct PressTiming {
    let window: Int
    var offsetSum = 0.0, holdSum = 0.0, matched = 0, presses = 0

    /// Runs of each class: (class, onset step, length in steps).
    static func runs(_ s: [Set<Int32>]) -> [(Int32, Int, Int)] {
        var out: [(Int32, Int, Int)] = []
        for t in s.indices {
            for c in s[t] where t == 0 || !s[t - 1].contains(c) {
                var e = t
                while e + 1 < s.count, s[e + 1].contains(c) { e += 1 }
                out.append((c, t, e - t + 1))
            }
        }
        return out
    }

    mutating func add(pred: [Set<Int32>], truth: [Set<Int32>], mask: [Bool]) {
        let p = Self.runs(pred), g = Self.runs(truth)
        var used = Set<Int>()
        for (c, t, len) in g where mask[t] {
            presses += 1
            var best: (Int, Int)?
            for (j, r) in p.enumerated() where !used.contains(j) && r.0 == c && abs(r.1 - t) <= window {
                if best == nil || abs(r.1 - t) < best!.1 { best = (j, abs(r.1 - t)) }
            }
            guard let (j, off) = best else { continue }
            used.insert(j)
            matched += 1
            offsetSum += Double(off)
            holdSum += Double(abs(p[j].2 - len))
        }
    }

    var meanOffset: Double? { matched > 0 ? offsetSum / Double(matched) : nil }
    var meanHoldError: Double? { matched > 0 ? holdSum / Double(matched) : nil }
    var missedShare: Double? { presses > 0 ? Double(presses - matched) / Double(presses) : nil }
}
