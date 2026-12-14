import ATCore
import ATModel
import Foundation
import MLX
import MLXNN

/// Plans: the training objective. Held or not for every key and pointer event (binary
/// cross-entropy, summed over them), and the mouse (smooth L1 in the -1...1 plan scale, ×2), each
/// a masked mean over the plan's act steps.
public enum PlanLoss {
    public struct Parts {
        public let total: MLXArray
        /// keys, pointer events, mouse x, mouse y
        public let perHead: [MLXArray]
    }

    /// - raw: `[..., planSteps, planWidth]` plan outputs; targets the same shape; mask `[..., planSteps]` (0/1 or weights).
    public static func compute(_ raw: MLXArray, targets: MLXArray, mask: MLXArray, space: ActionSpaceConfig) -> Parts {
        let nK = space.keys.count, nH = space.planHeldCount
        let x = raw.asType(.float32), y = targets.asType(.float32), w = mask.asType(.float32)
        let n = maximum(w.sum(), MLXArray(Float(1)))
        func heldLoss(_ r: Range<Int>) -> MLXArray {
            guard !r.isEmpty else { return MLXArray(Float(0)) }
            let lg = x[.ellipsis, r], t = y[.ellipsis, r]
            let bce = maximum(lg, MLXArray(Float(0))) - lg * t + log1p(exp(-abs(lg)))
            return (bce.sum(axis: -1) * w).sum() / n
        }
        let keys = heldLoss(0 ..< nK), ptr = heldLoss(nK ..< nH)
        let beta: Float = 0.05
        let d = abs(tanh(x[.ellipsis, nH...]) - y[.ellipsis, nH...])
        let l1 = which(d .< beta, 0.5 * d * d / beta, d - 0.5 * beta)
        let mx = (l1[.ellipsis, 0] * w).sum() / n, my = (l1[.ellipsis, 1] * w).sum() / n
        return Parts(total: keys + ptr + 2 * (mx + my), perHead: [keys, ptr, mx, my])
    }

    /// Σ over keys and pointer events of KL(Bernoulli(p) ‖ Bernoulli(q)) from logits, `[..., planSteps]`.
    static func heldKL(_ a: MLXArray, _ b: MLXArray, held: Int) -> MLXArray {
        guard held > 0 else { return MLXArray.zeros(Array(a.shape.dropLast())) }
        let la = a[.ellipsis, 0 ..< held].asType(.float32), lb = b[.ellipsis, 0 ..< held].asType(.float32)
        let p = sigmoid(la), q = sigmoid(lb)
        // log p = -softplus(-x), log (1-p) = -softplus(x)
        func sp(_ z: MLXArray) -> MLXArray { maximum(z, MLXArray(Float(0))) + log1p(exp(-abs(z))) }
        let kl = p * (sp(-lb) - sp(-la)) + (1 - p) * (sp(lb) - sp(la))
        _ = q
        return kl.sum(axis: -1)
    }
}

/// Held-out evaluation of a plan model, scored on what Run would execute: the first `actPerLook`
/// act steps of each look's plan, at the act rate.
final class PlanValidator {
    let dataset: TrainingDataset
    let clips: [ClipRef]
    let loader: ClipLoader
    let space: ActionSpaceConfig

    init(dataset: TrainingDataset, space: ActionSpaceConfig, maxClips: Int = 32) {
        self.dataset = dataset
        self.space = space
        clips = dataset.validationClips(limit: maxClips)
        loader = ClipLoader(dataset: dataset, seed: 1)
    }

    func run(model: PolicyModel, embed: (ClipData) -> (MLXArray, MLXArray), views: (ClipData) -> ViewInputs? = { _ in nil }, step: Int) -> ValidationMetrics? {
        guard !clips.isEmpty else { return nil }
        let wasTraining = model.training
        model.train(false)
        defer { if wasTraining { model.setTraining() } }
        let T = dataset.length, H = dataset.planSteps, R = dataset.actPerLook, A = space.planWidth
        let nK = space.keys.count, nH = space.planHeldCount
        let rate = Double(model.architecture.stepRateHz)
        var sums = [Double](repeating: 0, count: 4), normal = 0.0, shuffled = 0.0, blind = 0.0, causal = 0.0, n = 0.0
        var keyStats = OnsetStats(), clickStats = OnsetStats()
        var timing = PressTiming(window: max(1, Int((0.25 * rate).rounded())))
        var mouseErr = 0.0, mouseN = 0, jerkPred = 0.0, jerkTrue = 0.0
        var dirs: [(Double, Double)] = []
        let hasHistory = model.planHistory != nil
        // AT_PLAN_PROBE=1: per key / pointer event, how often it is held vs predicted (diagnostics)
        let probe = ProcessInfo.processInfo.environment["AT_PLAN_PROBE"] != nil
        var probeTrue = [Double](repeating: 0, count: nH), probeProb = [Double](repeating: 0, count: nH)
        var probeRight = [Double](repeating: 0, count: nH), probeN = 0.0, probeOnTrue = [Int](repeating: 0, count: nH), probeOnPred = [Int](repeating: 0, count: nH)
        for ref in clips {
            guard let clip = try? loader.load(ref) else { continue }
            let Sz = dataset.frameSize, Szh = dataset.frameHeight
            let cached = !clip.features.isEmpty
            let frames = cached ? MLXArray.zeros([1, T, 1, 1, 3], dtype: .uint8) : MLXArray(clip.frames, [1, T, Szh, Sz, 3], dtype: .uint8)
            let targets = MLXArray(clip.planTargets, [1, T, H, A]), mask = MLXArray(clip.planMask, [1, T, H])
            let history = MLXArray(clip.planHistory, [1, T, A])
            let (text, present) = embed(clip)
            let vin = views(clip)
            let shown = model.architecture.views.map { ViewTiling.compose(main: frames, views: $0, inputs: vin) } ?? frames
            let img = cached ? Trainer.framesOrTokens(model, MLXArray(clip.features, [1, T, ViTEyes.cachedTokens, clip.features.count / (T * ViTEyes.cachedTokens * 2)], dtype: .float16), cached: true).1!
                : model.clipImageTokens(shown)
            let (out, aOut) = model.planForward(frames: frames, history: history, text: text, textPresent: present, imageTokens: img, views: vin)
            let parts = PlanLoss.compute(out, targets: targets, mask: mask, space: space)
            let rolled = concatenated([img[0..., (T / 2)..., 0..., 0...], img[0..., 0 ..< (T / 2), 0..., 0...]], axis: 1)
            let outShuffled = model.planForward(frames: frames, history: history, text: text, textPresent: present, imageTokens: rolled, views: vin).plan
            let sh = PlanLoss.compute(outShuffled, targets: targets, mask: mask, space: space)
            let kl = (PlanLoss.heldKL(out, outShuffled, held: nH) * mask).sum()
            var bl: PlanLoss.Parts?
            if hasHistory {
                let o = model.planForward(frames: frames, history: history, text: text, textPresent: present,
                                          historyKeep: MLXArray.zeros([1, T], dtype: .bool), imageTokens: img, views: vin).plan
                bl = PlanLoss.compute(o, targets: targets, mask: mask, space: space)
            }
            let probs = sigmoid(out[.ellipsis, 0 ..< nH].asType(.float32))
            // flow mouse: its steadiest path (no noise), so scores don't vary from run to run
            let mouse = model.planHead?.flow.map { $0.sample(state: aOut, noiseScale: 0) } ?? tanh(out[.ellipsis, nH...].asType(.float32))
            eval(parts.total, sh.total, kl, probs, mouse)
            if let bl { eval(bl.total) }
            let m = Double(mask.sum().item(Float.self))
            guard m > 0 else { continue }
            n += m
            for i in 0 ..< 4 { sums[i] += Double(parts.perHead[i].item(Float.self)) * m }
            normal += Double(parts.total.item(Float.self)) * m
            shuffled += Double(sh.total.item(Float.self)) * m
            blind += Double((bl ?? parts).total.item(Float.self)) * m
            causal += Double(kl.item(Float.self))

            // What Run executes: each look's first R act steps, as one act-rate sequence.
            let p = probs.asArray(Float.self), mm = mouse.asArray(Float.self), mk = clip.planMask
            var predK: [Set<Int32>] = [], trueK: [Set<Int32>] = [], predP: [Set<Int32>] = [], trueP: [Set<Int32>] = [], act: [Bool] = []
            var pm: [(Double, Double)] = [], tm: [(Double, Double)] = []
            for t in 0 ..< T {
                for h in 0 ..< min(R, H) {
                    let base = (t * H + h)
                    var pk = Set<Int32>(), tk = Set<Int32>(), pp = Set<Int32>(), tp = Set<Int32>()
                    for i in 0 ..< nH {
                        let on = p[base * nH + i] > 0.5, truth = clip.planTargets[base * A + i] > 0.5
                        if i < nK { if on { pk.insert(Int32(i)) }; if truth { tk.insert(Int32(i)) } }
                        else { if on { pp.insert(Int32(i)) }; if truth { tp.insert(Int32(i)) } }
                    }
                    if probe, mk[base] > 0 {
                        probeN += 1
                        for i in 0 ..< nH {
                            let pr = Double(p[base * nH + i]), tr = Double(clip.planTargets[base * A + i])
                            probeTrue[i] += tr; probeProb[i] += pr; probeRight[i] += ((pr > 0.5) == (tr > 0.5)) ? 1 : 0
                        }
                    }
                    predK.append(pk); trueK.append(tk); predP.append(pp); trueP.append(tp)
                    act.append(mk[base] > 0)
                    pm.append((Double(mm[base * 2]), Double(mm[base * 2 + 1])))
                    tm.append((Double(clip.planTargets[base * A + nH]), Double(clip.planTargets[base * A + nH + 1])))
                }
            }
            if probe {
                for i in 0 ..< nH {
                    let c = Int32(i), ps = i < nK ? predK : predP, ts = i < nK ? trueK : trueP
                    for t in ps.indices where act[t] && ps[t].contains(c) && (t == 0 || !ps[t - 1].contains(c)) { probeOnPred[i] += 1 }
                    for t in ts.indices where act[t] && ts[t].contains(c) && (t == 0 || !ts[t - 1].contains(c)) { probeOnTrue[i] += 1 }
                }
            }
            keyStats.add(pred: predK, truth: trueK, mask: act)
            clickStats.add(pred: predP, truth: trueP, mask: act)
            timing.add(pred: zip(predK, predP).map { $0.union($1) }, truth: zip(trueK, trueP).map { $0.union($1) }, mask: act)
            if space.mouseMode == .relative, space.movesMouse {
                func pts(_ u: Double) -> Double { ActionSpaceConfig.mouseFromUnit(u) / max(space.mouseUnitScale, 1e-6) * rate }
                for i in act.indices where act[i] {
                    mouseErr += (abs(pts(pm[i].0) - pts(tm[i].0)) + abs(pts(pm[i].1) - pts(tm[i].1))) / 2
                    mouseN += 1
                    if tm[i].0 != 0 { dirs.append((pm[i].0, tm[i].0)) }
                    if i >= 1, i + 1 < act.count, act[i - 1], act[i + 1] {
                        func j(_ a: [(Double, Double)]) -> Double { abs(pts(a[i + 1].0) - 2 * pts(a[i].0) + pts(a[i - 1].0)) + abs(pts(a[i + 1].1) - 2 * pts(a[i].1) + pts(a[i - 1].1)) }
                        jerkPred += j(pm); jerkTrue += j(tm)
                    }
                }
            }
        }
        guard n > 0 else { return nil }
        if probe, probeN > 0 {
            let names = space.keys + space.pointerEvents.map(\.rawValue)
            for i in 0 ..< nH {
                print(String(format: "PROBE %@: held %.1f%% · predicted p %.1f%% · right at 0.5 %.1f%% · presses true %d pred %d",
                             i < names.count ? names[i] : "\(i)", probeTrue[i] / probeN * 100, probeProb[i] / probeN * 100, probeRight[i] / probeN * 100,
                             probeOnTrue[i], probeOnPred[i]))
            }
        }
        let loss = normal / n
        let dirAcc = dirs.isEmpty ? 0 : Double(dirs.filter { ($0.0 > 0) == ($0.1 > 0) }.count) / Double(dirs.count)
        // perplexity has no meaning for plans (held/not per key, continuous mouse): 0
        var out = ValidationMetrics(step: step, nll: sums.map { $0 / n }, perplexity: 0, rce: [0, 0, 0, 0], keyF1: keyStats.f1, clickF1: clickStats.f1,
                                    mouseDirectionAccuracy: dirAcc, mouseCorrelation: Self.pearson(dirs),
                                    visualReliance: (shuffled - normal) / n, languageReliance: nil,
                                    historyReliance: hasHistory ? (blind - normal) / n : nil, clips: clips.count)
        out.loss = loss
        out.plan = true
        out.causality = causal / n
        out.onsetErrorMs = timing.meanOffset.map { $0 * 1000 / rate }
        out.missedPresses = timing.missedShare
        out.holdErrorMs = timing.meanHoldError.map { $0 * 1000 / rate }
        out.mouseErrorPointsPerSecond = mouseN > 0 ? mouseErr / Double(mouseN) : nil
        out.mouseJerkRatio = jerkTrue > 0 ? jerkPred / jerkTrue : nil
        return out
    }

    static func pearson(_ p: [(Double, Double)]) -> Double {
        guard p.count > 2 else { return 0 }
        let n = Double(p.count)
        let ma = p.map(\.0).reduce(0, +) / n, mb = p.map(\.1).reduce(0, +) / n
        var cov = 0.0, va = 0.0, vb = 0.0
        for (a, b) in p { cov += (a - ma) * (b - mb); va += (a - ma) * (a - ma); vb += (b - mb) * (b - mb) }
        return va > 0 && vb > 0 ? cov / (va * vb).squareRoot() : 0
    }
}
