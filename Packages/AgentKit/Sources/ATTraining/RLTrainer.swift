import ATCore
import ATModel
import Foundation
import MLX
import MLXNN
import MLXRandom

/// Reinforcement learning with PPO on episodes played in a game environment.
///
/// The model stays loaded for the whole session. Each `update` takes the episodes played since the
/// last one and:
/// 1. cuts them into clips of the model's memory length, overlapping by half, so every decision is
///    trained with at least half a memory of context (the first clip of an episode trains all of it);
/// 2. scores them once with the current weights (the "old" policy and values) and with the starting
///    weights (to keep the policy close to where it started);
/// 3. computes advantages with GAE (discount from the reward half-life in seconds);
/// 4. runs a few passes of clipped PPO, stopping early when the policy has moved enough;
/// 5. saves weights for the next episodes, a checkpoint now and then, and "rl-best".
///
/// The first updates of a model that already plays train only the value head: it starts out
/// random and would otherwise push the policy in random directions.
public final class RLTrainer: @unchecked Sendable {
    public let request: RLSessionRequest
    private let emit: (TrainingEvent) -> Void

    private var def: ModelDefinition!
    private var master: PolicyModel!
    private var compute: PolicyModel!
    private var reference: PolicyModel?
    private var opt: FusedAdamW!
    /// The input encoder and value head start from zero: they learn with their own, faster rate.
    private var headOpt: FusedAdamW!
    private var length = 0
    private var batch = 1
    private var sinceCheckpoint = 0
    private var gradientSteps = 0

    private let queue = NSCondition()
    private var pending: [RLUpdateRequest] = []
    private var stopRequested = false

    public init(request: RLSessionRequest, emit: @escaping (TrainingEvent) -> Void) {
        self.request = request
        self.emit = emit
    }

    public func enqueue(_ r: RLUpdateRequest) { queue.lock(); pending.append(r); queue.signal(); queue.unlock() }
    public func stop() { queue.lock(); stopRequested = true; queue.signal(); queue.unlock() }

    private func log(_ s: String) { emit(.log(s)) }

    /// Loads the model, then waits for updates until stopped.
    public func run() {
        let activity = ProcessInfo.processInfo.beginActivity(options: [.userInitiated, .idleSystemSleepDisabled], reason: "Reinforcement learning")
        defer { ProcessInfo.processInfo.endActivity(activity) }
        do {
            try withError { errors in
                try setUp()
                try errors.check()
                while true {
                    queue.lock()
                    while pending.isEmpty && !stopRequested { queue.wait() }
                    let next = pending.isEmpty ? nil : pending.removeFirst()
                    let stopping = stopRequested && pending.isEmpty
                    queue.unlock()
                    if let next {
                        try update(next)
                        try errors.check()
                    }
                    if stopping && next == nil { break }
                }
                try finish()
            }
        } catch {
            emit(.failed(error.localizedDescription))
        }
        MLX.GPU.clearCache()
    }

    // MARK: Setup

    private func setUp() throws {
        emit(.phase(.preparing, "Loading the model"))
        def = try ModelPackage.read(request.modelURL)
        if def.reinforcement == nil {
            var s = ReinforcementSettings()
            if !def.isTrained && def.initialization == .blank { s.hyperparameters = .forNewModel }
            def.reinforcement = s
            try ModelPackage.write(def, to: request.modelURL)
        }
        let hp = def.reinforcement!.hyperparameters
        MLX.GPU.set(memoryLimit: Int(request.memoryLimitGB * 1_073_741_824))
        MLX.GPU.set(cacheLimit: 2 * 1_073_741_824)

        var a = def.architecture
        length = hp.clipLength > 0 ? hp.clipLength : a.contextSteps
        master = PolicyModel(architecture: a, actions: def.actions, reinforcement: true)
        let names = ModelPackage.checkpointNames(request.modelURL)
        let start = request.startCheckpoint.flatMap { names.contains($0) ? $0 : nil }
            ?? def.activeCheckpoint.flatMap { names.contains($0) ? $0 : nil }
            ?? names.filter { $0.hasPrefix("step-") }.last ?? names.last
        if let start {
            try master.loadWeights(from: request.modelURL.appendingPathComponent(ModelPackage.checkpoints).appendingPathComponent(start).appendingPathComponent(ModelPackage.weights))
            log("Starting from checkpoint \(start)")
        } else if let pre = AppPathsHelper.pretrained(def.initialization, root: request.pretrainedRoot) {
            log("Starting from Pixel2Play (\(try P2PImporter.load(checkpoint: pre, into: master)))")
        } else {
            if def.initialization != .blank { throw TrainerError.missingPretrained(def.initialization.label) }
            if let stem = AppPathsHelper.pretrained(.p2p150M, root: request.pretrainedRoot) {
                try P2PImporter.loadVisionStem(checkpoint: stem, into: master)
            }
            log("Starting from a blank model")
        }
        master.freezeBatchNormStatistics()
        // The compute copy learns without dropout: PPO compares probabilities before and after,
        // and dropout noise would look like the policy changing.
        a.dropout = 0
        a.stochasticDepth = 0
        compute = PolicyModel(architecture: a, actions: def.actions, reinforcement: true)
        compute.update(parameters: ModuleParameters.unflattened(master.parameters().flattened().map { ($0.0, $0.1.asType(PolicyModel.keepsFP32($0.0) ? .float32 : .bfloat16)) }))
        compute.setTraining()
        compute.freezeBatchNormStatistics()
        compute.visionGradientFrames = min(32, length)
        compute.recordsDebug = false
        if hp.stayCloseCoefficient > 0 {
            let ref = PolicyModel(architecture: a, actions: def.actions, reinforcement: true)
            ref.update(parameters: ModuleParameters.unflattened(compute.parameters().flattened()))
            ref.train(false)
            ref.recordsDebug = false
            reference = ref
        }
        eval(master, compute)
        opt = FusedAdamW(learningRate: Float(hp.learningRate), betas: (0.9, 0.999), eps: 1e-8, weightDecay: 0, computeType: .bfloat16)
        opt.keepsFP32 = PolicyModel.keepsFP32
        headOpt = FusedAdamW(learningRate: Float(Self.headRate(hp)), betas: (0.9, 0.999), eps: 1e-8, weightDecay: 0, computeType: .bfloat16)
        headOpt.keepsFP32 = PolicyModel.keepsFP32
        batch = max(1, min(hp.minibatchClips, Trainer.autoBatch(a, limitGB: request.memoryLimitGB, bf16: true)))
        if !def.architectureLocked {
            def.architectureLocked = true
            try ModelPackage.write(def, to: request.modelURL)
        }
        let weights = try saveSessionWeights()
        emit(.rlReady(weights: weights, update: def.reinforcement!.updates))
        emit(.phase(.training, "Ready"))
    }

    // MARK: Data

    /// A clip of one episode: steps [start, start+T) (padded past the end), trained where `train` is set.
    struct Clip { let episode: Int; let start: Int; let train: [Bool] }

    func clips(_ episodes: [RLEpisode]) -> [Clip] { clipsFor(steps: episodes.map(\.meta.steps)) }

    func clipsFor(steps: [Int]) -> [Clip] {
        var out: [Clip] = []
        let T = length, half = max(1, T / 2)
        for (e, n) in steps.enumerated() {
            var s = 0
            while true {
                let first = s == 0
                let train = (0 ..< T).map { t in s + t < n && (first || t >= T - half) }
                if train.contains(true) { out.append(Clip(episode: e, start: s, train: train)) }
                if s + T >= n { break }
                s += half
            }
        }
        return out
    }

    struct Batch {
        var frames: MLXArray, actions: MLXArray, keep: MLXArray, text: MLXArray, present: MLXArray
        /// Classes each clip's episode could sample, per slot group (keys, pointer, x, y): `[B, 1, 1, C]` bool.
        var allowed: [MLXArray]
        var obs: ObservationInputs?
        /// Extra camera views (token mode), nil without them.
        var views: ViewInputs?
        /// The view arrays in `tokenViews` order: frames, presence, frames, presence, …
        var viewArrays: [MLXArray] = []
    }

    /// Token-mode views of the model being trained, in step order.
    var tokenViews: [ExtraView] { def.architecture.views?.mode == .tokens ? def.architecture.extraViews : [] }

    func viewBatch(_ cs: [Clip], _ episodes: [RLEpisode]) -> (ViewInputs, [MLXArray])? {
        let views = tokenViews
        guard !views.isEmpty else { return nil }
        let T = length, B = cs.count
        var inputs = ViewInputs(), arrays: [MLXArray] = []
        for v in views {
            let vb = v.size * v.size * 3
            var data = Data(count: B * T * vb)
            var present = [Float](repeating: 0, count: B * T)
            data.withUnsafeMutableBytes { dst in
                for (b, c) in cs.enumerated() {
                    let ep = episodes[c.episode]
                    guard let src = ep.viewFrames[v.id], ep.meta.viewSizes?[v.id] == v.size, let pres = ep.viewPresent[v.id] else { continue }
                    let n = ep.meta.steps
                    src.withUnsafeBytes { sp in
                        for t in 0 ..< T {
                            let i = min(c.start + t, n - 1)
                            (dst.baseAddress! + (b * T + t) * vb).copyMemory(from: sp.baseAddress! + i * vb, byteCount: vb)
                            present[b * T + t] = pres[i] ? 1 : 0
                        }
                    }
                }
            }
            let f = MLXArray(data, [B, T, v.size, v.size, 3], dtype: .uint8), p = MLXArray(present, [B, T])
            inputs.frames[v.id] = f; inputs.present[v.id] = p
            arrays += [f, p]
        }
        return (inputs, arrays)
    }

    /// What an episode's policy could sample (episodes from before constraints were stored: the
    /// model's own limits, which is what sampling used then apart from the sorted-set rule).
    func constraints(_ ep: RLEpisode) -> ActionConstraints { ep.meta.constraints ?? ActionConstraints(space: def.actions) }

    func makeBatch(_ cs: [Clip], _ episodes: [RLEpisode]) -> Batch {
        let T = length, S = def.architecture.frameSize, slots = def.actions.slotCount
        let fb = S * S * 3
        let K = max(1, cs.map { episodes[$0.episode].inputCount }.max() ?? 1)
        let space = def.actions
        var frames = Data(count: cs.count * T * fb)
        var acts = [Int32](), keep = [Bool](), vals = [Float](), ids = [Int32](), pres = [Bool]()
        frames.withUnsafeMutableBytes { dst in
            for (b, c) in cs.enumerated() {
                let ep = episodes[c.episode]
                let n = ep.meta.steps, k = ep.inputCount
                let limits = constraints(ep)
                for t in 0 ..< T {
                    let i = min(c.start + t, n - 1)
                    ep.frames.withUnsafeBytes { src in
                        (dst.baseAddress! + (b * T + t) * fb).copyMemory(from: src.baseAddress! + i * fb, byteCount: fb)
                    }
                    // Classes the constraints rule out (only in older episodes) had no effect: score
                    // what was really done (e.g. a still mouse) instead.
                    acts += ep.meta.constraints == nil ? limits.sanitize(Array(ep.actions[i * slots ..< (i + 1) * slots]), space: space)
                                                       : Array(ep.actions[i * slots ..< (i + 1) * slots])
                    keep.append(ep.meta.usedActionHistory)
                    for j in 0 ..< K {
                        if j < k {
                            vals.append(ep.inputs[i * k + j]); ids.append(ep.meta.inputSlots[j]); pres.append(ep.present[i * k + j])
                        } else {
                            vals.append(0); ids.append(0); pres.append(false)
                        }
                    }
                }
            }
        }
        let B = cs.count
        let anyInputs = pres.contains(true)
        let vb = viewBatch(cs, episodes)
        let kinds: [ActionSpaceConfig.SlotKind] = [.key, .pointer, .x, .y]
        let allowed = kinds.map { kind -> MLXArray in
            let rows = cs.map { constraints(episodes[$0.episode]).allowed(kind, in: space) }
            return MLXArray(rows.flatMap { $0 }, [B, 1, 1, rows[0].count])
        }
        return Batch(frames: MLXArray(frames, [B, T, S, S, 3], dtype: .uint8), actions: MLXArray(acts, [B, T, slots]),
                     keep: MLXArray(keep, [B, T]), text: MLXArray.zeros([B, T, def.architecture.textEmbeddingDim]),
                     present: MLXArray.zeros([B, T], dtype: .bool), allowed: allowed,
                     obs: anyInputs ? ObservationInputs(values: MLXArray(vals, [B, T, K]), slots: MLXArray(ids, [B, T, K]), present: MLXArray(pres, [B, T, K])) : nil,
                     views: vb?.0, viewArrays: vb?.1 ?? [])
    }

    /// The language inputs a screen-text / typing model gets while playing a game: no instruction
    /// and no embedded screen text (the runtime runs RL without the text encoder), so the decoder
    /// memory is just the "nothing" token. PPO must score the policy that played, so it gets the
    /// same. nil for models without language extensions.
    func playLanguage(batch B: Int, steps T: Int) -> LanguageInputs? {
        let a = def.architecture
        guard a.usesDecoderMemory else { return nil }
        var l = LanguageInputs()
        if a.screenText {
            let K = a.screenTextItems
            l.screenEmbeddings = MLXArray.zeros([B, T, K, a.textEmbeddingDim])
            l.screenBoxes = MLXArray.zeros([B, T, K, 5])
            l.screenMask = MLXArray.zeros([B, T, K], dtype: .bool)
        }
        if a.literalTyping { l.typingBytes = MLXArray.full([B, T, a.typingBytes], values: MLXArray(Int32(256))) }
        return l
    }

    static func headRate(_ hp: RLHyperparameters) -> Double { max(hp.learningRate * 10, 3e-4) }

    // Tests
    func setLengthForTesting(_ n: Int) { length = n }
    /// How many times each step of episodes of these lengths is trained (should be once each).
    func trainedStepCounts(episodeSteps: [Int]) -> [[Int]] {
        var counts = episodeSteps.map { [Int](repeating: 0, count: $0) }
        for c in clipsFor(steps: episodeSteps) { for t in 0 ..< length where c.train[t] { counts[c.episode][c.start + t] += 1 } }
        return counts
    }

    // MARK: Policy maths

    /// Log-probability of the taken action (all slots) and the scaled entropy, per step: `[B, T]`
    /// each, under the same constraints the policy sampled with (sorted key / pointer sets, the
    /// classes it was allowed). Slots that had a single choice (a still mouse) add nothing to
    /// either, so they can't be pushed around by PPO or the entropy bonus.
    static func logProbAndEntropy(_ l: PolicyLogits, actions: MLXArray, space: ActionSpaceConfig, allowed: [MLXArray]) -> (MLXArray, MLXArray) {
        ActionMasking.logProbAndEntropy(l, actions: actions, space: space, allowed: allowed)
    }

    /// Lower confidence bound of an update's mean episode reward (mean − standard error), so a
    /// batch that got lucky with a few episodes doesn't become the best model.
    static func rewardScore(_ rewards: [Double]) -> Double {
        let n = Double(rewards.count)
        guard n > 0 else { return -.infinity }
        let m = rewards.reduce(0, +) / n
        guard n > 1 else { return m }
        let sd = (rewards.map { ($0 - m) * ($0 - m) }.reduce(0, +) / (n - 1)).squareRoot()
        return m - sd / n.squareRoot()
    }

    static func masked(_ x: MLXArray, _ m: MLXArray) -> MLXArray {
        (x * m).sum() / maximum(m.sum(), MLXArray(Float(1)))
    }

    /// GAE: advantages and returns for one episode (values and rewards already scaled).
    static func gae(rewards: [Float], values: [Float], terminal: Bool, gamma: Float, lambda: Float) -> (adv: [Float], ret: [Float]) {
        let n = rewards.count
        var adv = [Float](repeating: 0, count: n)
        var next: Float = 0
        // cut off by time or by stopping: the future still counts, estimated by the last value
        let tail: Float = terminal ? 0 : (values.last ?? 0)
        for t in stride(from: n - 1, through: 0, by: -1) {
            let nextValue = t + 1 < n ? values[t + 1] : tail
            let delta = rewards[t] + gamma * nextValue - values[t]
            next = delta + gamma * lambda * next
            adv[t] = next
        }
        return (adv, zip(adv, values).map { $0 + $1 })
    }

    // MARK: Update

    private func update(_ r: RLUpdateRequest) throws {
        let t0 = Date()
        var settings = def.reinforcement!
        let hp = settings.hyperparameters
        let episodes = r.episodes.compactMap { try? RLEpisode(directory: $0) }.filter { $0.meta.steps >= 2 && $0.meta.frameSize == def.architecture.frameSize }
        guard !episodes.isEmpty else { log("No usable episodes in this batch"); return }
        let updateNumber = settings.updates + 1
        let warmup = updateNumber <= hp.valueWarmupUpdates
        emit(.phase(.training, "Learning from \(episodes.count) episode\(episodes.count == 1 ? "" : "s")"))
        let space = def.actions
        let gamma = Float(hp.gamma(rate: def.architecture.stepRateHz)), lambda = Float(hp.gaeLambda)

        // Reward scale: running spread of discounted returns (kept with the model).
        var scale = settings.rewardScale ?? 0
        do {
            var all: [Double] = []
            for ep in episodes {
                var g = 0.0
                for x in ep.rewards.reversed() { g = Double(x) + Double(gamma) * g; all.append(g) }
            }
            let m = all.reduce(0, +) / Double(all.count)
            let sd = (all.map { ($0 - m) * ($0 - m) }.reduce(0, +) / Double(all.count)).squareRoot()
            let n = Double(settings.rewardScaleSamples), add = Double(all.count)
            scale = scale > 0 ? (scale * n + max(sd, 1e-3) * add) / (n + add) : max(sd, 1e-3)
            settings.rewardScale = scale
            settings.rewardScaleSamples = min(200_000, settings.rewardScaleSamples + all.count)
        }

        // 0. Best model so far? Judged on the weights that played these episodes (the current
        //    ones, before this update changes them), so that's what "rl-best" keeps.
        let meanReward = episodes.map(\.meta.reward).reduce(0, +) / Double(episodes.count)
        let playedBy = settings.updates
        var isBest = false
        if episodes.allSatisfy({ $0.meta.policyVersion == playedBy }) {
            let score = Self.rewardScore(episodes.map(\.meta.reward))
            if score > (settings.bestScore ?? -.infinity) {
                settings.bestScore = score
                settings.bestReward = meanReward
                settings.bestUpdate = playedBy
                isBest = true
                try saveCheckpoint(named: RLCheckpoints.best, note: meanReward)
            }
        }

        let cs = clips(episodes)
        // 1. Old policy, values and the starting model, once.
        compute.train(false)
        var oldLogp = episodes.map { [Float](repeating: 0, count: $0.meta.steps) }
        var values = oldLogp, refLogp = oldLogp
        for chunk in stride(from: 0, to: cs.count, by: batch).map({ Array(cs[$0 ..< min(cs.count, $0 + batch)]) }) {
            let b = makeBatch(chunk, episodes)
            let lang = playLanguage(batch: chunk.count, steps: length)
            let (logits, v) = compute.forwardWithValues(frames: b.frames, actionsIn: b.actions, text: b.text, textPresent: b.present, historyKeep: b.keep,
                                                        language: lang, observations: b.obs, views: b.views)
            let (lp, _) = Self.logProbAndEntropy(logits, actions: b.actions, space: space, allowed: b.allowed)
            var rp: MLXArray?
            if let ref = reference {
                let rl = ref(frames: b.frames, actionsIn: b.actions, text: b.text, textPresent: b.present, historyKeep: b.keep, language: lang,
                             observations: b.obs, views: b.views)
                rp = Self.logProbAndEntropy(rl, actions: b.actions, space: space, allowed: b.allowed).0
            }
            eval(lp, v)
            if let rp { eval(rp) }
            let lpa = lp.asArray(Float.self), va = v.asType(.float32).asArray(Float.self), rpa = rp?.asArray(Float.self)
            for (bi, c) in chunk.enumerated() {
                for t in 0 ..< length where c.train[t] {
                    let i = c.start + t
                    oldLogp[c.episode][i] = lpa[bi * length + t]
                    values[c.episode][i] = va[bi * length + t]
                    if let rpa { refLogp[c.episode][i] = rpa[bi * length + t] }
                }
            }
        }
        compute.setTraining()

        // 2. Advantages.
        var adv: [[Float]] = [], ret: [[Float]] = []
        for (e, ep) in episodes.enumerated() {
            let r = ep.rewards.map { $0 / Float(scale) }
            let g = Self.gae(rewards: r, values: values[e], terminal: ep.meta.terminal, gamma: gamma, lambda: lambda)
            adv.append(g.adv); ret.append(g.ret)
        }
        let flatAdv = adv.flatMap { $0 }
        let am = flatAdv.reduce(0, +) / Float(flatAdv.count)
        let asd = max((flatAdv.map { ($0 - am) * ($0 - am) }.reduce(0, +) / Float(flatAdv.count)).squareRoot(), 1e-6)
        adv = adv.map { $0.map { ($0 - am) / asd } }

        // 3. PPO passes.
        let clipRange = Float(hp.clip)
        let views = tokenViews
        let lossFn = valueAndGrad(model: compute) { [self] (m: PolicyModel, x: [MLXArray]) -> [MLXArray] in
            // x: frames, actions, keep, text, present, mask, adv, ret, oldLogp, oldValue, refLogp, warm,
            //    allowed keys, pointer, x, y, [view frames, view presence]×views, [obs values, slots, present]
            let v0 = 16
            var vi: ViewInputs?
            if !views.isEmpty {
                var inp = ViewInputs()
                for (j, v) in views.enumerated() { inp.frames[v.id] = x[v0 + 2 * j]; inp.present[v.id] = x[v0 + 1 + 2 * j] }
                vi = inp
            }
            let o0 = v0 + 2 * views.count
            let obs = x.count > o0 ? ObservationInputs(values: x[o0], slots: x[o0 + 1], present: x[o0 + 2]) : nil
            let lang = playLanguage(batch: x[0].dim(0), steps: x[0].dim(1))
            let (logits, v) = m.forwardWithValues(frames: x[0], actionsIn: x[1], text: x[3], textPresent: x[4], historyKeep: x[2], language: lang,
                                                  observations: obs, views: vi)
            let (lp, ent) = Self.logProbAndEntropy(logits, actions: x[1], space: space, allowed: Array(x[12 ..< 16]))
            let mask = x[5]
            // clamped so a big change can never overflow (PPO clips it to 1 ± ε anyway)
            let logRatio = clip(lp - x[8], min: -20, max: 20)
            let ratio = exp(logRatio)
            let surr = minimum(ratio * x[6], clip(ratio, min: 1 - clipRange, max: 1 + clipRange) * x[6])
            let policyLoss = -Self.masked(surr, mask)
            let vClipped = x[9] + clip(v - x[9], min: -clipRange, max: clipRange)
            let valueLoss = Self.masked(maximum((v - x[7]).square(), (vClipped - x[7]).square()), mask) * 0.5
            let entropy = Self.masked(ent, mask)
            let d = clip(x[10] - lp, min: -20, max: 20)
            let klStart = Self.masked(exp(d) - d - 1, mask)
            let warm = x[11]
            let policyPart = policyLoss - Float(hp.entropyCoefficient) * entropy + Float(hp.stayCloseCoefficient) * klStart
            let total = (1 - warm) * policyPart + Float(hp.valueCoefficient) * valueLoss
            let approxKL = Self.masked((ratio - 1) - logRatio, mask)
            let clipped = Self.masked((abs(ratio - 1) .> clipRange).asType(.float32), mask)
            return [total, policyLoss, valueLoss, entropy, approxKL, clipped, klStart]
        }

        var sums = [Double](repeating: 0, count: 6), count = 0, epochsRun = 0
        var stopEarly = false
        for _ in 0 ..< max(1, hp.epochs) {
            epochsRun += 1
            var klEpoch = 0.0, nEpoch = 0
            let order = cs.shuffled()
            for chunk in stride(from: 0, to: order.count, by: batch).map({ Array(order[$0 ..< min(order.count, $0 + batch)]) }) {
                let b = makeBatch(chunk, episodes)
                let B = chunk.count, T = length
                var mask = [Float](), a = [Float](), rt = [Float](), olp = [Float](), ov = [Float](), rlp = [Float]()
                for c in chunk {
                    for t in 0 ..< T {
                        let i = c.start + t, ok = c.train[t]
                        mask.append(ok ? 1 : 0)
                        a.append(ok ? adv[c.episode][i] : 0); rt.append(ok ? ret[c.episode][i] : 0)
                        olp.append(ok ? oldLogp[c.episode][i] : 0); ov.append(ok ? values[c.episode][i] : 0)
                        rlp.append(ok ? refLogp[c.episode][i] : 0)
                    }
                }
                var inputs = [b.frames, b.actions, b.keep, b.text, b.present, MLXArray(mask, [B, T]), MLXArray(a, [B, T]), MLXArray(rt, [B, T]),
                              MLXArray(olp, [B, T]), MLXArray(ov, [B, T]), MLXArray(reference == nil ? olp : rlp, [B, T]), MLXArray(Float(warmup ? 1 : 0))]
                inputs += b.allowed
                inputs += b.viewArrays
                if let o = b.obs { inputs += [o.values, o.slots, o.present] }
                let (outs, grads) = lossFn(compute, inputs)
                // New parts (input encoder, value head) and the rest each get their own optimizer;
                // while the value head warms up, nothing else moves.
                let flat = grads.flattened()
                // (camera views are new parts too: they learn at the heads' rate)
                func isNew(_ k: String) -> Bool { k.hasPrefix("rl_") || k.hasPrefix("view_tokens.") }
                let heads = flat.filter { warmup ? $0.0.hasPrefix("rl_value") : isNew($0.0) }
                let rest = warmup ? [] : flat.filter { !isNew($0.0) }
                var pending: [MLXArray] = []
                if !heads.isEmpty {
                    pending.append(headOpt.update(master: master, compute: compute, gradients: ModuleParameters.unflattened(heads), clip: Float(hp.gradientClip)))
                }
                if !rest.isEmpty {
                    opt.learningRate = Float(hp.learningRate)
                    pending.append(opt.update(master: master, compute: compute, gradients: ModuleParameters.unflattened(rest), clip: Float(hp.gradientClip)))
                }
                eval(pending + outs + opt.arrays + headOpt.arrays, master, compute)
                let o = outs.map { Double($0.item(Float.self)) }
                guard o.allSatisfy({ $0.isFinite }) else { throw TrainerError.diverged(step: gradientSteps + 1) }
                gradientSteps += 1
                for k in 0 ..< 6 { sums[k] += o[k + 1] }
                count += 1
                klEpoch += o[4]; nEpoch += 1
                // The policy has moved enough for this batch of experience: more would overshoot.
                if !warmup, o[4] > hp.targetKL * 1.5 { stopEarly = true; break }
            }
            if stopEarly { break }
        }
        let n = Double(max(count, 1))

        // Explained variance of the returns by the old values.
        let rv = ret.flatMap { $0 }, vv = values.flatMap { $0 }
        let rm = rv.reduce(0, +) / Float(rv.count)
        let varR = rv.map { ($0 - rm) * ($0 - rm) }.reduce(0, +) / Float(rv.count)
        let resid = zip(rv, vv).map { ($0 - $1) * ($0 - $1) }.reduce(0, +) / Float(rv.count)
        let explained = varR > 1e-8 ? Double(1 - resid / varR) : 0

        // 4. Bookkeeping, weights for the next episodes, checkpoints ("rl-best" was saved in step 0).
        settings.updates = updateNumber
        settings.episodes += episodes.count
        // The app adds input names to the same file while playing: keep its list, change only ours.
        var latest = (try? ModelPackage.read(request.modelURL)) ?? def!
        var merged = latest.reinforcement ?? settings
        merged.updates = settings.updates; merged.episodes = settings.episodes
        merged.bestReward = settings.bestReward; merged.bestUpdate = settings.bestUpdate; merged.bestScore = settings.bestScore
        merged.rewardScale = settings.rewardScale; merged.rewardScaleSamples = settings.rewardScaleSamples
        latest.reinforcement = merged
        def = latest
        let weights = try saveSessionWeights()
        sinceCheckpoint += 1
        var checkpoint: String?
        if sinceCheckpoint >= max(1, hp.saveEveryUpdates) {
            checkpoint = try saveCheckpoint(named: nil, note: meanReward)
            sinceCheckpoint = 0
        }
        if let names = (try? ModelPackage.read(request.modelURL))?.reinforcement?.inputNames { def.reinforcement?.inputNames = names }
        try ModelPackage.write(def, to: request.modelURL)
        let stats = RLUpdateStats(update: updateNumber, episodes: episodes.count, steps: episodes.map(\.meta.steps).reduce(0, +),
                                  meanReward: meanReward, meanSeconds: episodes.map(\.meta.seconds).reduce(0, +) / Double(episodes.count),
                                  bestReward: settings.bestReward, bestUpdate: settings.bestUpdate, isBest: isBest,
                                  policyLoss: sums[0] / n, valueLoss: sums[1] / n, entropy: sums[2] / n, kl: sums[3] / n, clipFraction: sums[4] / n,
                                  explainedVariance: explained, klFromStart: reference == nil ? nil : sums[5] / n, epochs: epochsRun,
                                  seconds: Date().timeIntervalSince(t0), valueWarmup: warmup, weights: weights, checkpoint: checkpoint)
        let logHandle = Trainer.openLog(request.modelURL)
        Trainer.append(logHandle, TrainingLogLine(rl: stats))
        try? logHandle?.close()
        emit(.rlUpdate(stats))
        emit(.phase(.training, "Ready"))
        MLX.GPU.clearCache()
    }

    private func finish() throws {
        emit(.phase(.saving, "Saving"))
        if sinceCheckpoint > 0 || gradientSteps > 0 { _ = try saveCheckpoint(named: nil, note: nil) }
        // Run uses the best model from rewards unless you pinned another checkpoint.
        if var latest = try? ModelPackage.read(request.modelURL), latest.reinforcement?.bestUpdate != nil,
           ModelPackage.checkpointNames(request.modelURL).contains(RLCheckpoints.best),
           latest.activeCheckpoint == nil || latest.activeCheckpoint == Trainer.bestName {
            latest.activeCheckpoint = RLCheckpoints.best
            try? ModelPackage.write(latest, to: request.modelURL)
        }
        emit(.phase(.stopped, "Stopped"))
    }

    // MARK: Files

    /// The current weights for the runtime to play with (session folder, newest only).
    private func saveSessionWeights() throws -> URL {
        let dir = request.sessionDirectory
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let url = dir.appendingPathComponent(String(format: "policy-%05d.safetensors", def.reinforcement?.updates ?? 0))
        try master.saveWeights(to: url)
        for f in (try? FileManager.default.contentsOfDirectory(atPath: dir.path)) ?? [] where f.hasPrefix("policy-") && f != url.lastPathComponent {
            try? FileManager.default.removeItem(at: dir.appendingPathComponent(f))
        }
        return url
    }

    @discardableResult
    private func saveCheckpoint(named fixed: String?, note: Double?) throws -> String {
        let step = def.trainedSteps + gradientSteps
        let name = fixed ?? CheckpointState.name(step: step)
        let root = request.modelURL.appendingPathComponent(ModelPackage.checkpoints)
        let tmp = root.appendingPathComponent(".\(name)-writing")
        try? FileManager.default.removeItem(at: tmp)
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        try master.saveWeights(to: tmp.appendingPathComponent(ModelPackage.weights), metadata: ["step": "\(step)", "rl": "1"])
        let state = CheckpointState(step: step, epoch: 0, trainLoss: note.map { -$0 } ?? 0, validationLoss: nil, rngSeed: 0, dataCursor: 0)
        try JSONEncoder().encode(state).write(to: tmp.appendingPathComponent(ModelPackage.state))
        let dir = root.appendingPathComponent(name)
        try? FileManager.default.removeItem(at: dir)
        try FileManager.default.moveItem(at: tmp, to: dir)
        if fixed == nil {
            def.trainedSteps = step
            gradientSteps = 0
            def.lastTrainedAt = Date()
            if let names = (try? ModelPackage.read(request.modelURL))?.reinforcement?.inputNames { def.reinforcement?.inputNames = names }
            try ModelPackage.write(def, to: request.modelURL)
            // keep the three newest step checkpoints and any pinned one
            let steps = ModelPackage.checkpointNames(request.modelURL).filter { $0.hasPrefix("step-") }
            let keep = Set(steps.suffix(3) + [def.activeCheckpoint].compactMap { $0 })
            for n in steps where !keep.contains(n) { try? FileManager.default.removeItem(at: root.appendingPathComponent(n)) }
        }
        emit(.checkpoint(name: name, step: step))
        return name
    }
}
