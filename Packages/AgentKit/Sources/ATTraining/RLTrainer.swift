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
/// 1. cuts them into clips that put a full memory of context before every trained decision, so
///    training sees exactly what the model saw while playing (the first clip of an episode trains
///    all of it: play had no more context there either);
/// 2. takes the playing policy's own log-probabilities and value estimates, stored with each
///    decision while it played (older episodes without them are scored once with the current
///    weights), and scores the starting weights to keep the policy close to where it started;
/// 3. computes advantages with GAE (discount and credit horizon from half-lives in seconds);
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
    /// Clip layout: `context` decisions of memory before `span` trained ones (`length` in all).
    private var context = 0
    private var span = 0
    private var length = 0
    private var batch = 1
    /// The PPO step compiled into one graph (forward, backward), and its gradients' names.
    private var ppoStep: (([MLXArray]) -> [MLXArray])?
    private var ppoGradKeys: [String] = []

    /// Switches back to earlier behaviour, one piece at a time (controlled experiments, tests).
    struct Ablation {
        /// Clips of the memory length overlapping by half (trained decisions see half a memory or more).
        var halfMemoryClips = false
        /// Ignore the log-probabilities and values stored while playing; score with the current weights.
        var recomputeStats = false
        /// Clip each optimizer's gradients by their own norm.
        var perOptimizerClip = false
        var noCompile = false
        /// Seeds minibatch order (nil = random).
        var shuffleSeed: UInt64?
    }
    var ablation = Ablation()
    /// Gradient steps of the last update (experiments).
    private(set) var lastUpdateSteps = 0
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
        // Display stays awake as well: a locked screen slows training (see `Trainer.run`).
        let activity = ProcessInfo.processInfo.beginActivity(options: [.userInitiated, .idleSystemSleepDisabled, .idleDisplaySleepDisabled], reason: "Reinforcement learning")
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
        // Every trained decision gets a full memory of context (attention never reaches further).
        context = a.contextSteps - 1
        span = hp.clipLength > 0 ? hp.clipLength : a.contextSteps
        if ablation.halfMemoryClips { span = max(1, a.contextSteps / 2); context = a.contextSteps - span }
        length = context + span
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
        // Pretrained eyes: the frozen encoder (not in checkpoints), never trained here either.
        PolicyModel.pretrainedRoot = request.pretrainedRoot
        try master.loadEyes(pretrainedRoot: request.pretrainedRoot)
        master.eyes?.freezeEncoder()
        master.freezeBatchNormStatistics()
        // The compute copy learns without dropout: PPO compares probabilities before and after,
        // and dropout noise would look like the policy changing.
        a.dropout = 0
        a.stochasticDepth = 0
        compute = PolicyModel(architecture: a, actions: def.actions, reinforcement: true)
        compute.update(parameters: ModuleParameters.unflattened(master.parameters().flattened().map { ($0.0, $0.1.asType(PolicyModel.keepsFP32($0.0) ? .float32 : .bfloat16)) }))
        compute.setTraining()
        compute.freezeBatchNormStatistics()
        compute.eyes?.freezeEncoder()
        compute.visionGradientFrames = min(32, length)
        compute.recordsDebug = false
        compute.prepareMasks(steps: length)
        if hp.stayCloseCoefficient > 0 {
            let ref = PolicyModel(architecture: a, actions: def.actions, reinforcement: true)
            ref.update(parameters: ModuleParameters.unflattened(compute.parameters().flattened()))
            ref.train(false)
            ref.eyes?.freezeEncoder()
            ref.recordsDebug = false
            reference = ref
        }
        eval(master, compute)
        opt = FusedAdamW(learningRate: Float(hp.learningRate), betas: (0.9, 0.999), eps: 1e-8, weightDecay: 0, computeType: .bfloat16)
        opt.keepsFP32 = PolicyModel.keepsFP32
        headOpt = FusedAdamW(learningRate: Float(Self.headRate(hp)), betas: (0.9, 0.999), eps: 1e-8, weightDecay: 0, computeType: .bfloat16)
        headOpt.keepsFP32 = PolicyModel.keepsFP32
        // Frames per gradient step stay at what a 4-clip batch of one memory used to be: bigger
        // steps make GPU work long enough for macOS to stop it (GPU timeout) while a game renders.
        batch = max(1, min(hp.minibatchClips, Trainer.autoBatch(a, limitGB: request.memoryLimitGB, bf16: true, steps: length), Self.maxFramesPerStep / length))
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

    /// Clips start every `span` decisions. The first trains everything it holds (play had no more
    /// context there either); later ones train their last `span`, each with `context` decisions
    /// before it: the same memory the model had while playing.
    func clipsFor(steps: [Int]) -> [Clip] {
        var out: [Clip] = []
        let T = length
        for (e, n) in steps.enumerated() {
            var s = 0
            while true {
                let first = s == 0
                let train = (0 ..< T).map { t in s + t < n && (first || t >= context) }
                if train.contains(true) { out.append(Clip(episode: e, start: s, train: train)) }
                if s + T >= n { break }
                s += span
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
        let T = length, S = def.architecture.frameWidth, SH = def.architecture.frameHeight, slots = def.actions.slotCount
        let fb = S * SH * 3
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
        return Batch(frames: MLXArray(frames, [B, T, SH, S, 3], dtype: .uint8), actions: MLXArray(acts, [B, T, slots]),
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
    /// Most frames in one PPO minibatch (4 clips of a 10 s memory at 30 Hz).
    static let maxFramesPerStep = 1200
    /// Decisions the reward scale remembers (~15 updates of 2k decisions).
    static let rewardScaleMemory = 30_000

    // Tests
    func setClipsForTesting(context c: Int, span n: Int) { context = c; span = n; length = c + n }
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

    /// GAE: advantages and returns for one episode (values and rewards already scaled). An episode
    /// cut off before its end (not `terminal`) still had a future: `bootstrap`, the value estimate of
    /// the state after its last decision, or (unknown) the last decision's own value.
    static func gae(rewards: [Float], values: [Float], terminal: Bool, bootstrap: Float? = nil, gamma: Float, lambda: Float) -> (adv: [Float], ret: [Float]) {
        let n = rewards.count
        var adv = [Float](repeating: 0, count: n)
        var next: Float = 0
        let tail: Float = terminal ? 0 : (bootstrap ?? values.last ?? 0)
        for t in stride(from: n - 1, through: 0, by: -1) {
            let nextValue = t + 1 < n ? values[t + 1] : tail
            let delta = rewards[t] + gamma * nextValue - values[t]
            next = delta + gamma * lambda * next
            adv[t] = next
        }
        return (adv, zip(adv, values).map { $0 + $1 })
    }

    /// The loss of one PPO minibatch. Returns total, policy loss, value loss, entropy, approximate
    /// KL, clip fraction and KL from the starting model.
    /// x: frames, actions, keep, text, present, mask, adv, ret, oldLogp, oldValue, refLogp, warm,
    ///    allowed keys, pointer, x, y, coefficients [clip, entropy, stay close, value],
    ///    [view frames, view presence]×views, [obs values, slots, present]
    func ppoLoss(_ m: PolicyModel, _ x: [MLXArray]) -> [MLXArray] {
        let views = tokenViews, space = def.actions
        let v0 = 17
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
        let k = x[16]
        let clipRange = k[0], entropyCoefficient = k[1], stayClose = k[2], valueCoefficient = k[3]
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
        let policyPart = policyLoss - entropyCoefficient * entropy + stayClose * klStart
        let total = (1 - warm) * policyPart + valueCoefficient * valueLoss
        let approxKL = Self.masked((ratio - 1) - logRatio, mask)
        let clipped = Self.masked((abs(ratio - 1) .> clipRange).asType(.float32), mask)
        return [total, policyLoss, valueLoss, entropy, approxKL, clipped, klStart]
    }

    /// The loss values and (named) gradients of one minibatch. The forward and backward pass is one
    /// compiled graph (traced once per batch shape; fused elementwise work, no re-tracing), like
    /// behaviour training's step; `AT_NO_COMPILE=1` runs it op by op.
    private func ppoLossAndGradients(_ inputs: [MLXArray]) -> ([MLXArray], [(String, MLXArray)]) {
        let model = compute!
        let vg = valueAndGrad(model: model) { [unowned self] (m: PolicyModel, x: [MLXArray]) -> [MLXArray] in self.ppoLoss(m, x) }
        guard ProcessInfo.processInfo.environment["AT_NO_COMPILE"] == nil, !ablation.noCompile else {
            let (outs, grads) = vg(model, inputs)
            return (outs, grads.flattened())
        }
        if ppoStep == nil {
            ppoStep = compile(inputs: [model, MLXRandom.globalState], outputs: [MLXRandom.globalState]) { [unowned self] (x: [MLXArray]) -> [MLXArray] in
                let (outs, grads) = vg(model, x)
                let flat = grads.flattened()
                self.ppoGradKeys = flat.map(\.0)
                return outs + flat.map(\.1)
            }
        }
        let out = ppoStep!(inputs)
        let nOut = out.count - ppoGradKeys.count
        return (Array(out[0 ..< nOut]), Array(zip(ppoGradKeys, out[nOut...])))
    }

    // MARK: Update

    private func update(_ r: RLUpdateRequest) throws {
        let t0 = Date()
        var settings = def.reinforcement!
        let hp = settings.hyperparameters
        let episodes = r.episodes.compactMap { try? RLEpisode(directory: $0) }.filter { $0.meta.steps >= 2 && $0.meta.frameSize == def.architecture.frameWidth && $0.meta.resolvedFrameHeight == def.architecture.frameHeight }
        guard !episodes.isEmpty else { log("No usable episodes in this batch"); return }
        let updateNumber = settings.updates + 1
        // The value head learns alone for the first updates, and a few more (up to 4× as many) while
        // it still can't predict the returns: a random critic would push the policy at random.
        let warmup = updateNumber <= hp.valueWarmupUpdates
            || (hp.valueWarmupUpdates > 0 && updateNumber <= 4 * hp.valueWarmupUpdates && (settings.lastExplainedVariance ?? 0) < 0.3)
        emit(.phase(.training, "Learning from \(episodes.count) episode\(episodes.count == 1 ? "" : "s")"))
        let space = def.actions
        // decisions per second: plan models decide once per look (each episode step is a look)
        let rate = def.architecture.lookRate
        let gamma = Float(hp.gamma(rate: rate)), lambda = Float(hp.lambda(rate: rate))

        // Reward scale: running spread of discounted returns (kept with the model; recent play
        // counts, so it follows a game whose rewards change).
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
            settings.rewardScaleSamples = min(Self.rewardScaleMemory, settings.rewardScaleSamples + all.count)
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

        if def.rlMethod == .goodMoves {
            try goodMovesUpdate(newEpisodes: episodes, settings: &settings, scale: Float(scale), gamma: gamma, lambda: lambda,
                                updateNumber: updateNumber, meanReward: meanReward, isBest: isBest, warmup: warmup, t0: t0)
            return
        }
        // PPO needs each action's log-probability, which plans (held keys, continuous mouse) don't give yet
        guard !def.architecture.usesPlans else { throw TrainerError.data("Plan models learn from rewards with Good moves (Models › RL Training › Method).") }
        let cs = clips(episodes)
        // 1. The playing policy's log-probabilities and value estimates, as stored while it played.
        //    Episodes without them (older ones) are scored with the current weights, and the starting
        //    model scores everything once for "stay near start".
        var oldLogp = episodes.map { $0.behaviorLogProbs ?? [Float](repeating: 0, count: $0.meta.steps) }
        var values = episodes.map { $0.behaviorValues ?? [Float](repeating: 0, count: $0.meta.steps) }
        var refLogp = episodes.map { [Float](repeating: 0, count: $0.meta.steps) }
        let stored = episodes.map { $0.behaviorLogProbs != nil && !ablation.recomputeStats }
        if ablation.recomputeStats {
            for e in episodes.indices { oldLogp[e] = [Float](repeating: 0, count: episodes[e].meta.steps); values[e] = oldLogp[e] }
        }
        if stored.contains(false) { log("\(stored.filter { !$0 }.count) episode(s) without stored play statistics: scoring them now") }
        let scoreClips = reference != nil ? cs : cs.filter { !stored[$0.episode] }
        if !scoreClips.isEmpty {
            compute.train(false)
            for chunk in stride(from: 0, to: scoreClips.count, by: batch).map({ Array(scoreClips[$0 ..< min(scoreClips.count, $0 + batch)]) }) {
                let b = makeBatch(chunk, episodes)
                let lang = playLanguage(batch: chunk.count, steps: length)
                var lp: MLXArray?, v: MLXArray?, rp: MLXArray?
                if chunk.contains(where: { !stored[$0.episode] }) {
                    let (logits, vv) = compute.forwardWithValues(frames: b.frames, actionsIn: b.actions, text: b.text, textPresent: b.present, historyKeep: b.keep,
                                                                 language: lang, observations: b.obs, views: b.views)
                    lp = Self.logProbAndEntropy(logits, actions: b.actions, space: space, allowed: b.allowed).0
                    v = vv.asType(.float32)
                }
                if let ref = reference {
                    let rl = ref(frames: b.frames, actionsIn: b.actions, text: b.text, textPresent: b.present, historyKeep: b.keep, language: lang,
                                 observations: b.obs, views: b.views)
                    rp = Self.logProbAndEntropy(rl, actions: b.actions, space: space, allowed: b.allowed).0
                }
                eval([lp, v, rp].compactMap { $0 })
                let lpa = lp?.asArray(Float.self), va = v?.asArray(Float.self), rpa = rp?.asArray(Float.self)
                for (bi, c) in chunk.enumerated() {
                    for t in 0 ..< length where c.train[t] {
                        let i = c.start + t
                        if !stored[c.episode], let lpa, let va { oldLogp[c.episode][i] = lpa[bi * length + t]; values[c.episode][i] = va[bi * length + t] }
                        if let rpa { refLogp[c.episode][i] = rpa[bi * length + t] }
                    }
                }
            }
            compute.setTraining()
        }

        // 2. Advantages.
        var adv: [[Float]] = [], ret: [[Float]] = []
        for (e, ep) in episodes.enumerated() {
            let r = ep.rewards.map { $0 / Float(scale) }
            let g = Self.gae(rewards: r, values: values[e], terminal: ep.meta.terminal, bootstrap: ep.meta.bootstrapValue, gamma: gamma, lambda: lambda)
            adv.append(g.adv); ret.append(g.ret)
        }
        let flatAdv = adv.flatMap { $0 }
        let am = flatAdv.reduce(0, +) / Float(flatAdv.count)
        let asd = max((flatAdv.map { ($0 - am) * ($0 - am) }.reduce(0, +) / Float(flatAdv.count)).squareRoot(), 1e-6)
        adv = adv.map { $0.map { ($0 - am) / asd } }

        // 3. PPO passes.
        let coefficients = MLXArray([Float(hp.clip), Float(hp.entropyCoefficient), Float(hp.stayCloseCoefficient), Float(hp.valueCoefficient)])
        var sums = [Double](repeating: 0, count: 6), count = 0, epochsRun = 0
        var stopEarly = false
        for _ in 0 ..< max(1, hp.epochs) {
            epochsRun += 1
            var order = cs.shuffled()
            if let seed = ablation.shuffleSeed {
                var rng = SplitMix(seed &+ UInt64(updateNumber * 131 + epochsRun))
                order = cs.shuffled(using: &rng)
            }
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
                inputs.append(coefficients)
                inputs += b.viewArrays
                if let o = b.obs { inputs += [o.values, o.slots, o.present] }
                let (outs, flat) = ppoLossAndGradients(inputs)
                // New parts (input encoder, value head, camera views) and the rest each get their own
                // optimizer; while the value head warms up, nothing else moves. Gradient clipping
                // uses the norm of everything applied, as one step.
                func isNew(_ k: String) -> Bool { k.hasPrefix("rl_") || k.hasPrefix("view_tokens.") }
                let heads = flat.filter { warmup ? $0.0.hasPrefix("rl_value") : isNew($0.0) }
                let rest = warmup ? [] : flat.filter { !isNew($0.0) }
                let norm = hp.gradientClip > 0 && !ablation.perOptimizerClip ? FusedAdamW.globalNorm((heads + rest).map(\.1)) : nil
                var pending: [MLXArray] = []
                if !heads.isEmpty {
                    pending.append(headOpt.update(master: master, compute: compute, gradients: ModuleParameters.unflattened(heads), clip: Float(hp.gradientClip), norm: norm))
                }
                if !rest.isEmpty {
                    opt.learningRate = Float(hp.learningRate)
                    pending.append(opt.update(master: master, compute: compute, gradients: ModuleParameters.unflattened(rest), clip: Float(hp.gradientClip), norm: norm))
                }
                eval(pending + outs + opt.arrays + headOpt.arrays, master, compute)
                let o = outs.map { Double($0.item(Float.self)) }
                guard o.allSatisfy({ $0.isFinite }) else { throw TrainerError.diverged(step: gradientSteps + 1) }
                gradientSteps += 1
                for k in 0 ..< 6 { sums[k] += o[k + 1] }
                count += 1
                // The policy has moved enough for this batch of experience: more would overshoot.
                if !warmup, o[4] > hp.targetKL * 1.5 { stopEarly = true; break }
            }
            if stopEarly { break }
        }
        let n = Double(max(count, 1))
        lastUpdateSteps = count

        // Explained variance of the returns by the old values.
        let rv = ret.flatMap { $0 }, vv = values.flatMap { $0 }
        let rm = rv.reduce(0, +) / Float(rv.count)
        let varR = rv.map { ($0 - rm) * ($0 - rm) }.reduce(0, +) / Float(rv.count)
        let resid = zip(rv, vv).map { ($0 - $1) * ($0 - $1) }.reduce(0, +) / Float(rv.count)
        let explained = varR > 1e-8 ? Double(1 - resid / varR) : 0
        settings.lastExplainedVariance = explained

        try finishUpdate(settings: &settings, episodes: episodes, updateNumber: updateNumber, meanReward: meanReward, isBest: isBest,
                         sums: sums, n: n, explained: explained, epochsRun: epochsRun, warmup: warmup, t0: t0)
    }

    // MARK: Good moves (advantage-conditioned, RECAP / CFGRL style)

    /// This model's episodes to learn from: the new ones and the newest earlier ones from every RL
    /// session of this model, up to `episodeMemoryMinutes` of play.
    func memoryEpisodes(new: [RLEpisode], minutes: Double) -> [RLEpisode] {
        let fm = FileManager.default
        let sessions = request.sessionDirectory.deletingLastPathComponent()
        let prefix = String(request.sessionDirectory.lastPathComponent.split(separator: "-").first ?? "")
        let newPaths = Set(new.map { $0.directory.standardizedFileURL.path })
        var older: [(Date, URL)] = []
        for s in (try? fm.contentsOfDirectory(at: sessions, includingPropertiesForKeys: nil)) ?? [] where s.lastPathComponent.hasPrefix(prefix + "-") {
            for e in (try? fm.contentsOfDirectory(at: s.appendingPathComponent("episodes"), includingPropertiesForKeys: [.contentModificationDateKey])) ?? [] {
                guard !newPaths.contains(e.standardizedFileURL.path), fm.fileExists(atPath: e.appendingPathComponent("meta.json").path) else { continue }
                older.append(((try? e.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast, e))
            }
        }
        let rate = Double(def.architecture.lookRate)   // episode steps are looks for plan models
        var budget = minutes * 60 * rate - Double(new.map(\.meta.steps).reduce(0, +))
        var out = new
        for (_, url) in older.sorted(by: { $0.0 > $1.0 }) where budget > 0 {
            guard let ep = try? RLEpisode(directory: url), ep.meta.steps >= 2, ep.meta.frameSize == def.architecture.frameWidth,
                  ep.meta.resolvedFrameHeight == def.architecture.frameHeight else { continue }
            out.append(ep); budget -= Double(ep.meta.steps)
        }
        return out
    }

    /// Labels from advantages: the best `goodShare` of decisions (by advantage) are good (1), the rest bad (2).
    static func goodMovesLabels(_ adv: [[Float]], goodShare: Double) -> [[Int32]] {
        let flat = adv.flatMap { $0 }.sorted()
        guard !flat.isEmpty else { return adv.map { $0.map { _ in 0 } } }
        let k = min(flat.count - 1, max(0, Int((Double(flat.count) * (1 - goodShare)).rounded(.down))))
        let threshold = flat[k]
        return adv.map { $0.map { $0 >= threshold ? 1 : 2 } }
    }

    /// One good-moves update: score every decision of every episode in memory with the current value
    /// head, label the best ones good and the rest bad, then learn to imitate each decision given its
    /// label (and, on clips whose label is left out, without one; the value head learns there).
    private func goodMovesUpdate(newEpisodes: [RLEpisode], settings: inout ReinforcementSettings, scale: Float, gamma: Float, lambda: Float,
                                 updateNumber: Int, meanReward: Double, isBest: Bool, warmup: Bool, t0: Date) throws {
        let hp = settings.hyperparameters, space = def.actions
        var episodes = memoryEpisodes(new: newEpisodes, minutes: hp.episodeMemoryMinutes)
        if def.architecture.usesPlans { episodes = episodes.filter { $0.planRows != nil && $0.meta.actPerLook == def.architecture.actStepsPerLook } }
        guard !episodes.isEmpty else { log("No episodes with plans to learn from"); return }
        let minutes = Double(episodes.map(\.meta.steps).reduce(0, +)) / Double(def.architecture.lookRate) / 60
        log(String(format: "Good moves: learning from %d episodes (%.1f min of play, %d new)", episodes.count, minutes, newEpisodes.count))
        let cs = clips(episodes)
        let plans = def.architecture.usesPlans

        // 1. Values (without a label) for every decision, and the starting model's log-probabilities.
        var values = episodes.map { [Float](repeating: 0, count: $0.meta.steps) }
        var refLogp = values
        compute.train(false)
        for chunk in stride(from: 0, to: cs.count, by: batch).map({ Array(cs[$0 ..< min(cs.count, $0 + batch)]) }) {
            let b = makeBatch(chunk, episodes)
            let lang = playLanguage(batch: chunk.count, steps: length)
            let vv: MLXArray
            if plans {
                let pb = planBatch(chunk, episodes)
                vv = compute.values(aOut: compute.planForward(frames: b.frames, history: pb.history, text: b.text, textPresent: b.present, historyKeep: b.keep,
                                                              observations: b.obs, views: b.views).aOut)
            } else {
                vv = compute.forwardWithValues(frames: b.frames, actionsIn: b.actions, text: b.text, textPresent: b.present, historyKeep: b.keep,
                                               language: lang, observations: b.obs, views: b.views).values
            }
            var rp: MLXArray?
            if let ref = reference, !plans {
                let rl = ref(frames: b.frames, actionsIn: b.actions, text: b.text, textPresent: b.present, historyKeep: b.keep, language: lang,
                             observations: b.obs, views: b.views)
                rp = Self.logProbAndEntropy(rl, actions: b.actions, space: space, allowed: b.allowed).0
            }
            let v = vv.asType(.float32)
            eval([v, rp].compactMap { $0 })
            let va = v.asArray(Float.self), rpa = rp?.asArray(Float.self)
            for (bi, c) in chunk.enumerated() {
                for t in 0 ..< length where c.train[t] {
                    values[c.episode][c.start + t] = va[bi * length + t]
                    if let rpa { refLogp[c.episode][c.start + t] = rpa[bi * length + t] }
                }
            }
        }
        compute.setTraining()

        // 2. Advantages (GAE with these values), returns, labels.
        var adv: [[Float]] = [], ret: [[Float]] = []
        for (e, ep) in episodes.enumerated() {
            let g = Self.gae(rewards: ep.rewards.map { $0 / scale }, values: values[e], terminal: ep.meta.terminal, bootstrap: nil, gamma: gamma, lambda: lambda)
            adv.append(g.adv); ret.append(g.ret)
        }
        let labels = Self.goodMovesLabels(adv, goodShare: hp.goodShare)

        // 3. Passes: imitate every decision given its label; clips without a label train the value head.
        let coefficients = MLXArray([Float(hp.clip), Float(hp.entropyCoefficient), Float(hp.stayCloseCoefficient), Float(hp.valueCoefficient)])
        var rng = SplitMix(UInt64(updateNumber) &* 7919 &+ 17)
        var sums = [Double](repeating: 0, count: 6), count = 0, epochsRun = 0
        for _ in 0 ..< max(1, hp.epochs) {
            epochsRun += 1
            let order = cs.shuffled(using: &rng)
            for chunk in stride(from: 0, to: order.count, by: batch).map({ Array(order[$0 ..< min(order.count, $0 + batch)]) }) {
                var b = makeBatch(chunk, episodes)
                let B = chunk.count, T = length
                var mask = [Float](), vmask = [Float](), rt = [Float](), rlp = [Float](), q = [Int32]()
                for c in chunk {
                    // warm-up: every clip unlabelled (only the value head learns)
                    let dropped = warmup || Double(rng.next() % 10_000) / 10_000 < hp.labelDropout
                    for t in 0 ..< T {
                        let i = c.start + t, ok = c.train[t]
                        mask.append(ok ? 1 : 0); vmask.append(ok && dropped ? 1 : 0)
                        rt.append(ok ? ret[c.episode][i] : 0); rlp.append(ok ? refLogp[c.episode][i] : 0)
                        q.append(dropped ? 0 : labels[c.episode][min(i, labels[c.episode].count - 1)])
                    }
                }
                let quality = MLXArray(q, [B, T])
                b.obs = b.obs.map { ObservationInputs(values: $0.values, slots: $0.slots, present: $0.present, quality: quality) }
                    ?? ObservationInputs(values: MLXArray.zeros([B, T, 1]), slots: MLXArray.zeros([B, T, 1], dtype: .int32),
                                         present: MLXArray.zeros([B, T, 1], dtype: .bool), quality: quality)
                var inputs = [b.frames, b.actions, b.keep, b.text, b.present, MLXArray(mask, [B, T]), MLXArray(vmask, [B, T]), MLXArray(rt, [B, T]),
                              MLXArray(rlp, [B, T]), MLXArray(Float(warmup ? 1 : 0)), coefficients]
                if plans {
                    // plans: the rows played after each look (and the summary of them) instead of the allowed classes
                    let pb = planBatch(chunk, episodes)
                    inputs += [pb.targets, pb.mask, pb.history, b.frames]
                } else {
                    inputs += b.allowed
                }
                inputs += b.viewArrays
                inputs += [b.obs!.values, b.obs!.slots, b.obs!.present, quality]
                let vg = valueAndGrad(model: compute) { [unowned self] (m: PolicyModel, x: [MLXArray]) -> [MLXArray] in plans ? self.goodMovesPlanLoss(m, x) : self.goodMovesLoss(m, x) }
                let (outs, grads) = vg(compute, inputs)
                let flat = grads.flattened()
                func isNew(_ k: String) -> Bool { k.hasPrefix("rl_") || k.hasPrefix("view_tokens.") }
                let heads = flat.filter { warmup ? $0.0.hasPrefix("rl_value") : isNew($0.0) }
                let rest = warmup ? [] : flat.filter { !isNew($0.0) }
                let norm = hp.gradientClip > 0 ? FusedAdamW.globalNorm((heads + rest).map(\.1)) : nil
                var pending: [MLXArray] = []
                if !heads.isEmpty {
                    pending.append(headOpt.update(master: master, compute: compute, gradients: ModuleParameters.unflattened(heads), clip: Float(hp.gradientClip), norm: norm))
                }
                if !rest.isEmpty {
                    opt.learningRate = Float(hp.learningRate)
                    pending.append(opt.update(master: master, compute: compute, gradients: ModuleParameters.unflattened(rest), clip: Float(hp.gradientClip), norm: norm))
                }
                eval(pending + outs + opt.arrays + headOpt.arrays, master, compute)
                let o = outs.map { Double($0.item(Float.self)) }
                guard o.allSatisfy({ $0.isFinite }) else { throw TrainerError.diverged(step: gradientSteps + 1) }
                gradientSteps += 1
                for k in 0 ..< 6 { sums[k] += o[k + 1] }
                count += 1
            }
        }
        let n = Double(max(count, 1))
        lastUpdateSteps = count
        let rv = ret.flatMap { $0 }, vv = values.flatMap { $0 }
        let rm = rv.reduce(0, +) / Float(max(rv.count, 1))
        let varR = rv.map { ($0 - rm) * ($0 - rm) }.reduce(0, +) / Float(max(rv.count, 1))
        let resid = zip(rv, vv).map { ($0 - $1) * ($0 - $1) }.reduce(0, +) / Float(max(rv.count, 1))
        let explained = varR > 1e-8 ? Double(1 - resid / varR) : 0
        settings.lastExplainedVariance = explained
        try finishUpdate(settings: &settings, episodes: newEpisodes, updateNumber: updateNumber, meanReward: meanReward, isBest: isBest,
                         sums: sums, n: n, explained: explained, epochsRun: epochsRun, warmup: warmup, t0: t0)
    }

    /// The loss of one good-moves minibatch: −log π(taken action | frames, label) plus the value
    /// loss on unlabelled clips and the pull toward the starting model. Returns the same 7 values as
    /// `ppoLoss` (approximate KL and clip fraction are 0).
    /// x: frames, actions, keep, text, present, mask, value mask, returns, refLogp, warm, coefficients,
    ///    allowed keys, pointer, x, y, [view frames, view presence]×views, obs values, slots, present, quality
    func goodMovesLoss(_ m: PolicyModel, _ x: [MLXArray]) -> [MLXArray] {
        let views = tokenViews, space = def.actions
        let v0 = 15
        var vi: ViewInputs?
        if !views.isEmpty {
            var inp = ViewInputs()
            for (j, v) in views.enumerated() { inp.frames[v.id] = x[v0 + 2 * j]; inp.present[v.id] = x[v0 + 1 + 2 * j] }
            vi = inp
        }
        let o0 = v0 + 2 * views.count
        let obs = ObservationInputs(values: x[o0], slots: x[o0 + 1], present: x[o0 + 2], quality: x[o0 + 3])
        let lang = playLanguage(batch: x[0].dim(0), steps: x[0].dim(1))
        let (logits, v) = m.forwardWithValues(frames: x[0], actionsIn: x[1], text: x[3], textPresent: x[4], historyKeep: x[2], language: lang,
                                              observations: obs, views: vi)
        let (lp, ent) = Self.logProbAndEntropy(logits, actions: x[1], space: space, allowed: Array(x[11 ..< 15]))
        let k = x[10]
        let stayClose = k[2], valueCoefficient = k[3]
        let mask = x[5], vmask = x[6]
        let policyLoss = -Self.masked(lp, mask)
        let valueLoss = Self.masked((v - x[7]).square(), vmask) * 0.5
        let entropy = Self.masked(ent, mask)
        let d = clip(x[8] - lp, min: -20, max: 20)
        let klStart = Self.masked(exp(d) - d - 1, mask)
        let warm = x[9]
        let total = (1 - warm) * (policyLoss + stayClose * klStart) + valueCoefficient * valueLoss
        let zero = MLXArray(Float(0))
        return [total, policyLoss, valueLoss, entropy, zero, zero, klStart]
    }

    /// Plan models' good-moves inputs for a batch of clips over looks: targets `[B, T, H, A]` (the rows
    /// played from each look on, masked past the episode and outside the trained part), their mask
    /// `[B, T, H]`, and each look's summary of what it played `[B, T, A]` (the next look reads it as
    /// its past actions, as in Run).
    func planBatch(_ cs: [Clip], _ episodes: [RLEpisode]) -> (targets: MLXArray, mask: MLXArray, history: MLXArray) {
        let space = def.actions, a = def.architecture
        let T = length, H = a.planSteps, R = a.actStepsPerLook, A = space.planWidth
        var targets = [Float](repeating: 0, count: cs.count * T * H * A), mask = [Float](repeating: 0, count: cs.count * T * H)
        var history = [Float](repeating: 0, count: cs.count * T * A)
        for (b, c) in cs.enumerated() {
            let ep = episodes[c.episode]
            guard let rows = ep.planRows else { continue }
            let acts = rows.count / A
            for t in 0 ..< T {
                let i = min(c.start + t, ep.meta.steps - 1)
                for h in 0 ..< H {
                    let j = i * R + h
                    guard j < acts else { break }
                    for k in 0 ..< A { targets[((b * T + t) * H + h) * A + k] = rows[j * A + k] }
                    mask[(b * T + t) * H + h] = c.train[t] && c.start + t < ep.meta.steps ? 1 : 0
                }
                let played = (0 ..< R).compactMap { r -> [Float]? in
                    let j = i * R + r
                    return j < acts ? Array(rows[j * A ..< (j + 1) * A]) : nil
                }
                if !played.isEmpty {
                    let s = space.planSummary(played[...])
                    for k in 0 ..< A { history[(b * T + t) * A + k] = s[k] }
                }
            }
        }
        return (MLXArray(targets, [cs.count, T, H, A]), MLXArray(mask, [cs.count, T, H]), MLXArray(history, [cs.count, T, A]))
    }

    /// Good moves for plan models: the plan loss on the rows played after each look, given the
    /// look's label, plus the value loss on unlabelled clips.
    /// x: frames, actions, keep, text, present, mask, value mask, returns, refLogp, warm, coefficients,
    ///    plan targets, plan mask, history, (frames again), [view frames, view presence]×views, obs values, slots, present, quality
    func goodMovesPlanLoss(_ m: PolicyModel, _ x: [MLXArray]) -> [MLXArray] {
        let views = tokenViews, space = def.actions
        let v0 = 15
        var vi: ViewInputs?
        if !views.isEmpty {
            var inp = ViewInputs()
            for (j, v) in views.enumerated() { inp.frames[v.id] = x[v0 + 2 * j]; inp.present[v.id] = x[v0 + 1 + 2 * j] }
            vi = inp
        }
        let o0 = v0 + 2 * views.count
        let obs = ObservationInputs(values: x[o0], slots: x[o0 + 1], present: x[o0 + 2], quality: x[o0 + 3])
        let (out, aOut) = m.planForward(frames: x[0], history: x[13], text: x[3], textPresent: x[4], historyKeep: x[2], observations: obs, views: vi)
        let p = PlanLoss.compute(out, targets: x[11], mask: x[12], space: space)
        let v = m.values(aOut: aOut)
        let valueLoss = Self.masked((v - x[7]).square(), x[6]) * 0.5
        let k = x[10], warm = x[9]
        let total = (1 - warm) * p.total + k[3] * valueLoss
        let zero = MLXArray(Float(0))
        return [total, p.total, valueLoss, zero, zero, zero, zero]
    }

    /// 4. Bookkeeping, weights for the next episodes, checkpoints ("rl-best" was saved in step 0).
    private func finishUpdate(settings: inout ReinforcementSettings, episodes: [RLEpisode], updateNumber: Int, meanReward: Double, isBest: Bool,
                              sums: [Double], n: Double, explained: Double, epochsRun: Int, warmup: Bool, t0: Date) throws {
        let hp = settings.hyperparameters
        settings.updates = updateNumber
        settings.episodes += episodes.count
        // The app adds input names to the same file while playing: keep its list, change only ours.
        var latest = (try? ModelPackage.read(request.modelURL)) ?? def!
        var merged = latest.reinforcement ?? settings
        merged.updates = settings.updates; merged.episodes = settings.episodes
        merged.bestReward = settings.bestReward; merged.bestUpdate = settings.bestUpdate; merged.bestScore = settings.bestScore
        merged.lastExplainedVariance = settings.lastExplainedVariance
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
