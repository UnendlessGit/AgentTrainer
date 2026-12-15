import ATCore
import Foundation
import MLX
import MLXFast
import MLXRandom

/// Output of one real-time step.
public struct StepResult: Sendable {
    /// Sampled class per action slot.
    public let classes: [Int32]
    /// Per-slot logits (only when requested; used for parity checks and diagnostics).
    public let logits: [[Float]]?
    /// The inside view (only when requested).
    public var insight: Insight? = nil
    /// Log-probability of `classes` (all slots) under the distribution they were sampled from:
    /// the constrained policy at the stepper's temperature. Reinforcement learning stores it as
    /// the behaviour policy's probability. nil for forced classes.
    public var logProb: Float? = nil
    /// The value head's estimate for this step (models with RL parts, when `computesValue`).
    public var value: Float? = nil
    /// Plan models: the plan for the next act steps (classes are empty).
    public var plan: PlanOutput? = nil
}

/// The random numbers plans are sampled with (`PlanOutput.actions`): one per key and pointer event
/// per look. Optionally (AT_PLAN_KEEP_NOISE=1, experiments) a key keeps its number while it stays
/// held: that kept Jump's long presses whole (37% vs 9% of the expert, a look every act step) but
/// made Drive's taps stick (46% vs 84%): a key is pressed when its number is below its probability,
/// so a kept number is biased low and the key stays down after the model stops wanting it. What
/// fixed Jump's holds instead was training on the played steps (`planLaterWeight`): 10% → 47%.
public struct PlanNoise: Sendable {
    var u: [Float] = []
    nonisolated(unsafe) public static var keepsWhileHeld = ProcessInfo.processInfo.environment["AT_PLAN_KEEP_NOISE"] != nil
    public init() {}
    /// Numbers for the next look, given what was held at the last act step played (`held[i]`).
    public mutating func next(count: Int, held: [Bool]) -> [Float] {
        if u.count != count { u = (0 ..< count).map { _ in Float.random(in: 0 ..< 1) } }
        for i in 0 ..< count where !(Self.keepsWhileHeld && i < held.count && held[i]) { u[i] = Float.random(in: 0 ..< 1) }
        return u
    }
    /// What `action` holds, per key then pointer event (the order of a plan's held outputs).
    public static func held(_ action: TimestepAction, space: ActionSpaceConfig) -> [Bool] {
        space.keys.map { action.keys.contains($0) } + space.pointerEvents.map { action.pointer.contains($0) }
    }
}

/// A plan from a plan model: per act step, the probability each key and pointer event is held
/// (already at the sampling temperature) and the mouse in -1...1.
public struct PlanOutput: Sendable {
    public let steps: Int
    public let heldCount: Int
    /// `steps × heldCount`, row-major.
    public let held: [Float]
    /// `steps × 2` (x, y), row-major.
    public let mouse: [Float]
    public func probability(step: Int, _ i: Int) -> Float { held[step * heldCount + i] }

    /// Executable actions, one per act step. Each key and pointer event draws one random number for
    /// the whole plan (held where its probability is above it), so a key stays held through a run
    /// of likely steps instead of flickering. At most the model's simultaneous keys and pointer
    /// events are held at once (the likeliest). `random`: one value in 0..<1 per held channel
    /// (nil = 0.5 everywhere: the most likely plan).
    public func actions(space: ActionSpaceConfig, random: [Float]? = nil) -> [TimestepAction] {
        let nk = space.keys.count
        return (0 ..< steps).map { h in
            var on = (0 ..< heldCount).map { i in probability(step: h, i) > (random?[i] ?? 0.5) }
            func cap(_ range: Range<Int>, _ limit: Int) {
                let chosen = range.filter { on[$0] }
                guard chosen.count > limit else { return }
                let keep = Set(chosen.sorted { probability(step: h, $0) > probability(step: h, $1) }.prefix(limit))
                for i in chosen where !keep.contains(i) { on[i] = false }
            }
            cap(0 ..< nk, space.keySlots)
            cap(nk ..< heldCount, space.pointerSlots)
            return space.planAction(held: on, mouseX: Double(mouse[2 * h]), mouseY: Double(mouse[2 * h + 1]))
        }
    }
}

/// Streams a `PolicyModel` one timestep at a time with a fixed-size KV cache that holds the last
/// `contextSteps` timesteps (the model's temporal memory) - nothing is ever re-processed.
///
/// Each call runs **one** backbone pass of `tokensPerStep` tokens: the previous step's action
/// tokens followed by this frame's `[text, image, thinking, a_out]`. This is exactly equivalent
/// to Pixel2Play's two passes per frame because no token can see same-step actions except other
/// action tokens. Keys are cached with RoPE applied; positions are periodically re-based so they
/// never grow large enough to lose precision.
public final class PolicyStepper {
    public let model: PolicyModel
    public let contextSteps: Int
    public var temperature: Float = 1
    /// When false, past actions are hidden from the model (it decides from what it sees only).
    public var useActionHistory = true
    /// Good-moves models: the label asked for every step (1 = good; nil = none, as trained without one).
    public var quality: Int32?
    /// Flow mouse heads: noise scale of the drawn path (nil = follows the temperature, at most 1).
    public var flowNoise: Float?
    /// RoPE positions are rebased once they exceed this. fp32 rotation angles lose ~position × 6e-8
    /// radians: 0.004 at 2^16 (training never goes past a few thousand), 0.06 at 2^20. Rebasing is
    /// one cheap rotation of the cache every couple of minutes.
    public var rebaseThreshold = 1 << 16

    private let layout: PolicyLayout
    let tps: Int
    let capacityBlocks: Int
    private let capacity: Int
    var keys: [MLXArray]
    var values: [MLXArray]
    /// Step index whose tokens each cache block holds (-1 = empty), for the inside view's memory.
    var blockStep: [Int]
    /// This step's chosen action (`[1, slots]`), for the inside view.
    var lastChosen: MLXArray
    private var slotPos: [Int32]
    private var slotValid: [Bool]
    private(set) var stepIndex = 0
    private var positionShift = 0
    private var previous: MLXArray
    /// Plans: what happened since the last look (`[1, planWidth]`), the past-action summary.
    private var previousPlan: MLXArray
    private var language: LanguageInputs?
    private var textCacheKey: [Float]?
    private var textToken: MLXArray?
    // Per-step pieces compiled once with fixed shapes (weights captured as constants): far fewer
    // GPU dispatches than op-by-op execution, which matters when the GPU is shared with a game.
    private lazy var compiledVision: ([MLXArray]) -> [MLXArray] = {
        let m = model
        return compile { a in [m.imageTokens(a[0])] }
    }()

    /// The stem alone (`[1, s, s, C]` features), for the inside view's heatmaps.
    lazy var compiledStem: ([MLXArray]) -> [MLXArray] = {
        let m = model
        return compile { a in [m.vision.stem(m.normalize(a[0]))] }
    }()

    /// The inside view's gradient passes, compiled once (shapes are fixed every step).
    lazy var compiledDecisionGrad: ([MLXArray]) -> [MLXArray] = compile { [unowned self] a in
        let chosen = a[7]
        return [grad { (f: MLXArray) -> MLXArray in self.chosenLogProb(self.pass([f] + Array(a.dropFirst())), chosen: chosen) }(a[0])]
    }
    lazy var compiledActionGrad: ([MLXArray]) -> [MLXArray] = compile { [unowned self] a in
        let w = Array(a.suffix(5)), rest = Array(a.dropFirst().dropLast(5))
        return [grad { (f: MLXArray) -> MLXArray in self.score(self.pass([f] + rest), w) }(a[0])]
    }

    /// One compiled token function per extra camera view (fixed shapes).
    private var compiledViews: [String: ([MLXArray]) -> [MLXArray]] = [:]

    /// Extra views' tokens `[1, V, D]` for this step (token mode), nil without token views.
    /// `frames`: uint8 `[s, s, 3]` per view id; a view without a picture uses its "missing" token.
    public func viewTokens(_ frames: [String: MLXArray]?) -> MLXArray? {
        let m = model
        let views = m.tokenViews
        guard !views.isEmpty else { return nil }
        let toks = views.map { v -> MLXArray in
            guard let f = frames?[v.id], f.dim(0) == v.size else { return m.viewToken(v.id, frames: nil, present: nil, count: 1) }
            let id = v.id
            let fn = compiledViews[id] ?? compile { a in [m.viewToken(id, frames: a[0], present: nil, count: 1)] }
            compiledViews[id] = fn
            return fn([f.reshaped(1, f.dim(0), f.dim(1), f.dim(2))])[0]
        }
        return concatenated(toks, axis: 0).reshaped(1, views.count, m.width)
    }

    private lazy var compiledMask: ([MLXArray]) -> [MLXArray] = {
        let tps = self.tps, img = Int32(layout.imageTypeCount), aOut = Int32(layout.aOutIndex), hist = Int32(contextSteps - 1)
        return compile { a in
            let t = MLXArray(Int32(tps))
            let qPos = a[0], kPos = a[1], valid = a[2]
            let qs = floorDivide(qPos, t).expandedDimensions(axis: 1), qr = (qPos % t).expandedDimensions(axis: 1)
            let ks = floorDivide(kPos, t).expandedDimensions(axis: 0), kr = (kPos % t).expandedDimensions(axis: 0)
            return [PolicyLayout.maskOps(qs: qs, qr: qr, ks: ks, kr: kr, imageTypes: img, aOut: aOut, history: hist) .&& valid.expandedDimensions(axis: 0)]
        }
    }()

    private lazy var compiledQKV: [([MLXArray]) -> [MLXArray]] = model.backbone.map { layer in
        compile { a in
            let (q, k, v) = layer.attention.projectQKV(layer.attentionNorm(a[0]), ropeOffset: a[1])
            return [q, k, v]
        }
    }

    private lazy var compiledAttendFFN: [([MLXArray]) -> [MLXArray]] = model.backbone.map { layer in
        compile { a in
            let h = a[0] + layer.attention.attend(a[1], a[2], a[3], mask: a[4])
            return [h + layer.ffn(layer.ffnNorm(h))]
        }
    }

    /// Sampling loop compiled once (weights are captured as constants; recreate the stepper after reloading weights).
    private lazy var compiledDecode: ([MLXArray]) -> [MLXArray] = makeDecoder(withMemory: false)
    private lazy var compiledDecodeWithMemory: ([MLXArray]) -> [MLXArray] = makeDecoder(withMemory: true)

    private func makeDecoder(withMemory: Bool) -> ([MLXArray]) -> [MLXArray] {
        let m = model
        let S = m.actions.slotCount, D = m.width
        let counts = m.actions.slotClassCounts
        let space = m.actions
        return compile { (inputs: [MLXArray]) -> [MLXArray] in
            let aOut = inputs[0], u = inputs[1], temp = inputs[2], allowed = inputs[3]
            let memory = withMemory ? inputs[4] : nil, memoryMask = withMemory ? inputs[5] : nil
            var embs: [MLXArray] = []
            var out: [MLXArray] = []
            var logp = MLXArray(Float(0))
            for s in 0 ..< S {
                let h = m.decoder.run(aOut: aOut, inputs: embs.isEmpty ? nil : concatenated(embs, axis: 1), memory: memory, memoryMask: memoryMask)
                let logits = m.headLogits(slot: s, h[0..., h.dim(1) - 1, 0...]).asType(.float32)
                let mask = Self.slotMask(s, allowed: allowed, previous: out.last, space: space, classes: counts[s])
                let g = -log(-log(u[s, 0 ..< counts[s]]))
                let scaled = which(mask, logits / temp, MLXArray(ActionMasking.blocked))
                let cls = argMax(scaled + g, axis: -1).asType(.int32)
                logp = logp + Self.chosenLogProb(scaled, cls)
                out.append(cls)
                embs.append(m.embedSlot(s, cls).reshaped(1, 1, D))
            }
            return [concatenated(out, axis: 0), logp]
        }
    }

    /// `log softmax(z)[cls]` for logits `[1, C]` (already masked and tempered) and class `[1]`.
    static func chosenLogProb(_ z: MLXArray, _ cls: MLXArray) -> MLXArray {
        let lsm = z - logSumExp(z, axis: -1, keepDims: true)
        return takeAlong(lsm, cls.reshaped(1, 1), axis: -1).sum()
    }

    /// Also compute the value head's estimate each step (`StepResult.value`), for RL episodes.
    public var computesValue = false

    private func valueEstimate(_ aOutState: MLXArray) -> MLXArray? {
        guard computesValue, let head = model.rlValue else { return nil }
        return head(aOutState).reshaped(-1)[0]
    }

    /// Classes slot `s` may take: its row of `allowed` (`[S, maxC]`) and, past the first slot of a
    /// key or pointer group, the sorted-set rule after the previous slot's class.
    static func slotMask(_ s: Int, allowed: MLXArray, previous: MLXArray?, space: ActionSpaceConfig, classes: Int) -> MLXArray {
        var mask = allowed[s, 0 ..< classes]
        let ks = space.keySlots, ps = space.pointerSlots
        let inGroup = (s > 0 && s < ks) || (s > ks && s < ks + ps)
        if inGroup, let previous { mask = mask .&& ActionMasking.sequence(previous: previous, classes: classes) }
        return mask
    }

    /// What the model may do (sorted key / pointer sets always apply). nil = the model's own
    /// limits (`ActionConstraints(space:)`). Reinforcement learning stores these with each episode.
    public var constraints: ActionConstraints? {
        didSet { allowedTable = nil }
    }
    private var allowedTable: MLXArray?
    private var allowed: MLXArray {
        if let t = allowedTable { return t }
        let t = ActionMasking.slotTable(model.actions, constraints ?? ActionConstraints(space: model.actions))
        eval(t)
        allowedTable = t
        return t
    }
    /// Backbone output at `a_out` from the last step (diagnostics).
    public private(set) var lastAOutState: MLXArray?

    public init(model: PolicyModel, contextSteps: Int? = nil) {
        self.model = model
        self.contextSteps = contextSteps ?? model.architecture.contextSteps
        layout = model.layout
        tps = layout.tokensPerStep
        let blocks = self.contextSteps + 2
        let cap = blocks * model.layout.tokensPerStep
        capacityBlocks = blocks
        capacity = cap
        let a = model.architecture
        let dt = model.computeDType
        // Live inference uses fixed weights: fold the stem's BatchNorms into its convs once.
        if !model.training { model.vision.prepareInference(dtype: dt) }
        keys = (0 ..< a.layers).map { _ in MLXArray.zeros([1, a.resolvedKVHeads, cap, a.headDim], dtype: dt) }
        values = (0 ..< a.layers).map { _ in MLXArray.zeros([1, a.resolvedKVHeads, cap, a.headDim], dtype: dt) }
        slotPos = Array(repeating: 0, count: cap)
        slotValid = Array(repeating: false, count: slotPos.count)
        previous = MLXArray.zeros([1, model.actions.slotCount], dtype: .int32)
        previousPlan = MLXArray.zeros([1, model.actions.planWidth])
        blockStep = Array(repeating: -1, count: blocks)
        lastChosen = MLXArray.zeros([1, model.actions.slotCount], dtype: .int32)
    }

    /// Clears temporal memory (new episode).
    public func reset() {
        for i in keys.indices { keys[i] = MLXArray.zeros(like: keys[i]); values[i] = MLXArray.zeros(like: values[i]) }
        slotValid = Array(repeating: false, count: slotValid.count)
        blockStep = Array(repeating: -1, count: blockStep.count)
        stepIndex = 0
        positionShift = 0
        previous = MLXArray.zeros([1, model.actions.slotCount], dtype: .int32)
        previousPlan = MLXArray.zeros([1, model.actions.planWidth])
    }

    public var stepsTaken: Int { stepIndex }

    /// Current screen text / typing inputs (shapes without the leading batch/time dims: `[K, 768]`,
    /// `[K, 5]`, `[K]`, `[L]`). Kept until replaced.
    public func setLanguage(_ l: LanguageInputs?) { language = l }

    /// Runs one timestep.
    /// - frame: uint8 `[H, W, 3]` at the model's resolution.
    /// - text: 768-d instruction embedding, or nil for "no instruction".
    /// - previousAction: what actually happened during the last step (defaults to what the model sampled).
    /// - forced: teacher-forced classes for this step's decoder (parity tests / replay evaluation).
    /// - observation: the environment's inputs for this step (`[K]` values, slots and presence), for
    ///   models trained in a game; nil = none.
    /// - previousPlan: plan models: what happened since the last look (`ActionSpaceConfig.planSummary`
    ///   of the executed act steps); nil keeps the last one.
    public func step(frame: MLXArray, text: [Float]?, previousAction: [Int32]? = nil, previousPlan: [Float]? = nil, forced: [Int32]? = nil,
                     thinkingExtra: MLXArray? = nil, returnLogits: Bool = false, imageToken: MLXArray? = nil,
                     observation: ObservationInputs? = nil, views: [String: MLXArray]? = nil, insight request: InsightRequest? = nil) -> StepResult {
        rebaseIfNeeded()
        let m = model
        let D = m.width, S = m.actions.slotCount
        var lang: LanguageInputs?
        if let l = language {
            lang = LanguageInputs(screenEmbeddings: l.screenEmbeddings?.expandedDimensions(axis: 0), screenBoxes: l.screenBoxes?.expandedDimensions(axis: 0),
                                  screenMask: l.screenMask?.expandedDimensions(axis: 0), typingBytes: l.typingBytes?.expandedDimensions(axis: 0))
        }
        let langTokens = m.languageTokens(lang, leading: [1])
        var thinkingExtra = thinkingExtra
        if let s = langTokens?.summary { thinkingExtra = thinkingExtra.map { $0.reshaped(1, -1) + s } ?? s }
        if let o = observation, let e = m.observationExtra(ObservationInputs(values: o.values.reshaped(1, -1), slots: o.slots.reshaped(1, -1),
                                                                             present: o.present.reshaped(1, -1))) {
            thinkingExtra = thinkingExtra.map { $0.reshaped(1, -1) + e } ?? e
        }
        if let q = quality, let e = m.qualityExtra(q) { thinkingExtra = thinkingExtra.map { $0.reshaped(1, -1) + e } ?? e }
        if let p = previousAction { previous = MLXArray(p).reshaped(1, S) }

        // Tokens: actions(t-1) (none when past actions are off) then [text, image(s), thinking, a_out](t).
        let H = layout.slots, K = m.architecture.imageTokenCount
        let plans = m.architecture.usesPlans
        if let p = previousPlan { self.previousPlan = MLXArray(p).reshaped(1, m.actions.planWidth) }
        let act = plans
            ? m.planHistoryTokens(self.previousPlan, keep: useActionHistory ? nil : MLXArray([false]))
            : m.historyTokens(m.actionEmbeddings(previous), keep: useActionHistory ? nil : MLXArray([false]))
        let txt = textTokenFor(text)
        // The inside view's heatmaps need the stem's feature grid: build the token from it.
        var features: MLXArray?, eyesCLS: MLXArray?
        let img: MLXArray
        if imageToken == nil, request?.needsFeatures == true {
            let (f, cls, t) = featuresAndToken(frame)
            features = f; eyesCLS = cls
            img = t.reshaped(1, K, D)
        } else {
            img = (imageToken ?? compiledVision([frame.reshaped(1, frame.dim(0), frame.dim(1), frame.dim(2))])[0]).reshaped(1, K, D)
        }
        var think = m.thinking.expandedDimensions(axis: 0)
        if let extra = thinkingExtra {
            let first = think[0..., 0 ..< 1, 0...] + extra.reshaped(1, 1, D).asType(think.dtype)
            think = m.architecture.thinkingTokens > 1 ? concatenated([first, think[0..., 1..., 0...]], axis: 1) : first
        }
        if let vt = viewTokens(views) { think = concatenated([think, vt.asType(think.dtype)], axis: 1) }
        let aOut = m.actionOut.expandedDimensions(axis: 0)
        var x = concatenated((act.map { [$0.reshaped(1, H, D)] } ?? []) + [txt.reshaped(1, 1, D), img.asType(txt.dtype), think, aOut], axis: 1)

        // Positions (absolute, shifted): token (step s, slot r) sits at tps*(s+1) + r - shift.
        let blockStart = tps * stepIndex + layout.aOutIndex + 1 - positionShift
        let block = stepIndex % capacityBlocks
        let first = block * tps
        for j in 0 ..< tps {
            slotPos[first + j] = Int32(blockStart + j)
            // At t = 0 there is no previous step: its action tokens are placeholders nobody may read.
            slotValid[first + j] = !(stepIndex == 0 && j < H)
        }
        blockStep[block] = stepIndex
        let qPos = MLXArray(Int32(blockStart) ..< Int32(blockStart + tps))
        let mask = compiledMask([qPos, MLXArray(slotPos), MLXArray(slotValid)])[0]
        let offset = MLXArray(Int32(blockStart))

        let blockTokens = x
        var queries: [MLXArray] = []
        for l in m.backbone.indices {
            let qkv = compiledQKV[l]([x, offset])
            if request?.memory == true { queries.append(qkv[0][0..., 0..., (tps - 1) ..< tps, 0...]) }
            keys[l][0..., 0..., first ..< first + tps, 0...] = qkv[1]
            values[l][0..., 0..., first ..< first + tps, 0...] = qkv[2]
            x = compiledAttendFFN[l]([x, qkv[0], keys[l], values[l], mask])[0]
        }
        let aOutState = x[0..., tps - 1, 0...] // a_out is the last token of the pass
        lastAOutState = aOutState

        // Plans: the next act steps from a_out, no slot-by-slot decoding.
        if plans, let head = m.planHead {
            let nH = m.actions.planHeldCount
            let raw = head(aOutState.reshaped(1, D)).reshaped(head.steps, head.outputs).asType(.float32)
            let held = sigmoid(raw[0..., 0 ..< nH] / max(Float(temperature), 1e-4))
            // a flow mouse head draws the path (noise follows the temperature: 0 = its steadiest path)
            let mouse = head.flow.map { $0.sample(state: aOutState.reshaped(1, D), noiseScale: flowNoise ?? min(1, Float(temperature))).reshaped(head.steps, 2) }
                ?? tanh(raw[0..., nH...])
            let v = valueEstimate(aOutState)
            eval([held, mouse] + (v.map { [$0] } ?? []), keys, values)
            var result = StepResult(classes: [], logits: nil)
            result.plan = PlanOutput(steps: head.steps, heldCount: nH, held: held.asArray(Float.self), mouse: mouse.asArray(Float.self))
            result.value = v?.item(Float.self)
            if let request {
                result.insight = insight(request, inputs: blockTokens, offset: offset, mask: mask, first: first, features: features, eyesCLS: eyesCLS, queries: queries,
                                         aOutState: aOutState, lang: langTokens, chosen: Array(repeating: 0, count: S), frame: frame)
            }
            stepIndex += 1
            return result
        }

        // Autoregressive decoding: one decoder pass per slot (recomputing the ≤9-token prefix is
        // as cheap as caching because the decoder is weight-bandwidth bound).
        let memory = langTokens?.memory, memoryMask = langTokens?.mask
        if forced == nil && !returnLogits {
            let maxC = m.actions.slotClassCounts.max()!
            let u = MLXRandom.uniform(low: Float(1e-9), high: 1, [S, maxC])
            let decoded = memory != nil
                ? compiledDecodeWithMemory([aOutState, u, MLXArray(max(temperature, 1e-4)), allowed, memory!, memoryMask!])
                : compiledDecode([aOutState, u, MLXArray(max(temperature, 1e-4)), allowed])
            let classes = decoded[0], logp = decoded[1]
            let v = valueEstimate(aOutState)
            eval([classes, logp] + (v.map { [$0] } ?? []), keys, values)
            let c = canonical(classes.asArray(Int32.self))
            previous = MLXArray(c).reshaped(1, S)
            var result = StepResult(classes: c, logits: nil)
            result.logProb = logp.item(Float.self)
            result.value = v?.item(Float.self)
            if let request {
                result.insight = insight(request, inputs: blockTokens, offset: offset, mask: mask, first: first, features: features, eyesCLS: eyesCLS, queries: queries,
                                         aOutState: aOutState, lang: langTokens, chosen: c, frame: frame)
            }
            stepIndex += 1
            return result
        }
        var inputs: [MLXArray] = []
        var sampled: [MLXArray] = []
        var allLogits: [MLXArray] = []
        var logp = MLXArray(Float(0))
        let counts = m.actions.slotClassCounts
        for s in 0 ..< S {
            let h = m.decoder.run(aOut: aOutState, inputs: inputs.isEmpty ? nil : concatenated(inputs, axis: 1), memory: memory, memoryMask: memoryMask)
            let logits = m.headLogits(slot: s, h[0..., h.dim(1) - 1, 0...]).asType(.float32)
            let cls: MLXArray
            // Returned logits stay raw (parity checks); sampling is constrained like the compiled path.
            let mask = Self.slotMask(s, allowed: allowed, previous: sampled.last, space: m.actions, classes: counts[s])
            let scaled = which(mask, temperature > 0 ? logits / temperature : logits, MLXArray(ActionMasking.blocked))
            if let f = forced {
                cls = MLXArray([f[s]])
            } else if temperature <= 0 {
                cls = argMax(scaled, axis: -1).asType(.int32)
            } else {
                let u = MLXRandom.uniform(low: Float(1e-9), high: 1, logits.shape)
                cls = argMax(scaled - log(-log(u)), axis: -1).asType(.int32)
                logp = logp + Self.chosenLogProb(scaled, cls)
            }
            sampled.append(cls)
            if returnLogits { allLogits.append(logits) }
            inputs.append(m.embedSlot(s, cls).reshaped(1, 1, D))
        }
        let classes = concatenated(sampled, axis: 0)
        let v = valueEstimate(aOutState)
        let sampledLogp = forced == nil && temperature > 0
        eval([classes, logp] + allLogits + (v.map { [$0] } ?? []), keys, values)
        let c = forced ?? canonical(classes.asArray(Int32.self))
        previous = MLXArray(c).reshaped(1, S)
        var result = StepResult(classes: c, logits: returnLogits ? allLogits.map { $0.asArray(Float.self) } : nil)
        result.logProb = sampledLogp ? logp.item(Float.self) : nil
        result.value = v?.item(Float.self)
        if let request {
            result.insight = insight(request, inputs: blockTokens, offset: offset, mask: mask, first: first, features: features, eyesCLS: eyesCLS, queries: queries,
                                     aOutState: aOutState, lang: langTokens, chosen: c, frame: frame)
        }
        stepIndex += 1
        return result
    }

    private func insight(_ request: InsightRequest, inputs x: MLXArray, offset: MLXArray, mask: MLXArray, first: Int, features: MLXArray?,
                         eyesCLS: MLXArray?, queries: [MLXArray], aOutState: MLXArray, lang: (summary: MLXArray?, memory: MLXArray, mask: MLXArray)?,
                         chosen c: [Int32], frame: MLXArray) -> Insight {
        let m = model
        let S = m.actions.slotCount, D = m.width, H = layout.slots, K = m.architecture.imageTokenCount
        lastChosen = MLXArray(c).reshaped(1, S)
        // the step's tokens: actions(t-1), text, image(s), thinking (and views), a_out. Without past
        // actions the text token stands in for them (the re-run leaves it out again).
        let txt = x[0..., H ..< H + 1, 0...]
        let act = H > 0 ? x[0..., 0 ..< H, 0...] : txt
        let think = x[0..., (H + 1 + K) ..< (x.dim(1) - 1), 0...], aOut = x[0..., (x.dim(1) - 1)..., 0...]
        let ctx = InsightContext(act: act, txt: txt, think: think, aOut: aOut, offset: offset, mask: mask, first: first, features: features,
                                 eyesCLS: eyesCLS, queries: queries, aOutState: aOutState.reshaped(1, D), memory: lang?.memory, memoryMask: lang?.mask)
        return makeInsight(request, ctx, chosen: c, frame: frame)
    }

    /// Runs the (compiled) vision encoder on a frame and keeps the GPU clocked up between ticks.
    /// Returns the image token so a step can reuse it if no newer frame arrived.
    public func encode(frame: MLXArray) -> MLXArray {
        let t = compiledVision([frame.reshaped(1, frame.dim(0), frame.dim(1), frame.dim(2))])[0]
        eval(t)
        return t
    }

    /// Training only ever shows sorted, de-duplicated, zero-padded key / pointer sets. Sampling is
    /// constrained to that form already (`ActionMasking`); this keeps it so for forced classes too.
    func canonical(_ c: [Int32]) -> [Int32] { model.actions.canonical(c) }

    private func textTokenFor(_ text: [Float]?) -> MLXArray {
        if let t = textToken, textCacheKey == text { return t }
        let m = model
        let token: MLXArray
        if let text {
            token = m.textTokens(MLXArray(text).reshaped(1, -1), present: MLXArray([true]))
        } else {
            token = m.textTokens(MLXArray.zeros([1, m.architecture.textEmbeddingDim]), present: MLXArray([false]))
        }
        eval(token)
        textCacheKey = text
        textToken = token
        return token
    }

    private func streamingMask(qPos: MLXArray) -> MLXArray {
        let tpsA = MLXArray(Int32(tps))
        let kPos = MLXArray(slotPos)
        let qs = floorDivide(qPos, tpsA).expandedDimensions(axis: 1), qr = (qPos % tpsA).expandedDimensions(axis: 1)
        let ks = floorDivide(kPos, tpsA).expandedDimensions(axis: 0), kr = (kPos % tpsA).expandedDimensions(axis: 0)
        let rule = PolicyLayout.maskOps(qs: qs, qr: qr, ks: ks, kr: kr, imageTypes: Int32(layout.imageTypeCount),
                                        aOut: Int32(layout.aOutIndex), history: Int32(contextSteps - 1))
        return rule .&& MLXArray(slotValid).expandedDimensions(axis: 0)
    }

    /// Keeps RoPE positions small: rotates every cached key back by a multiple of the step size.
    private func rebaseIfNeeded() {
        let next = tps * (stepIndex + 2) - positionShift
        guard next > rebaseThreshold else { return }
        let shift = (next - 4 * tps * (contextSteps + 2)) / tps * tps
        let a = model.architecture
        for l in keys.indices {
            let k = keys[l].reshaped(-1, 1, a.headDim)
            keys[l] = MLXFast.RoPE(k, dimensions: a.headDim, traditional: true, base: 10_000, scale: 1, offset: -shift)
                .reshaped(keys[l].shape)
        }
        for i in slotPos.indices { slotPos[i] -= Int32(shift) }
        positionShift += shift
        eval(keys)
    }
}
