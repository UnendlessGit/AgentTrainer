import ATCore
import Foundation
import MLX
import MLXNN

/// What the inside view asks the stepper to work out for a step (all optional; nothing is computed
/// for steps without a request, so the normal path costs exactly what it did before).
public struct InsightRequest: Sendable, Hashable {
    public enum Heatmap: String, Sendable, Codable, CaseIterable {
        /// No heatmap.
        case none
        /// What drives the decision: gradient × activation on the stem's feature grid for the action
        /// just chosen (one small backward pass through this step).
        case decision
        /// What the eye picks up: each grid cell's share of the image token (forward only, cheap).
        case encoding
    }

    public var heatmap = Heatmap.none
    /// One decision heatmap per likely action (keys, clicks, mouse direction).
    public var perAction = false
    /// Key, click and mouse probabilities and confidence.
    public var intents = true
    /// How much the decision draws on each moment of the memory.
    public var memory = false
    /// The decision state (`a_out`), for the mind map.
    public var state = false
    /// Occlusion test: blank each grid cell, re-run the step, measure the drop (slow: Library only).
    public var occlusion = false
    /// Also the encoding heatmap, next to a decision one (Library, to switch between them).
    public var alsoEncoding = false
    /// Per-action maps: refresh only this one (by position, wrapping), or all of them when nil. Live
    /// views refresh one per update in turn, so each update costs a single backward pass.
    public var actionSlice: Int?

    public init(heatmap: Heatmap = .none, perAction: Bool = false, intents: Bool = true, memory: Bool = false, state: Bool = false, occlusion: Bool = false,
                alsoEncoding: Bool = false) {
        self.heatmap = heatmap; self.perAction = perAction; self.intents = intents; self.memory = memory; self.state = state; self.occlusion = occlusion
        self.alsoEncoding = alsoEncoding
    }

    var needsFeatures: Bool { heatmap != .none || perAction || occlusion || alsoEncoding }
    var needsGradients: Bool { heatmap == .decision || perAction }
}

/// The model's inside view for one step.
public struct Insight: Sendable {
    public struct Likelihood: Sendable, Hashable, Identifiable {
        public var id: String
        public var label: String
        public var p: Float
        public init(id: String, label: String, p: Float) { self.id = id; self.label = label; self.p = p }
    }

    public struct ActionHeat: Sendable, Identifiable {
        public var id: String
        public var label: String
        public var values: [Float]
        public init(id: String, label: String, values: [Float]) { self.id = id; self.label = label; self.values = values }
    }

    public struct Mouse: Sendable, Hashable {
        /// Relative: expected movement, -1…1 of the largest movement bin (x right, y down).
        /// Absolute: expected pointer position, 0…1 of the window.
        public var x: Float, y: Float
        /// Spread (standard deviation) in the same units.
        public var spreadX: Float, spreadY: Float
        public var absolute: Bool
        public init(x: Float, y: Float, spreadX: Float, spreadY: Float, absolute: Bool) {
            self.x = x; self.y = y; self.spreadX = spreadX; self.spreadY = spreadY; self.absolute = absolute
        }
    }

    /// Side of the square feature grid (12 at 192 px, 16 at 256 px).
    /// Heatmap rows (`grid`) and columns (`gridColumns`; 0 = square, as many as rows). Row-major.
    public var grid = 0
    public var gridColumns = 0
    public var columns: Int { gridColumns > 0 ? gridColumns : grid }
    /// Main heatmap, `grid × columns`, 0…1 (nil without one).
    public var heat: [Float]?
    public var heatKind = InsightRequest.Heatmap.none
    /// Per-action maps worked out this time (all of them, or the one in turn).
    public var actionHeats: [ActionHeat] = []
    /// Every action that currently has a per-action map (ids and labels), in colour order.
    public var actionTargets: [ActionHeat] = []
    /// Likely keys / clicks, most likely first (probability the key is part of the action).
    public var keys: [Likelihood] = []
    public var pointer: [Likelihood] = []
    public var mouse: Mouse?
    /// 0 (guessing) … 1 (certain): one minus the slots' mean normalised entropy.
    public var confidence: Float = 0
    /// How much the decision draws on each past step, by age in steps (0 = now). Sums to 1.
    public var memory: [Float] = []
    /// Occlusion map, `grid × columns`, 0…1 (drop in the chosen action's probability).
    public var occlusion: [Float]?
    /// Encoding heatmap when asked for next to another one (`alsoEncoding`).
    public var encoding: [Float]?
    /// The decision state (`a_out`), for the mind map.
    public var state: [Float]?
    /// Probability of exactly the action it chose (all slots together).
    public var chosenProbability: Float?
    /// The same, recomputed by re-running the step from the image features (tests: must match).
    public var rerunProbability: Float?
    /// Time spent working it out.
    public var milliseconds: Double = 0

    public init() {}
}

/// What a step keeps so its inside view can be worked out right after it (same caches).
struct InsightContext {
    let act: MLXArray, txt: MLXArray, think: MLXArray, aOut: MLXArray
    let offset: MLXArray, mask: MLXArray
    let first: Int
    /// The vision grid the heatmaps are over: stem features `[1, rows, cols, C]`, or the pretrained
    /// eyes' patch outputs `[1, rows, cols, D_enc]` (with their CLS output in `eyesCLS`).
    let features: MLXArray?
    let eyesCLS: MLXArray?
    let queries: [MLXArray]
    let aOutState: MLXArray
    let memory: MLXArray?, memoryMask: MLXArray?
}

extension PolicyStepper {
    /// The vision grid (stem features `[1, rows, cols, C]`, or the eyes' patch outputs and CLS) and
    /// the image token(s) built from it (equal to the normal ones).
    func featuresAndToken(_ frame: MLXArray) -> (MLXArray, MLXArray?, MLXArray) {
        let m = model
        let f1 = frame.reshaped(1, frame.dim(0), frame.dim(1), frame.dim(2))
        if let eyes = m.eyes {
            let (cls, grid) = eyes.patchGrid(f1)
            return (grid, cls, imageTokens(grid: grid, cls: cls))
        }
        let f = compiledStem([f1])[0]
        return (f, nil, m.vision.tokens(flat: f.reshaped(1, -1)) + m.imgPos)
    }

    /// Image tokens `[1, K, D]` from the vision grid (and the eyes' CLS output).
    func imageTokens(grid A: MLXArray, cls: MLXArray?) -> MLXArray {
        let m = model
        if let eyes = m.eyes, let cls { return eyes.tokens(fromFeatures: ViTEyes.cachedForm(cls: cls, grid: A)) + m.imgPos }
        return m.vision.tokens(flat: A.reshaped(1, -1)) + m.imgPos
    }

    func makeInsight(_ request: InsightRequest, _ ctx: InsightContext, chosen c: [Int32], frame: MLXArray) -> Insight {
        let t0 = Date()
        let m = model
        var out = Insight()
        let S = m.actions.slotCount
        let chosen = MLXArray(c).reshaped(1, S)
        // Plan models: intents and the decision map come from the plan's first act step; no per-action
        // maps or occlusion test yet.
        let plans = m.architecture.usesPlans

        // Probabilities, teacher-forced with what was chosen (the same prefixes the sampler saw).
        if request.intents && !plans {
            let logits = decoderLogits(aOut: ctx.aOutState, chosen: chosen, ctx: ctx)
            fillIntents(&out, logits)
            out.chosenProbability = exp(chosenLogProb(logits, chosen: chosen)).item(Float.self)
        }
        if request.intents && plans, let head = m.planHead {
            fillPlanIntents(&out, head(ctx.aOutState.reshaped(1, m.width))[0])
        }
        if request.memory { out.memory = memoryWeights(ctx) }
        if request.state { out.state = ctx.aOutState.asType(.float32).asArray(Float.self) }

        if let A = ctx.features {
            out.grid = A.dim(1)
            out.gridColumns = A.dim(2)
            switch request.heatmap {
            case .encoding:
                out.heat = Self.normalised(encodingHeat(A))
                out.heatKind = .encoding
            case .decision:
                let g = plans ? planDecisionGradient(A, ctx: ctx) : decisionGradient(A, ctx: ctx, chosen: chosen)
                out.heat = Self.normalised(Self.gradTimesActivation(A, g))
                out.heatKind = .decision
            case .none: break
            }
            if request.alsoEncoding { out.encoding = request.heatmap == .encoding ? out.heat : Self.normalised(encodingHeat(A)) }
            if request.perAction && !plans {
                let targets = perActionTargets(out)
                out.actionTargets = targets.map { Insight.ActionHeat(id: $0.id, label: $0.label, values: []) }
                let chosenTargets = request.actionSlice.map { i in targets.isEmpty ? [] : [targets[i % targets.count]] } ?? targets
                for target in chosenTargets {
                    let g = actionGradient(A, ctx: ctx, chosen: chosen, target: target)
                    out.actionHeats.append(Insight.ActionHeat(id: target.id, label: target.label, values: Self.normalised(Self.gradTimesActivation(A, g))))
                }
            }
            if request.occlusion && !plans {
                out.occlusion = occlusionMap(frame: frame, ctx: ctx, chosen: chosen)
                out.rerunProbability = exp(chosenLogProb(pass(features: A, ctx: ctx), chosen: chosen)).item(Float.self)
            }
        }
        out.milliseconds = Date().timeIntervalSince(t0) * 1000
        return out
    }

    // MARK: Re-running this step as a function of the image features

    /// This step's backbone and decoder, with the image token rebuilt from `features` and the memory
    /// (other steps' keys and values) held fixed. Returns the decoder's logits for every slot,
    /// teacher-forced with the chosen action.
    func pass(features A: MLXArray, ctx: InsightContext) -> PolicyLogits {
        pass(inputs(A, ctx: ctx, chosen: lastChosen), memory: ctx.memory, memoryMask: ctx.memoryMask)
    }

    /// Inputs for the (compiled) re-run, with fixed shapes every step: features, the step's other
    /// tokens, RoPE offset, the attention mask over [cache, this block], the chosen action, then each
    /// layer's cached keys and values. This block's cache copy is masked out and its keys are
    /// recomputed from the features and appended, so the gradient reaches them without splicing.
    func inputs(_ A: MLXArray, ctx: InsightContext, chosen: MLXArray) -> [MLXArray] {
        let cap = keys.first?.dim(2) ?? 0
        let cols = MLXArray(Int32(0) ..< Int32(cap))
        let inBlock = (cols .>= Int32(ctx.first)) .&& (cols .< Int32(ctx.first + tps))
        let fromCache = ctx.mask .&& logicalNot(inBlock).expandedDimensions(axis: 0)
        let ownBlock = ctx.mask[0..., ctx.first ..< ctx.first + tps]
        let mask2 = concatenated([fromCache, ownBlock], axis: 1)
        // pretrained eyes: their CLS output follows the caches (held fixed, like the memory)
        return [A, ctx.act, ctx.txt, ctx.think, ctx.aOut, ctx.offset, mask2, chosen] + keys + values + (ctx.eyesCLS.map { [$0] } ?? [])
    }

    /// The re-run on `inputs(...)` (pure: everything it uses is an input or a weight).
    func pass(_ a: [MLXArray], memory: MLXArray? = nil, memoryMask: MLXArray? = nil) -> PolicyLogits {
        let m = model
        let D = m.width, S = m.actions.slotCount
        let chosen = a[7]
        let aOutState = trunkState(a)
        let hd = m.decoder.run(aOut: aOutState.reshaped(1, D), inputs: m.actionEmbeddings(chosen).reshaped(1, S, D), memory: memory, memoryMask: memoryMask)
        return m.logits(fromDecoder: hd[0..., 0 ..< S, 0...])
    }

    /// Plan models' re-run: the plan `[steps, outputs]` (raw) from the same inputs.
    func passPlan(_ a: [MLXArray]) -> MLXArray {
        model.planHead!(trunkState(a).reshaped(1, model.width))[0]
    }

    /// The step's a_out state `[1, D]` from `inputs(...)`: the image tokens rebuilt from the grid,
    /// this step's block through the backbone against the cached memory.
    func trunkState(_ a: [MLXArray]) -> MLXArray {
        let m = model
        let D = m.width, L = m.backbone.count
        let A = a[0], act = a[1], txt = a[2], think = a[3], aOut = a[4], offset = a[5], mask = a[6]
        let img = imageTokens(grid: A, cls: m.eyes != nil ? a[8 + 2 * L] : nil).reshaped(1, m.architecture.imageTokenCount, D)
        let past = m.layout.slots > 0 ? [act.reshaped(1, m.layout.slots, D)] : []
        var x = concatenated(past + [txt.reshaped(1, 1, D), img.asType(txt.dtype), think, aOut], axis: 1)
        for (l, layer) in m.backbone.enumerated() {
            let (q, k, v) = layer.attention.projectQKV(layer.attentionNorm(x), ropeOffset: offset)
            let K = concatenated([a[8 + l], k.asType(a[8 + l].dtype)], axis: 2), V = concatenated([a[8 + L + l], v.asType(a[8 + L + l].dtype)], axis: 2)
            let h = x + layer.attention.attend(q, K, V, mask: mask)
            x = h + layer.ffn(layer.ffnNorm(h))
        }
        return x[0..., x.dim(1) - 1, 0...]
    }

    /// Off: the gradient passes run uncompiled (tests compare the two).
    nonisolated(unsafe) static var compilesInsight = true

    /// d(log-probability of the chosen action) / d(features), compiled once per stepper.
    func decisionGradient(_ A: MLXArray, ctx: InsightContext, chosen: MLXArray) -> MLXArray {
        let x = inputs(A, ctx: ctx, chosen: chosen)
        if ctx.memory != nil || !Self.compilesInsight {
            return grad { (f: MLXArray) -> MLXArray in self.chosenLogProb(self.pass([f] + Array(x.dropFirst()), memory: ctx.memory, memoryMask: ctx.memoryMask), chosen: chosen) }(A)
        }
        return compiledDecisionGrad(x)[0]
    }

    /// d(score of one action) / d(features): the target comes in as weights over each head's classes.
    func actionGradient(_ A: MLXArray, ctx: InsightContext, chosen: MLXArray, target t: Target) -> MLXArray {
        let x = inputs(A, ctx: ctx, chosen: chosen) + [MLXArray(t.wK), MLXArray(t.wP), MLXArray(t.wX), MLXArray(t.wY), MLXArray(t.isLog ? Float(1) : 0)]
        if ctx.memory != nil {
            return grad { (f: MLXArray) -> MLXArray in self.score(self.pass([f] + Array(x.dropFirst()), memory: ctx.memory, memoryMask: ctx.memoryMask), Array(x.suffix(5))) }(A)
        }
        return compiledActionGrad(x)[0]
    }

    /// An action's score from logits and target weights `[wK, wP, wX, wY, isLog]`: the log of its
    /// probability (keys and clicks, summed over slots) or the expected mouse movement along a direction.
    func score(_ l: PolicyLogits, _ w: [MLXArray]) -> MLXArray {
        let a = model.actions
        var p = (softmax(l.keys.asType(.float32), axis: -1) * w[0]).sum()
        if a.pointerSlots > 0 { p = p + (softmax(l.pointer.asType(.float32), axis: -1) * w[1]).sum() }
        let lin = (softmax(l.x.asType(.float32), axis: -1) * w[2]).sum() + (softmax(l.y.asType(.float32), axis: -1) * w[3]).sum()
        return w[4] * log(p + 1e-6) + (1 - w[4]) * lin
    }

    /// Decoder logits for every slot given `a_out` (teacher-forced with `chosen`, or with this
    /// step's chosen action kept in `lastChosen` when nil).
    private func decoderLogits(aOut: MLXArray, chosen: MLXArray?, ctx: InsightContext) -> PolicyLogits {
        let m = model
        let S = m.actions.slotCount, D = m.width
        let c = chosen ?? lastChosen
        let h = m.decoder.run(aOut: aOut.reshaped(1, D), inputs: m.actionEmbeddings(c).reshaped(1, S, D), memory: ctx.memory, memoryMask: ctx.memoryMask)
        return m.logits(fromDecoder: h[0..., 0 ..< S, 0...])
    }

    /// Sum of the chosen classes' log-probabilities over every slot.
    func chosenLogProb(_ l: PolicyLogits, chosen: MLXArray) -> MLXArray {
        let a = model.actions
        let ks = a.keySlots, ps = a.pointerSlots
        func lp(_ logits: MLXArray, _ idx: MLXArray) -> MLXArray {
            let ls = logSoftmax(logits.asType(.float32), axis: -1)
            return takeAlong(ls, idx.expandedDimensions(axis: -1), axis: -1).sum()
        }
        var total = lp(l.keys, chosen[0..., 0 ..< ks].reshaped(1, ks))
        if ps > 0 { total = total + lp(l.pointer, chosen[0..., ks ..< ks + ps].reshaped(1, ps)) }
        total = total + lp(l.x, chosen[0..., (ks + ps) ..< (ks + ps + 1)].reshaped(1, 1))
        total = total + lp(l.y, chosen[0..., (ks + ps + 1) ..< (ks + ps + 2)].reshaped(1, 1))
        return total
    }

    // MARK: Heatmaps

    /// Each grid cell's share of the image token: ‖proj(cell features only)‖ (works for quantised
    /// projections too).
    func encodingHeat(_ A: MLXArray) -> MLXArray {
        let m = model
        if let eyes = m.eyes { return eyes.patchShares(A) ?? MLXArray.zeros([A.dim(1) * A.dim(2)]) }
        let C = A.dim(3), n = A.dim(1) * A.dim(2)
        // Several image tokens: where the resampler's queries look, or each cell's share of its patch token.
        if let r = m.vision.resampler { return r.attention(A.reshaped(1, n, C))[0] }
        if let p = m.vision.patches {
            let eye = MLXArray.eye(n, dtype: A.dtype)
            let x = (eye.expandedDimensions(axis: -1) * A.reshaped(n, C).expandedDimensions(axis: 0)).reshaped(n, n * C)
            let contrib = (p(x) - p(MLXArray.zeros([1, n * C], dtype: A.dtype))).asType(.float32)
            return sqrt((contrib * contrib).sum(axes: [1, 2]))
        }
        let cells = A.reshaped(n, C)
        let eye = MLXArray.eye(n, dtype: A.dtype)
        let x = (eye.expandedDimensions(axis: -1) * cells.expandedDimensions(axis: 0)).reshaped(n, n * C)
        let proj = m.vision.proj!
        let zero = proj(MLXArray.zeros([1, n * C], dtype: A.dtype))
        let contrib = (proj(x) - zero).asType(.float32)
        return sqrt((contrib * contrib).sum(axis: -1))
    }

    /// Gradient × activation, summed over channels, negative parts dropped (Grad-CAM style).
    static func gradTimesActivation(_ A: MLXArray, _ g: MLXArray) -> MLXArray {
        return maximum((A.asType(.float32) * g.asType(.float32)).sum(axis: -1), MLXArray(Float(0))).reshaped(A.dim(1) * A.dim(2))
    }

    static func normalised(_ h: MLXArray) -> [Float] {
        let v = h.asType(.float32)
        let mx = v.max().item(Float.self)
        guard mx.isFinite, mx > 1e-12 else { return Array(repeating: 0, count: v.size) }
        return (v / mx).asArray(Float.self)
    }

    // MARK: Per-action heatmaps

    /// A likely action, as weights over each head's classes (see `score`).
    struct Target {
        let id: String
        let label: String
        var wK: [Float], wP: [Float], wX: [Float], wY: [Float]
        var isLog: Bool
    }

    private func target(_ id: String, _ label: String) -> Target {
        let a = model.actions
        return Target(id: id, label: label, wK: Array(repeating: 0, count: a.keyClasses), wP: Array(repeating: 0, count: max(1, a.pointerClasses)),
                      wX: Array(repeating: 0, count: a.xClasses), wY: Array(repeating: 0, count: a.yClasses), isLog: true)
    }

    /// Up to four likely actions: the top keys or clicks, and the mouse's main direction.
    func perActionTargets(_ insight: Insight) -> [Target] {
        let a = model.actions
        var out: [Target] = []
        for k in insight.keys.prefix(3) where k.p > 0.08 {
            guard let idx = a.keys.firstIndex(of: k.id) else { continue }
            var t = target("key:\(k.id)", k.label)
            t.wK[idx + 1] = 1
            out.append(t)
        }
        for p in insight.pointer.prefix(max(0, 3 - out.count)) where p.p > 0.08 {
            guard let idx = a.pointerEvents.firstIndex(where: { $0.rawValue == p.id }) else { continue }
            var t = target("ptr:\(p.id)", p.label)
            t.wP[idx + 1] = 1
            out.append(t)
        }
        if let mouse = insight.mouse, !mouse.absolute, a.movesMouse, out.count < 4 {
            let horizontal = abs(mouse.x) >= abs(mouse.y)
            let v = horizontal ? mouse.x : mouse.y
            if abs(v) > 0.05 {
                let sign: Float = v > 0 ? 1 : -1
                let label = horizontal ? (v > 0 ? "Mouse →" : "Mouse ←") : (v > 0 ? "Mouse ↓" : "Mouse ↑")
                let raw = Self.binCenters(horizontal ? a.mouseXEdges : a.mouseYEdges).map(Float.init)
                let scale = max(raw.map(abs).max() ?? 1, 1)
                var t = target("mouse", label)
                let w = raw.map { $0 * sign / scale }
                if horizontal { t.wX = w } else { t.wY = w }
                t.isLog = false
                out.append(t)
            }
        }
        return out
    }

    // MARK: Intents

    /// Plans: d(log-probability of the held state the first act step leans to) / d(features).
    func planDecisionGradient(_ A: MLXArray, ctx: InsightContext) -> MLXArray {
        let x = inputs(A, ctx: ctx, chosen: lastChosen)
        let nH = model.actions.planHeldCount
        let y = stopGradient((passPlan(x)[0, 0 ..< nH] .> 0).asType(.float32))
        func logSig(_ z: MLXArray) -> MLXArray { -(maximum(-z, MLXArray(Float(0))) + log1p(exp(-abs(z)))) }
        return grad { (f: MLXArray) -> MLXArray in
            let z = self.passPlan([f] + Array(x.dropFirst()))[0, 0 ..< nH].asType(.float32)
            return (y * logSig(z) + (1 - y) * logSig(-z)).sum()
        }(A)
    }

    /// Plans' intents from the plan's first act step `raw [steps, outputs]`: each key's and button's
    /// held probability, the mouse's direction, and confidence (1 − the mean binary entropy).
    func fillPlanIntents(_ out: inout Insight, _ raw: MLXArray) {
        let a = model.actions, nK = a.keys.count, nH = a.planHeldCount
        let p = sigmoid(raw[0, 0 ..< nH].asType(.float32)).asArray(Float.self)
        out.keys = a.keys.enumerated().map { i, id in Insight.Likelihood(id: id, label: KeyCatalog.info(id)?.label ?? id, p: p[i]) }
            .filter { $0.p > 0.01 }.sorted { $0.p > $1.p }
        out.pointer = a.pointerEvents.enumerated().map { i, e in Insight.Likelihood(id: e.rawValue, label: e.label, p: p[nK + i]) }
            .filter { $0.p > 0.01 }.sorted { $0.p > $1.p }
        if a.movesMouse {
            let m = tanh(raw[0, nH...].asType(.float32)).asArray(Float.self)
            out.mouse = a.mouseMode == .absolute ? Insight.Mouse(x: (m[0] + 1) / 2, y: (m[1] + 1) / 2, spreadX: 0, spreadY: 0, absolute: true)
                                                  : Insight.Mouse(x: m[0], y: m[1], spreadX: 0, spreadY: 0, absolute: false)
        }
        let h = p.map { q -> Float in let c = min(max(q, 1e-6), 1 - 1e-6); return -(c * log(c) + (1 - c) * log(1 - c)) / log(2) }
        out.confidence = max(0, min(1, 1 - h.reduce(0, +) / Float(max(h.count, 1))))
    }

    func fillIntents(_ out: inout Insight, _ l: PolicyLogits) {
        let a = model.actions
        let kp = softmax(l.keys.asType(.float32), axis: -1).reshaped(a.keySlots, a.keyClasses)
        let keyP = minimum(kp.sum(axis: 0), MLXArray(Float(1))).asArray(Float.self)
        out.keys = a.keys.enumerated().map { i, id in Insight.Likelihood(id: id, label: KeyCatalog.info(id)?.label ?? id, p: keyP[i + 1]) }
            .filter { $0.p > 0.01 }.sorted { $0.p > $1.p }
        var entropies: [MLXArray] = [Self.normEntropy(kp)]
        if a.pointerSlots > 0 {
            let pp = softmax(l.pointer.asType(.float32), axis: -1).reshaped(a.pointerSlots, a.pointerClasses)
            let ptrP = minimum(pp.sum(axis: 0), MLXArray(Float(1))).asArray(Float.self)
            out.pointer = a.pointerEvents.enumerated().map { i, e in Insight.Likelihood(id: e.rawValue, label: e.label, p: ptrP[i + 1]) }
                .filter { $0.p > 0.01 }.sorted { $0.p > $1.p }
            entropies.append(Self.normEntropy(pp))
        }
        let xp = softmax(l.x.asType(.float32), axis: -1).reshaped(-1), yp = softmax(l.y.asType(.float32), axis: -1).reshaped(-1)
        if a.movesMouse {
            entropies.append(Self.normEntropy(xp.reshaped(1, -1))); entropies.append(Self.normEntropy(yp.reshaped(1, -1)))
            if a.mouseMode == .absolute {
                let cx = MLXArray((0 ..< xp.size).map { (Float($0) + 0.5) / Float(xp.size) }), cy = MLXArray((0 ..< yp.size).map { (Float($0) + 0.5) / Float(yp.size) })
                let (mx, sx) = Self.meanStd(xp, cx), (my, sy) = Self.meanStd(yp, cy)
                out.mouse = Insight.Mouse(x: mx, y: my, spreadX: sx, spreadY: sy, absolute: true)
            } else {
                let cx = Self.binCenters(a.mouseXEdges).map(Float.init), cy = Self.binCenters(a.mouseYEdges).map(Float.init)
                let nx = max(cx.map(abs).max() ?? 1, 1), ny = max(cy.map(abs).max() ?? 1, 1)
                let (mx, sx) = Self.meanStd(xp, MLXArray(cx.map { $0 / nx })), (my, sy) = Self.meanStd(yp, MLXArray(cy.map { $0 / ny }))
                out.mouse = Insight.Mouse(x: mx, y: my, spreadX: sx, spreadY: sy, absolute: false)
            }
        }
        let mean = entropies.reduce(MLXArray(Float(0)), +) / Float(entropies.count)
        out.confidence = max(0, min(1, 1 - mean.item(Float.self)))
    }

    /// Mean normalised entropy (0…1) of rows of probabilities `[n, K]`.
    static func normEntropy(_ p: MLXArray) -> MLXArray {
        let k = Float(p.dim(-1))
        let h = -(p * log(p + 1e-9)).sum(axis: -1) / log(MLXArray(max(k, 2)))
        return h.mean()
    }

    static func meanStd(_ p: MLXArray, _ v: MLXArray) -> (Float, Float) {
        let m = (p * v).sum()
        let s = sqrt((p * (v - m) * (v - m)).sum())
        return (m.item(Float.self), s.item(Float.self))
    }

    /// Bin centres for movement edges (the outer bins get the edge ± a bin).
    static func binCenters(_ edges: [Double]) -> [Double] {
        (0 ... edges.count).map { i in
            if i == 0 { return edges[0] - (edges.count > 1 ? (edges[1] - edges[0]) / 2 : 1) }
            if i == edges.count { return edges[edges.count - 1] + (edges.count > 1 ? (edges[edges.count - 1] - edges[edges.count - 2]) / 2 : 1) }
            return (edges[i - 1] + edges[i]) / 2
        }
    }

    // MARK: Memory

    /// The `a_out` token's attention over the cache, averaged over heads and layers, summed per
    /// cached step and listed by age (0 = this step).
    func memoryWeights(_ ctx: InsightContext) -> [Float] {
        let m = model
        let row = ctx.mask[ctx.mask.dim(0) - 1]
        var total: MLXArray?
        for (l, layer) in m.backbone.enumerated() where l < ctx.queries.count {
            let q = ctx.queries[l].asType(.float32) // [1, H, 1, hd]
            var K = keys[l].asType(.float32)        // [1, kvH, cap, hd]
            let H = q.dim(1), kvH = K.dim(1)
            if kvH < H { K = repeated(K, count: H / kvH, axis: 1) }
            var scores = matmul(q, K.transposed(0, 1, 3, 2)) * layer.attention.scale // [1, H, 1, cap]
            scores = which(row.reshaped(1, 1, 1, -1), scores, MLXArray(-Float.infinity))
            let w = softmax(scores, axis: -1).mean(axis: 1).reshaped(-1)
            total = total.map { $0 + w } ?? w
        }
        guard let t = total else { return [] }
        let perBlock = (t / Float(max(1, ctx.queries.count))).reshaped(capacityBlocks, tps).sum(axis: 1).asArray(Float.self)
        var byAge = [Float](repeating: 0, count: contextSteps)
        for (b, w) in perBlock.enumerated() {
            let st = blockStep[b]
            guard st >= 0 else { continue }
            let age = stepIndex - st
            if age >= 0, age < byAge.count { byAge[age] += w }
        }
        return byAge
    }

    // MARK: Occlusion

    /// Blanks each grid cell (grey) in turn and measures how much the chosen action's probability drops.
    func occlusionMap(frame: MLXArray, ctx: InsightContext, chosen: MLXArray) -> [Float] {
        let m = model
        guard let A = ctx.features else { return [] }
        let rows = A.dim(1), cols = A.dim(2), n = rows * cols
        let H = frame.dim(0), W = frame.dim(1)
        let x = inputs(A, ctx: ctx, chosen: chosen)
        let base = exp(chosenLogProb(pass(x, memory: ctx.memory, memoryMask: ctx.memoryMask), chosen: chosen)).item(Float.self)
        let ys = (MLXArray(Int32(0) ..< Int32(H)) * Int32(rows)) / Int32(H)
        let xs = (MLXArray(Int32(0) ..< Int32(W)) * Int32(cols)) / Int32(W)
        let cell = ys.reshaped(H, 1) * Int32(cols) + xs.reshaped(1, W) // [H, W]
        var drops = [Float](repeating: 0, count: n)
        let chunk = 16
        for start in stride(from: 0, to: n, by: chunk) {
            let k = min(chunk, n - start)
            let ids = MLXArray(Int32(start) ..< Int32(start + k)).reshaped(k, 1, 1)
            let hide = (cell.expandedDimensions(axis: 0) .== ids).expandedDimensions(axis: -1) // [k, H, W, 1]
            let frames = which(hide, MLXArray(UInt8(127)), broadcast(frame.expandedDimensions(axis: 0), to: [k, H, W, 3]))
            // pretrained eyes: each blanked frame has its own CLS output too (index after the caches)
            let feats: MLXArray, cls: MLXArray?
            if let eyes = m.eyes { (cls, feats) = eyes.patchGrid(frames) } else { feats = m.vision.stem(m.normalize(frames)); cls = nil }
            let clsIndex = 8 + 2 * m.backbone.count
            for j in 0 ..< k {
                var xs = [feats[j ..< j + 1]] + Array(x.dropFirst())
                if let cls { xs[clsIndex] = cls[j ..< j + 1] }
                let p = exp(chosenLogProb(pass(xs, memory: ctx.memory, memoryMask: ctx.memoryMask), chosen: chosen)).item(Float.self)
                drops[start + j] = max(0, base - p)
            }
        }
        let mx = drops.max() ?? 0
        return mx > 1e-9 ? drops.map { $0 / mx } : drops
    }
}
