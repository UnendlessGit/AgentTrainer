import ATCore
import Foundation
import MLX
import MLXNN
import MLXRandom

/// Gated cross-attention from decoder tokens to a memory of on-screen text items and instruction
/// bytes. The gate starts at 0 (tanh), so a pretrained decoder behaves exactly as before until
/// training opens it (Flamingo-style).
final class MemoryCrossAttention: Module {
    @ModuleInfo var norm: RMSNormF32
    @ModuleInfo var query: Linear
    @ModuleInfo(key: "key_value") var keyValue: Linear
    @ModuleInfo var out: Linear
    @ParameterInfo var gate: MLXArray
    let heads: Int, headDim: Int

    init(width: Int, heads: Int) {
        self.heads = heads
        headDim = width / heads
        _norm.wrappedValue = RMSNormF32(dimensions: width)
        _query.wrappedValue = Linear(width, width, bias: false)
        _keyValue.wrappedValue = Linear(width, 2 * width, bias: false)
        _out.wrappedValue = Linear(width, width, bias: false)
        _gate.wrappedValue = MLXArray.zeros([1])
    }

    func callAsFunction(_ x: MLXArray, memory: MLXArray, mask: MLXArray) -> MLXArray {
        let N = x.dim(0), L = x.dim(1), M = memory.dim(1), D = heads * headDim
        let q = query(norm(x)).reshaped(N, L, heads, headDim).transposed(0, 2, 1, 3)
        let kv = keyValue(memory.asType(x.dtype))
        let k = kv[.ellipsis, 0 ..< D].reshaped(N, M, heads, headDim).transposed(0, 2, 1, 3)
        let v = kv[.ellipsis, D...].reshaped(N, M, heads, headDim).transposed(0, 2, 1, 3)
        let a = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: 1 / Float(headDim).squareRoot(),
                                                  mask: .array(mask.reshaped(N, 1, 1, M)))
        return x + tanh(gate).asType(x.dtype) * out(a.transposed(0, 2, 1, 3).reshaped(N, L, D))
    }
}

/// Pixel2Play's autoregressive action decoder: a small causal transformer that turns the
/// backbone's `a_out` token into one token per action slot.
final class ActionDecoder: Module {
    @ModuleInfo(key: "input_proj") var inputProj: Linear
    @ParameterInfo(key: "pos_tokens") var posTokens: MLXArray
    @ModuleInfo(key: "transformer_layers") var layers: [TransformerLayer]
    @ModuleInfo(key: "memory_attention") var memoryAttention: [MemoryCrossAttention]
    let slots: Int

    init(width: Int, layers n: Int, heads: Int, sinks: Int, slots: Int, dropout: Float, memory: Bool = false) {
        self.slots = slots
        _inputProj.wrappedValue = Linear(width, width, bias: true)
        _posTokens.wrappedValue = MLXRandom.normal([slots + 1, width]) * 3.0
        _layers.wrappedValue = (0 ..< n).map { _ in
            TransformerLayer(width: width, heads: heads, kvHeads: heads, dropout: dropout, sinks: sinks)
        }
        _memoryAttention.wrappedValue = memory ? (0 ..< n).map { _ in MemoryCrossAttention(width: width, heads: heads) } : []
    }

    static func causalMask(_ n: Int) -> MLXArray {
        let i = MLXArray(Int32(0) ..< Int32(n))
        return i.expandedDimensions(axis: 1) .>= i.expandedDimensions(axis: 0)
    }

    /// Runs the decoder over `[proj(a_out), inputs...]` and returns hidden states `[N, L, D]`
    /// (L = 1 + inputs.count). Used both teacher-forced (training) and per sampling step.
    func run(aOut: MLXArray, inputs: MLXArray?, memory: MLXArray? = nil, memoryMask: MLXArray? = nil) -> MLXArray {
        var x = inputProj(aOut).expandedDimensions(axis: 1)
        if let inputs { x = concatenated([x, inputs], axis: 1) }
        let L = x.dim(1)
        x = x + posTokens[0 ..< L].asType(x.dtype)
        let mask = Self.causalMask(L)
        for (i, layer) in layers.enumerated() {
            x = layer(x, mask: mask)
            if let memory, let memoryMask, i < memoryAttention.count { x = memoryAttention[i](x, memory: memory, mask: memoryMask) }
        }
        return x
    }
}

/// Logits for one batch of timesteps, grouped by head.
public struct PolicyLogits {
    public let keys: MLXArray     // [B, T, keySlots, keyClasses]
    public let pointer: MLXArray  // [B, T, pointerSlots, pointerClasses]
    public let x: MLXArray        // [B, T, 1, xClasses]
    public let y: MLXArray        // [B, T, 1, yClasses]
}

/// The full Pixel2Play-style policy: EfficientNet image tokens + text token + thinking token +
/// `a_out` + previous-action tokens per timestep, a block-causal transformer backbone, and an
/// autoregressive action decoder with shared action embeddings.
public final class PolicyModel: Module {
    @ModuleInfo var vision: ConvTokenizer
    @ModuleInfo(key: "backbone") var backbone: [TransformerLayer]
    @ModuleInfo(key: "text_proj") var textProj: Linear
    @ParameterInfo(key: "img_pos") var imgPos: MLXArray
    @ParameterInfo(key: "text_pos") var textPos: MLXArray
    @ParameterInfo(key: "no_text") var noText: MLXArray
    @ParameterInfo(key: "thinking") var thinking: MLXArray
    @ParameterInfo(key: "action_out") var actionOut: MLXArray
    @ParameterInfo(key: "action_pos") var actionPos: MLXArray
    /// Stands in for past actions that are hidden (history dropout, or running without history).
    @ParameterInfo(key: "action_unknown") var actionUnknown: MLXArray
    @ModuleInfo var decoder: ActionDecoder
    @ModuleInfo(key: "emb_key") var embKey: Embedding
    @ModuleInfo(key: "emb_pointer") var embPointer: Embedding
    @ModuleInfo(key: "emb_x") var embX: Embedding
    @ModuleInfo(key: "emb_y") var embY: Embedding
    @ModuleInfo(key: "head_key") var headKey: Linear
    @ModuleInfo(key: "head_pointer") var headPointer: Linear
    @ModuleInfo(key: "head_x") var headX: Linear
    @ModuleInfo(key: "head_y") var headY: Linear
    // Optional language extensions (screen text, literal typing).
    @ModuleInfo(key: "screen_item_proj") var screenItemProj: Linear?
    @ModuleInfo(key: "screen_summary") var screenSummary: Linear?
    @ModuleInfo(key: "byte_emb") var byteEmb: Embedding?
    @ParameterInfo(key: "byte_pos") var bytePos: MLXArray?
    @ParameterInfo(key: "memory_null") var memoryNull: MLXArray?
    // Reinforcement learning (models trained in a game): environment inputs and the value head.
    @ModuleInfo(key: "rl_obs") var rlObs: ObservationEncoder?
    @ModuleInfo(key: "rl_value") var rlValue: ValueHead?
    /// Good-moves labels (unknown / good / bad), added to the thinking token; starts at zero, so a
    /// model plays exactly as before until good-moves training teaches it the labels.
    @ModuleInfo(key: "rl_quality") var rlQuality: Embedding?
    // Extra camera views (token mode), keyed by ExtraView.id.
    @ModuleInfo(key: "view_tokens") var viewTokens: [String: ViewTokenizer]
    /// Training-only extra goal: predict the previous action from the a_out state (inverse dynamics).
    /// Only built when training uses it; Run and RL never create it (saved weights are ignored).
    @ModuleInfo(key: "aux_idm") public var auxPrevious: AuxActionHead?
    // Plans (hands = plans): the plan head, and past actions as one summary token per look.
    @ModuleInfo(key: "plan_head") public var planHead: PlanHead?
    /// Pretrained ViT eyes (nil: the EfficientNet stem in `vision`). Their encoder is frozen and
    /// never saved with checkpoints; it comes from the Pretrained folder (`loadEyes`).
    @ModuleInfo(key: "eyes") public var eyes: ViTEyes?
    /// Where pretrained encoders are found (set by the app and the training engine).
    nonisolated(unsafe) public static var pretrainedRoot = AppPaths.standard.pretrainedRoot
    @ModuleInfo(key: "plan_history") public var planHistory: Linear?
    @ParameterInfo(key: "plan_unknown") var planUnknown: MLXArray?

    /// Recompute activations in backward (needed to fit 10 s clips in memory).
    public var gradientCheckpointing = false
    /// Frames per clip that get gradients through the EfficientNet stem (0 = all frames).
    public var visionGradientFrames = 32
    private var layerCheckpoints: [ModuleCheckpoint<TransformerLayer>] = []

    public let architecture: PolicyArchitecture
    public let actions: ActionSpaceConfig
    public let layout: PolicyLayout
    private var maskCache: [String: MLXArray] = [:]
    /// Backbone outputs at the `a_out` positions from the last forward (diagnostics).
    public internal(set) var lastAOutStates: MLXArray?
    /// Intermediate tensors from the last forward, for parity debugging.
    public var debugTrace: [String: MLXArray] = [:]
    /// Keep `debugTrace` / `lastAOutStates` (off for compiled training, where they would be tracers).
    public var recordsDebug = true

    /// Whether the model has the reinforcement-learning parts (input encoder and value head).
    public var hasReinforcement: Bool { rlObs != nil }

    public init(architecture a: PolicyArchitecture, actions: ActionSpaceConfig, reinforcement: Bool = false, auxiliary: Bool = false) {
        self.architecture = a
        self.actions = actions
        self.layout = PolicyLayout(thinkingTokens: a.imageTypeExtras, slots: a.historyTokens(slots: actions.slotCount))
        let d = a.width
        let dropout = Float(a.dropout)
        // ViT eyes don't use the stem: it is kept (small, unused) so the module tree stays the same.
        _vision.wrappedValue = ConvTokenizer(frameSize: a.usesViT ? 32 : a.frameSize, frameHeight: a.usesViT ? 32 : a.frameHeight, width: d,
                                             stochasticDepth: Float(a.stochasticDepth), tokens: a.imageTokenCount,
                                             kind: a.resolvedImageTokenizer)
        if auxiliary { _auxPrevious.wrappedValue = AuxActionHead(width: d, actions: actions) }
        if a.usesViT { _eyes.wrappedValue = ViTEyes(kind: a.resolvedEncoder, frameSize: a.frameSize, frameHeight: a.frameHeight, tokens: a.imageTokenCount, width: d) }
        if a.usesPlans {
            _planHead.wrappedValue = PlanHead(width: d, steps: a.planSteps, outputs: actions.planWidth, held: actions.planHeldCount,
                                              layers: a.decoderLayers, heads: a.decoderHeads, sinks: a.decoderSinks, dropout: dropout,
                                              flow: a.usesFlowMouse && actions.movesMouse)
            if a.historyTokens(slots: actions.slotCount) > 0 {
                _planHistory.wrappedValue = Linear(actions.planWidth, d)
                _planUnknown.wrappedValue = MLXArray.zeros([1, d])
            }
        }
        _backbone.wrappedValue = (0 ..< a.layers).map { _ in
            TransformerLayer(width: d, heads: a.heads, kvHeads: a.resolvedKVHeads, dropout: dropout, sinks: 0)
        }
        _textProj.wrappedValue = Linear(a.textEmbeddingDim, d, bias: false)
        _imgPos.wrappedValue = MLXRandom.normal([1, d]) * 0.05
        _textPos.wrappedValue = MLXRandom.normal([1, d]) * 0.05
        _noText.wrappedValue = MLXRandom.normal([1, d]) * 0.05
        _thinking.wrappedValue = MLXRandom.normal([a.thinkingTokens, d]) * 0.05
        _actionOut.wrappedValue = MLXRandom.normal([1, d]) * 0.05
        _actionPos.wrappedValue = MLXRandom.normal([actions.slotCount, d]) * 0.05
        _actionUnknown.wrappedValue = MLXArray.zeros([actions.slotCount, d])
        // Plan models don't decode slot by slot: their classic decoder is left empty.
        _decoder.wrappedValue = ActionDecoder(width: d, layers: a.usesPlans ? 0 : a.decoderLayers, heads: a.decoderHeads,
                                              sinks: a.decoderSinks, slots: actions.slotCount, dropout: dropout, memory: a.usesDecoderMemory)
        if a.screenText {
            _screenItemProj.wrappedValue = Linear(a.textEmbeddingDim + 5, d)
            let summary = Linear(d, d)
            summary.update(parameters: ModuleParameters.unflattened(["weight": MLXArray.zeros([d, d]), "bias": MLXArray.zeros([d])]))
            _screenSummary.wrappedValue = summary
        }
        if a.literalTyping {
            let e = Embedding(embeddingCount: 257, dimensions: d)
            e.update(parameters: ModuleParameters.unflattened(["weight": MLXRandom.normal([257, d]) * 0.02]))
            _byteEmb.wrappedValue = e
            _bytePos.wrappedValue = MLXRandom.normal([a.typingBytes, d]) * 0.02
        }
        if a.usesDecoderMemory { _memoryNull.wrappedValue = MLXRandom.normal([1, d]) * 0.02 }
        if reinforcement {
            _rlObs.wrappedValue = ObservationEncoder(slots: ReinforcementSettings.inputSlots, hidden: min(256, max(64, d / 4)), width: d)
            _rlValue.wrappedValue = ValueHead(width: d)
            let q = Embedding(embeddingCount: 3, dimensions: d)
            q.update(parameters: ModuleParameters.unflattened(["weight": MLXArray.zeros([3, d])]))
            _rlQuality.wrappedValue = q
        }
        var views: [String: ViewTokenizer] = [:]
        if a.views?.mode == .tokens { for v in a.extraViews { views[v.id] = ViewTokenizer(size: v.size, width: d) } }
        _viewTokens.wrappedValue = views
        func emb(_ n: Int) -> Embedding {
            let e = Embedding(embeddingCount: n, dimensions: d)
            e.update(parameters: ModuleParameters.unflattened(["weight": MLXRandom.normal([n, d]) * 0.1]))
            return e
        }
        _embKey.wrappedValue = emb(actions.keyClasses)
        _embPointer.wrappedValue = emb(actions.pointerClasses)
        _embX.wrappedValue = emb(actions.xClasses)
        _embY.wrappedValue = emb(actions.yClasses)
        _headKey.wrappedValue = Linear(d, actions.keyClasses)
        _headPointer.wrappedValue = Linear(d, actions.pointerClasses)
        _headX.wrappedValue = Linear(d, actions.xClasses)
        _headY.wrappedValue = Linear(d, actions.yClasses)
        super.init()
    }

    public var width: Int { architecture.width }
    public var computeDType: DType { imgPos.dtype }

    /// Parameters a low-precision compute copy keeps in fp32: embedding tables, whose gradient is a
    /// scatter-add of thousands of contributions into a few rows (in bf16 that lost up to ~18%), and
    /// frozen pretrained eyes (the feature cache and Run encode in fp32 too).
    public static func keepsFP32(_ key: String) -> Bool {
        key.hasPrefix("emb_") || key.hasPrefix("byte_emb") || key.hasPrefix("rl_") || key.hasPrefix("eyes.encoder.")
    }

    /// The environment inputs' contribution to the thinking token (`[..., D]`), nil without inputs.
    func observationExtra(_ o: ObservationInputs?) -> MLXArray? {
        guard let o, let enc = rlObs else { return nil }
        var e = enc(o)
        // label 0 (unknown) adds nothing, so its row never moves from zero
        if let q = o.quality, let emb = rlQuality { e = e + (emb(q) * (q .> 0).expandedDimensions(axis: -1)).asType(e.dtype) }
        return e.asType(computeDType)
    }

    /// A good-moves label's contribution to the thinking token (`[1, D]`; nil without one).
    func qualityExtra(_ q: Int32) -> MLXArray? {
        guard let emb = rlQuality else { return nil }
        return emb(MLXArray([q])).asType(computeDType)
    }

    // MARK: Pieces shared by training and streaming

    /// uint8 `[N, H, W, 3]` RGB → `[N, K, D]` image tokens (P2P: `/255`, no mean/std). `groups`: the
    /// frames are that many clips of equal length; gradient frames are spread evenly over them.
    func imageTokens(_ frames: MLXArray, groups: Int = 1) -> MLXArray {
        let n = frames.dim(0)
        if let eyes { return eyeTokens(eyes, frames) }
        guard training, visionGradientFrames > 0, n > visionGradientFrames else {
            return vision.tokens(flat: stemChunked(normalize(frames)).reshaped(n, -1)) + imgPos
        }
        // Stem gradient sampling: every frame goes through the EfficientNet stem without gradients,
        // a random subset is recomputed with gradients (scaled by n/k so the estimate is unbiased).
        // BatchNorm statistics are frozen in training, so both passes give identical values.
        if Self.legacyStemSampling {
            let k = visionGradientFrames
            let all = stopGradient(vision.stem(normalize(frames))).reshaped(n, -1)
            let order = argSort(MLXRandom.uniform(0 ..< 1, [n]))[0 ..< k]
            let sub = vision.stem(normalize(frames[order])).reshaped(k, -1)
            let mixed = all.at[order].add((sub - stopGradient(sub)) * (Float(n) / Float(k)))
            return vision.tokens(flat: mixed) + imgPos
        }
        // Each frame goes through the stem once: the k sampled frames with gradients, the rest
        // without. The sampled frames' gradient is scaled by n/k; `(sub − stopGradient(sub))` is
        // exactly zero, so their values are untouched. Sampling is stratified by clip (the same
        // number from each), so every clip of the batch steers the stem every step.
        let g = Self.stratifiedStemSampling && groups > 1 && n % groups == 0 && visionGradientFrames >= groups ? groups : 1
        let per = n / g, kg = visionGradientFrames / g, k = kg * g
        let order = argSort(MLXRandom.uniform(0 ..< 1, [g, per]), axis: -1).asType(.int32) + (MLXArray(Int32(0) ..< Int32(g)) * Int32(per)).expandedDimensions(axis: 1)
        let gradIdx = order[0..., 0 ..< kg].reshaped(-1), restIdx = order[0..., kg...].reshaped(-1)
        let perm = concatenated([gradIdx, restIdx], axis: 0)
        let sub = vision.stem(normalize(frames[gradIdx])).reshaped(k, -1)
        let rest = stopGradient(stemChunked(normalize(frames[restIdx]))).reshaped(n - k, -1)
        let scaled = sub + (sub - stopGradient(sub)) * (Float(n) / Float(k) - 1)
        let mixed = concatenated([scaled, rest], axis: 0)[argSort(perm)]
        return vision.tokens(flat: mixed) + imgPos
    }

    /// Pretrained eyes' image tokens. Fine-tuned eyes in training: every frame is encoded, but only
    /// `visionGradientFrames` of them (random) carry gradients into the encoder, scaled by n/k so the
    /// estimate is unbiased (as for the stem); their values are exactly the plain encoding.
    func eyeTokens(_ eyes: ViTEyes, _ frames: MLXArray) -> MLXArray {
        let n = frames.dim(0), k = visionGradientFrames
        guard training, eyes.trainable, k > 0, n > k else { return eyes.tokens(fromFeatures: eyesChunked(eyes, frames)) + imgPos }
        let order = argSort(MLXRandom.uniform(0 ..< 1, [n])).asType(.int32)
        let gradIdx = order[0 ..< k], restIdx = order[k...]
        let sub = eyesChunked(eyes, frames[gradIdx])
        let rest = stopGradient(eyesChunked(eyes, frames[restIdx]))
        let scaled = sub + (sub - stopGradient(sub)) * (Float(n) / Float(k) - 1)
        let all = concatenated([scaled, rest], axis: 0)[argSort(concatenated([gradIdx, restIdx], axis: 0))]
        return eyes.tokens(fromFeatures: all) + imgPos
    }

    /// The eyes over many frames in chunks of `stemChunk` (a game sharing the GPU can't time it out).
    func eyesChunked(_ eyes: ViTEyes, _ frames: MLXArray) -> MLXArray {
        let n = frames.dim(0), c = max(1, Self.stemChunk)
        guard n > c else { return eyes.features(frames) }
        return concatenated(stride(from: 0, to: n, by: c).map { eyes.features(frames[$0 ..< min(n, $0 + c)]) }, axis: 0)
    }

    /// Frames per EfficientNet dispatch. One convolution over thousands of frames can run long
    /// enough for macOS to stop it (GPU timeout) when a game is using the GPU at the same time;
    /// smaller dispatches let the game's work in between. Same result.
    nonisolated(unsafe) public static var stemChunk = 256

    /// The stem over normalised frames `[N, H, W, 3]`, in chunks of `stemChunk` frames.
    func stemChunked(_ x: MLXArray) -> MLXArray {
        let n = x.dim(0), c = max(1, Self.stemChunk)
        guard n > c else { return vision.stem(x) }
        return concatenated(stride(from: 0, to: n, by: c).map { vision.stem(x[$0 ..< min(n, $0 + c)]) }, axis: 0)
    }

    /// Stem + projection for `[N, H, W, 3]` frames without gradients (profiling).
    public func profileStem(_ frames: MLXArray) -> MLXArray {
        let f = frames.reshaped(-1, frames.dim(-3), frames.dim(-2), frames.dim(-1))
        return stopGradient(vision(normalize(f)))
    }

    func normalize(_ frames: MLXArray) -> MLXArray {
        var f = frames.asType(computeDType) / 255
        if architecture.grayscale {
            let g = (f[.ellipsis, 0 ..< 1] * 0.299 + f[.ellipsis, 1 ..< 2] * 0.587 + f[.ellipsis, 2 ..< 3] * 0.114)
            f = concatenated([g, g, g], axis: -1)
        }
        return f
    }

    /// Training mode with frozen BatchNorm statistics in the vision stem (affine parameters still learn).
    public func setTraining() {
        train(true)
        vision.clearInferenceCache()
        for (_, m) in vision.namedModules() where m is FrozenBatchNorm { m.train(false) }
    }

    /// Excludes BatchNorm running statistics from the trainable parameters (no weight decay on them).
    public func freezeBatchNormStatistics() {
        for (_, m) in vision.namedModules() where m is FrozenBatchNorm {
            m.freeze(recursive: false, keys: ["running_mean", "running_var"])
        }
    }

    /// `[N, 768]` text embeddings + `[N]` presence → `[N, D]` text tokens.
    func textTokens(_ text: MLXArray, present: MLXArray) -> MLXArray {
        let projected = textProj(text.asType(computeDType))
        let chosen = which(present.expandedDimensions(axis: -1), projected, noText)
        return chosen + textPos
    }

    /// Past-action tokens for the backbone from action embeddings `[L..., S, D]`: `[L..., H, D]`
    /// with H = 8 (classic: each slot plus its position), 1 (summary: the slots added together,
    /// scaled by 1/√S) or 0 (off). `keep` (`[L...]` bool): false hides that step's actions behind the
    /// learned "unknown" token.
    public func historyTokens(_ emb: MLXArray, keep: MLXArray?) -> MLXArray? {
        let mode = architecture.resolvedPastActions
        guard mode != .off else { return nil }
        var act = emb + actionPos
        if let keep {
            let lead = Array(emb.shape.dropLast(2))
            act = which(keep.reshaped(lead + [1, 1]), act, broadcast(actionUnknown + actionPos, to: act.shape).asType(act.dtype))
        }
        guard mode == .summary else { return act }
        return act.sum(axis: -2, keepDims: true) * (1 / Float(actions.slotCount).squareRoot())
    }

    /// `[..., S]` action classes → `[..., S, D]` embeddings (no position tokens).
    func actionEmbeddings(_ a: MLXArray) -> MLXArray {
        let ks = actions.keySlots, ps = actions.pointerSlots
        let parts = [
            embKey(a[.ellipsis, 0 ..< ks]),
            embPointer(a[.ellipsis, ks ..< ks + ps]),
            embX(a[.ellipsis, (ks + ps) ..< (ks + ps + 1)]),
            embY(a[.ellipsis, (ks + ps + 1) ..< (ks + ps + 2)]),
        ]
        return concatenated(parts, axis: -2).asType(computeDType)
    }

    /// Logits for decoder outputs `[..., S, D]`.
    func logits(fromDecoder h: MLXArray) -> PolicyLogits {
        let ks = actions.keySlots, ps = actions.pointerSlots
        return PolicyLogits(
            keys: headKey(h[.ellipsis, 0 ..< ks, 0...]),
            pointer: headPointer(h[.ellipsis, ks ..< ks + ps, 0...]),
            x: headX(h[.ellipsis, (ks + ps) ..< (ks + ps + 1), 0...]),
            y: headY(h[.ellipsis, (ks + ps + 1) ..< (ks + ps + 2), 0...]))
    }

    /// The head for one slot (used while sampling).
    func headLogits(slot s: Int, _ h: MLXArray) -> MLXArray {
        switch actions.kind(ofSlot: s) {
        case .key: headKey(h)
        case .pointer: headPointer(h)
        case .x: headX(h)
        case .y: headY(h)
        }
    }

    func embedSlot(_ s: Int, _ classes: MLXArray) -> MLXArray {
        let e: MLXArray
        switch actions.kind(ofSlot: s) {
        case .key: e = embKey(classes)
        case .pointer: e = embPointer(classes)
        case .x: e = embX(classes)
        case .y: e = embY(classes)
        }
        return e.asType(computeDType)
    }

    /// Earlier steps layer `i` may attend to in a `steps`-long forward. Never more than the model's
    /// memory (`contextSteps`): live inference can't see further back, so training mustn't either
    /// (clips longer than the memory, e.g. RL's clip length setting).
    func history(forLayer i: Int, steps: Int) -> Int {
        let limit = min(steps, architecture.contextSteps)
        if let h = architecture.historySteps, i < h.count { return max(0, min(h[i], limit) - 1) }
        return limit - 1
    }

    func mask(steps: Int, history: Int) -> MLXArray {
        let key = "\(steps)/\(history)"
        if let m = maskCache[key] { return m }
        let m = layout.fullMask(steps: steps, history: history)
        maskCache[key] = m
        return m
    }

    /// The same mask as additive 0 / −∞ in `dtype` (the fused attention kernels are faster with it).
    func additiveMask(steps: Int, history: Int, dtype: DType) -> MLXArray {
        let key = "add/\(steps)/\(history)/\(dtype)"
        if let m = maskCache[key] { return m }
        let m = which(mask(steps: steps, history: history), MLXArray(Float(0)), MLXArray(-Float.infinity)).asType(dtype)
        eval(m)
        maskCache[key] = m
        return m
    }

    /// Builds and caches every mask a `steps`-long forward uses (call before `compile`, so no
    /// mask is created while tracing).
    public func prepareMasks(steps: Int) {
        for i in 0 ..< architecture.layers {
            _ = additiveMask(steps: steps, history: history(forLayer: i, steps: steps), dtype: computeDType)
        }
    }

    /// Spread stem-gradient frames evenly over a batch's clips (off: anywhere in the batch; experiments).
    nonisolated(unsafe) public static var stratifiedStemSampling = true
    /// The original two-pass stem sampling (for equivalence checks).
    nonisolated(unsafe) public static var legacyStemSampling = false
    /// Switches every training-speed optimisation back to the original code path (equivalence checks).
    public static func useLegacyPaths(_ on: Bool) {
        legacyStemSampling = on
        ConvBNAct.fused = !on
        DepthwiseConv.customBackward = !on
        attentionChunkCount = on ? 1 : 4
    }

    /// Query blocks for long sequences (see `SelfAttention.attendChunked`); nil when not worth it.
    nonisolated(unsafe) public static var attentionChunkCount = 4
    func chunks(steps: Int, history: Int) -> [(Range<Int>, Range<Int>)]? {
        guard Self.attentionChunkCount > 1, steps * layout.tokensPerStep >= 768 else { return nil }
        return layout.attentionChunks(steps: steps, history: history, count: Self.attentionChunkCount)
    }

    /// Screen-text item tokens, their summary (for the thinking token) and the decoder memory.
    func languageTokens(_ l: LanguageInputs?, leading: [Int]) -> (summary: MLXArray?, memory: MLXArray, mask: MLXArray)? {
        guard architecture.usesDecoderMemory, let l, let null = memoryNull else { return nil }
        let D = width
        var parts: [MLXArray] = [broadcast(null.asType(computeDType), to: leading + [1, D])]
        var masks: [MLXArray] = [MLXArray.ones(leading + [1], dtype: .bool)]
        var summary: MLXArray?
        if let proj = screenItemProj, let emb = l.screenEmbeddings, let box = l.screenBoxes, let m = l.screenMask {
            let items = proj(concatenated([emb.asType(computeDType), box.asType(computeDType)], axis: -1))
            let mf = m.asType(computeDType).expandedDimensions(axis: -1)
            let mean = (items * mf).sum(axis: -2) / maximum(mf.sum(axis: -2), MLXArray(Float(1)).asType(computeDType))
            summary = screenSummary.map { $0(mean) }
            parts.append(items); masks.append(m)
        }
        if let be = byteEmb, let pos = bytePos, let bytes = l.typingBytes {
            parts.append(be(bytes).asType(computeDType) + pos[0 ..< bytes.dim(-1)].asType(computeDType))
            masks.append(bytes .!= Int32(256))
        }
        return (summary, concatenated(parts, axis: -2), concatenated(masks, axis: -1))
    }

    // MARK: Training / reference forward

    /// Teacher-forced forward over whole clips.
    /// - frames: uint8 `[B, T, H, W, 3]`
    /// - actionsIn: int32 `[B, T, S]` actions taken after each frame (fed back as history and as decoder inputs)
    /// - text: `[B, T, 768]` instruction embeddings, `textPresent`: bool `[B, T]`
    /// - thinkingExtra: optional `[B, T, D]` added to the first thinking token (screen-text summary)
    /// Image tokens `[B, T, D]` for uint8 frames `[B, T, H, W, 3]`, to reuse across forwards over
    /// the same frames (validation). Deterministic in eval mode.
    public func clipImageTokens(_ frames: MLXArray) -> MLXArray {
        let B = frames.dim(0), T = frames.dim(1)
        return imageTokens(frames.reshaped(B * T, frames.dim(2), frames.dim(3), frames.dim(4))).reshaped(B, T, architecture.imageTokenCount, width)
    }

    public func callAsFunction(frames: MLXArray, actionsIn: MLXArray, text: MLXArray, textPresent: MLXArray,
                               thinkingExtra: MLXArray? = nil, historyKeep: MLXArray? = nil, language: LanguageInputs? = nil,
                               imageTokens precomputed: MLXArray? = nil, observations: ObservationInputs? = nil, views: ViewInputs? = nil) -> PolicyLogits {
        forward(frames: frames, actionsIn: actionsIn, text: text, textPresent: textPresent, thinkingExtra: thinkingExtra,
                historyKeep: historyKeep, language: language, imageTokens: precomputed, observations: observations, views: views).logits
    }

    /// The forward pass plus the value head's estimate for every step (`[B, T]`), for reinforcement learning.
    /// The value head on decision states `[..., D]` (zeros without one).
    public func values(aOut: MLXArray) -> MLXArray {
        guard let head = rlValue else { return MLXArray.zeros(Array(aOut.shape.dropLast())) }
        return head(aOut)
    }

    public func forwardWithValues(frames: MLXArray, actionsIn: MLXArray, text: MLXArray, textPresent: MLXArray,
                                  historyKeep: MLXArray? = nil, language: LanguageInputs? = nil, observations: ObservationInputs? = nil,
                                  views: ViewInputs? = nil) -> (logits: PolicyLogits, values: MLXArray) {
        let r = forward(frames: frames, actionsIn: actionsIn, text: text, textPresent: textPresent, historyKeep: historyKeep, language: language,
                        observations: observations, views: views)
        guard let head = rlValue else { return (r.logits, MLXArray.zeros([frames.dim(0), frames.dim(1)])) }
        return (r.logits, head(r.aOut))
    }

    /// The teacher-forced forward pass: logits and the backbone's a_out states (`[B, T, D]`).
    public func forward(frames: MLXArray, actionsIn: MLXArray, text: MLXArray, textPresent: MLXArray,
                 thinkingExtra: MLXArray? = nil, historyKeep: MLXArray? = nil, language: LanguageInputs? = nil,
                 imageTokens precomputed: MLXArray? = nil, observations: ObservationInputs? = nil, views: ViewInputs? = nil) -> (logits: PolicyLogits, aOut: MLXArray) {
        let B = frames.dim(0), T = frames.dim(1), D = width, S = actions.slotCount
        let lang = languageTokens(language, leading: [B, T])
        let actEmb = actionEmbeddings(actionsIn)
        let aOutStates = encodeSteps(frames: frames, text: text, textPresent: textPresent, thinkingExtra: thinkingExtra, lang: lang,
                                     pastTokens: historyTokens(actEmb, keep: historyKeep), imageTokens: precomputed, observations: observations, views: views)
        let h = decoder.run(aOut: aOutStates.reshaped(B * T, D), inputs: actEmb.reshaped(B * T, S, D),
                            memory: lang?.memory.reshaped(B * T, -1, D), memoryMask: lang?.mask.reshaped(B * T, -1))
        let out = h[0..., 0 ..< S, 0...].reshaped(B, T, S, D)
        return (logits(fromDecoder: out), aOutStates)
    }

    /// Plans: the teacher-forced forward pass for a plan model. `history`: `[B, T, planWidth]`, what
    /// happened since the previous look (ignored when past actions are off). Returns the plan
    /// outputs `[B, T, planSteps, planWidth]` (held logits, then the mouse before tanh) and a_out.
    public func planForward(frames: MLXArray, history: MLXArray?, text: MLXArray, textPresent: MLXArray, historyKeep: MLXArray? = nil,
                            imageTokens precomputed: MLXArray? = nil, observations: ObservationInputs? = nil, views: ViewInputs? = nil) -> (plan: MLXArray, aOut: MLXArray) {
        let aOutStates = encodeSteps(frames: frames, text: text, textPresent: textPresent, thinkingExtra: nil, lang: nil,
                                     pastTokens: planHistoryTokens(history, keep: historyKeep), imageTokens: precomputed, observations: observations, views: views)
        return (planHead!(aOutStates), aOutStates)
    }

    /// Plans: the summary token of what happened since the last look (`[L..., planWidth]` →
    /// `[L..., 1, D]`), the "unknown" token where `keep` is false; nil when past actions are off.
    public func planHistoryTokens(_ h: MLXArray?, keep: MLXArray?) -> MLXArray? {
        guard let proj = planHistory, let unknown = planUnknown, let h else { return nil }
        var tok = proj(h.asType(computeDType)).expandedDimensions(axis: -2)
        if let keep {
            let lead = Array(h.shape.dropLast())
            tok = which(keep.reshaped(lead + [1, 1]), tok, broadcast(unknown.asType(tok.dtype), to: tok.shape))
        }
        return tok
    }

    /// Text, image(s), thinking (+ views), a_out and past-action tokens for every step → the
    /// backbone → the a_out states `[B, T, D]`.
    func encodeSteps(frames: MLXArray, text: MLXArray, textPresent: MLXArray, thinkingExtra: MLXArray?,
                     lang: (summary: MLXArray?, memory: MLXArray, mask: MLXArray)?, pastTokens: MLXArray?,
                     imageTokens precomputed: MLXArray?, observations: ObservationInputs?, views: ViewInputs?) -> MLXArray {
        let B = frames.dim(0), T = frames.dim(1), D = width
        var extras = [MLXArray]()
        if let t = thinkingExtra { extras.append(t) }
        if let s = lang?.summary { extras.append(s) }
        if let o = observationExtra(observations) { extras.append(o) }
        let thinkingExtra: MLXArray? = extras.isEmpty ? nil : extras.dropFirst().reduce(extras[0], +)
        let mainFrames = architecture.views.map { ViewTiling.compose(main: frames, views: $0, inputs: views) } ?? frames
        let K = architecture.imageTokenCount
        let img = precomputed ?? imageTokens(mainFrames.reshaped(B * T, frames.dim(2), frames.dim(3), frames.dim(4)), groups: B).reshaped(B, T, K, D)
        let txt = textTokens(text.reshaped(B * T, -1), present: textPresent.reshaped(B * T)).reshaped(B, T, 1, D)
        var think = broadcast(thinking.expandedDimensions(axes: [0, 1]), to: [B, T, architecture.thinkingTokens, D])
        if let extra = thinkingExtra {
            let first = think[0..., 0..., 0 ..< 1, 0...] + extra.reshaped(B, T, 1, D).asType(think.dtype)
            think = architecture.thinkingTokens > 1 ? concatenated([first, think[0..., 0..., 1..., 0...]], axis: 2) : first
        }
        // Extra camera views sit right after the thinking tokens (image-type tokens).
        if let v = clipViewTokens(views, batch: B, steps: T) { think = concatenated([think, v.asType(think.dtype)], axis: 2) }
        let aOut = broadcast(actionOut.expandedDimensions(axes: [0, 1]), to: [B, T, 1, D])
        var parts = [txt, img.asType(txt.dtype), think, aOut]
        if let act = pastTokens { parts.append(act.asType(txt.dtype)) }
        var x = concatenated(parts, axis: 2).reshaped(B, T * layout.tokensPerStep, D)
        if recordsDebug { debugTrace["seq_in"] = x }
        if gradientCheckpointing && training && layerCheckpoints.count != backbone.count {
            layerCheckpoints = backbone.map { l in ModuleCheckpoint(l) { m, a in [m(a[0], mask: a[1])] } }
        }
        for (i, layer) in backbone.enumerated() {
            let hist = history(forLayer: i, steps: T)
            let m = additiveMask(steps: T, history: hist, dtype: x.dtype)
            if gradientCheckpointing && training {
                x = layerCheckpoints[i]([x, m])[0]
            } else {
                x = layer(x, mask: m, chunks: chunks(steps: T, history: hist))
            }
            if i == 0 && recordsDebug { debugTrace["layer0"] = x }
        }
        if recordsDebug { debugTrace["seq_out"] = x }
        let aOutStates = x.reshaped(B, T, layout.tokensPerStep, D)[0..., 0..., layout.aOutIndex, 0...]
        if recordsDebug { lastAOutStates = aOutStates }
        return aOutStates
    }
}

/// Optional per-timestep language inputs (all shaped with the same leading dims as the frames).
public struct LanguageInputs {
    public var screenEmbeddings: MLXArray?  // [..., K, 768]
    public var screenBoxes: MLXArray?       // [..., K, 5]  x, y, w, h, confidence
    public var screenMask: MLXArray?        // [..., K] bool
    public var typingBytes: MLXArray?       // [..., L] int32, 256 = padding
    public init(screenEmbeddings: MLXArray? = nil, screenBoxes: MLXArray? = nil, screenMask: MLXArray? = nil, typingBytes: MLXArray? = nil) {
        self.screenEmbeddings = screenEmbeddings; self.screenBoxes = screenBoxes; self.screenMask = screenMask; self.typingBytes = typingBytes
    }

    /// UTF-8 bytes of an instruction, padded/truncated to `length` (256 = padding).
    public static func bytes(_ s: String?, length: Int) -> [Int32] {
        let b = Array((s ?? "").utf8.prefix(length)).map(Int32.init)
        return b + Array(repeating: 256, count: length - b.count)
    }
}

/// Training-only head: the previous step's action from the a_out state, as a distribution over each
/// head's classes (keys and buttons as sets: the target spreads evenly over the classes held).
public final class AuxActionHead: Module {
    @ModuleInfo var hidden: Linear
    @ModuleInfo var out: Linear
    let actions: ActionSpaceConfig

    init(width: Int, actions: ActionSpaceConfig) {
        self.actions = actions
        _hidden.wrappedValue = Linear(width, width)
        _out.wrappedValue = Linear(width, actions.keyClasses + actions.pointerClasses + actions.xClasses + actions.yClasses)
    }

    /// `[..., D]` → logits `[..., keyClasses + pointerClasses + xClasses + yClasses]`.
    public func callAsFunction(_ x: MLXArray) -> MLXArray { out(silu(hidden(x))) }
}

/// Plans: a small decoder like Pixel2Play's action decoder. The projected `a_out` and one token
/// per plan step (a learned position each) go through `layers` transformer layers (each step sees
/// a_out and the steps before it); each step's token becomes its plan row: a held logit per key and
/// pointer event, and the mouse (x, y).
///
/// A plain MLP on a_out (the first version) learned only how often each key is held, never when:
/// it drove ~30× more gradient into the shared trunk and stem than Classic's decoder does, mostly
/// "raise every key" while the held biases climbed from their start, and that wore away the stem's
/// pretrained features. Going through a decoder like Classic's, and starting each held bias at its
/// share in the training data (`setHeldRates`), fixed it.
public final class PlanHead: Module {
    @ModuleInfo(key: "input_proj") var inputProj: Linear
    @ParameterInfo(key: "pos_tokens") var posTokens: MLXArray
    @ModuleInfo(key: "transformer_layers") var layers: [TransformerLayer]
    @ModuleInfo var out: Linear
    /// Flow-matching mouse path (nil = the smooth regression above draws it).
    @ModuleInfo public var flow: FlowMouseHead?
    public let steps: Int, outputs: Int

    init(width: Int, steps: Int, outputs: Int, held: Int, layers n: Int = 2, heads: Int = 2, sinks: Int = 0, dropout: Float = 0, flow: Bool = false) {
        self.steps = steps; self.outputs = outputs; self.held = held
        if flow { _flow.wrappedValue = FlowMouseHead(width: width, steps: steps) }
        _inputProj.wrappedValue = Linear(width, width, bias: true)
        _posTokens.wrappedValue = MLXRandom.normal([steps + 1, width]) * 3.0
        _layers.wrappedValue = (0 ..< max(1, n)).map { _ in
            TransformerLayer(width: width, heads: max(1, heads), kvHeads: max(1, heads), dropout: dropout, sinks: sinks)
        }
        let o = Linear(width, outputs)
        // Most keys are up most of the time: start every key and button at ~2% held (training starts
        // them at their share in the data instead: `setHeldRates`), and the mouse exactly still: its
        // rows start at zero, so the first updates don't push the trunk around to quieten a random
        // mouse (with random rows, games without mouse movement learned to ignore the picture).
        // Training gives them random weights again when its data moves the mouse (`wakeMouse`).
        let bias = (0 ..< outputs).map { $0 < held ? Float(-4) : 0 }
        let rowMask = MLXArray((0 ..< outputs).map { $0 < held ? Float(1) : 0 }).reshaped(outputs, 1)
        o.update(parameters: ModuleParameters.unflattened(["bias": MLXArray(bias), "weight": o.weight * rowMask]))
        _out.wrappedValue = o
    }

    private let held: Int

    /// Gives the mouse rows of the output layer random weights (scaled by `scale`), for data that
    /// moves the mouse: rows that are exactly zero pass no mouse gradient back, so the trunk never
    /// learned where to aim (Aim: the mouse loss didn't move in 1000 steps; the keys learned).
    public func wakeMouse(scale: Float = 1) {
        let w = out.weight, width = w.dim(1)
        let keep = MLXArray((0 ..< outputs).map { $0 < held ? Float(1) : 0 }).reshaped(outputs, 1)
        // Linear's own start: uniform in ±1/√width.
        let bound = Float(1 / Double(width).squareRoot()) * scale
        let rows = MLXRandom.uniform(low: -bound, high: bound, [outputs, width])
        out.update(parameters: ModuleParameters.unflattened(["weight": (w.asType(.float32) * keep + rows * (1 - keep)).asType(w.dtype)]))
    }

    /// Starts each key's and button's held probability at its share in the training data (`rates`,
    /// one per held output), so the first updates teach when, not how often.
    public func setHeldRates(_ rates: [Float]) {
        var b = out.bias!.asType(.float32).asArray(Float.self)
        for (i, p) in rates.enumerated() where i < b.count { let q = min(0.98, max(0.002, p)); b[i] = log(q / (1 - q)) }
        out.update(parameters: ModuleParameters.unflattened(["bias": MLXArray(b).asType(out.bias!.dtype)]))
    }

    /// `[..., D]` → `[..., steps, outputs]`.
    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let lead = Array(x.shape.dropLast()), D = x.dim(-1)
        let n = lead.reduce(1, *)
        let a = inputProj(x.reshaped(n, 1, D))
        var h = concatenated([a, MLXArray.zeros([n, steps, D], dtype: a.dtype)], axis: 1) + posTokens.asType(a.dtype)
        let mask = ActionDecoder.causalMask(steps + 1)
        for layer in layers { h = layer(h, mask: mask) }
        return out(h[0..., 1..., 0...]).reshaped(lead + [steps, outputs])
    }
}

/// Plans' mouse path by flow matching (pi0-style, tiny): from noise to the path in a few Euler
/// steps, conditioned on the decision state. Its input state is cut from the trunk's gradient
/// (knowledge insulation, pi0.5): the smooth regression keeps teaching the trunk about the mouse,
/// so a noisy flow head can't unsettle a trunk trained on little data.
public final class FlowMouseHead: Module {
    @ModuleInfo var cond: Linear
    @ModuleInfo(key: "in_proj") var inProj: Linear
    @ModuleInfo var mid: Linear
    @ModuleInfo var out: Linear
    public let steps: Int
    static let hidden = 256, timeFeatures = 16
    /// Euler steps when drawing a path.
    public static var sampleSteps = 8

    init(width: Int, steps: Int) {
        self.steps = steps
        let h = Self.hidden
        _cond.wrappedValue = Linear(width, h)
        _inProj.wrappedValue = Linear(steps * 2 + Self.timeFeatures, h)
        _mid.wrappedValue = Linear(h, h)
        let o = Linear(h, steps * 2)
        o.update(parameters: ModuleParameters.unflattened(["weight": MLXArray.zeros([steps * 2, h]), "bias": MLXArray.zeros([steps * 2])]))
        _out.wrappedValue = o
    }

    /// sin/cos features of the flow time τ `[...]` → `[..., timeFeatures]`.
    static func timeEmbedding(_ t: MLXArray) -> MLXArray {
        let half = timeFeatures / 2
        let freqs = exp(MLXArray(0 ..< half).asType(.float32) * Float(-log(1000.0) / Double(half - 1)))
        let a = t.asType(.float32).expandedDimensions(axis: -1) * freqs * 2 * Float.pi * 10
        return concatenated([sin(a), cos(a)], axis: -1)
    }

    /// Velocity for path `x` `[..., steps, 2]` at time `t` `[...]` given decision states `state` `[..., D]`.
    func velocity(_ x: MLXArray, t: MLXArray, state: MLXArray) -> MLXArray {
        let lead = Array(x.shape.dropLast(2))
        let inp = concatenated([x.reshaped(lead + [steps * 2]).asType(.float32), Self.timeEmbedding(t)], axis: -1)
        var h = silu(inProj(inp.asType(inProj.weight.dtype)) + cond(state.asType(cond.weight.dtype)))
        h = h + silu(mid(h))
        return out(h).reshaped(lead + [steps, 2])
    }

    /// Flow-matching loss for target paths `[..., steps, 2]` (−1...1) with step weights `mask` `[..., steps]`.
    public func loss(state: MLXArray, target: MLXArray, mask: MLXArray) -> MLXArray {
        let s = stopGradient(state)
        let lead = Array(target.shape.dropLast(2))
        let t = MLXRandom.uniform(0 ..< 1, lead)
        let noise = MLXRandom.normal(target.shape)
        let tt = t.expandedDimensions(axes: [-1, -2])
        let xt = tt * target.asType(.float32) + (1 - tt) * noise
        let v = velocity(xt, t: t, state: s).asType(.float32)
        let err = ((v - (target.asType(.float32) - noise)).square()).sum(axis: -1)
        let w = mask.asType(.float32)
        return (err * w).sum() / maximum(w.sum(), MLXArray(Float(1)))
    }

    /// Draws paths `[..., steps, 2]` (−1...1). `noiseScale` 0 = the path from zero noise (steady).
    public func sample(state: MLXArray, noiseScale: Float = 1) -> MLXArray {
        let lead = Array(state.shape.dropLast())
        var x = MLXRandom.normal(lead + [steps, 2]) * noiseScale
        let n = max(1, Self.sampleSteps)
        for i in 0 ..< n {
            let t = MLXArray.full(lead, values: MLXArray(Float(i) / Float(n)))
            x = x + velocity(x, t: t, state: state).asType(.float32) / Float(n)
        }
        return clip(x, min: -1, max: 1)
    }
}

extension PolicyModel {
    /// Image tokens `[N, K, D]` from cached ViT features `[N, 17, D_enc]` (training from the cache).
    public func featureTokens(_ f: MLXArray) -> MLXArray { eyes!.tokens(fromFeatures: f.asType(computeDType)) + imgPos }

    /// Loads the pretrained encoder of ViT eyes (no-op otherwise).
    public func loadEyes(pretrainedRoot root: URL = PolicyModel.pretrainedRoot) throws {
        // loaded once: checkpoint swaps (Run, RL) leave the frozen encoder as it is
        guard let eyes, let folder = eyes.kind.hubFolder, !eyes.pretrainedLoaded else { return }
        let url = root.appendingPathComponent("hub").appendingPathComponent(folder).appendingPathComponent("model.safetensors")
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw WeightIOError.mismatch("\(eyes.kind.label) isn't downloaded (Settings › Downloads)")
        }
        try eyes.loadPretrained(url)
        eyes.encoder.freeze()
        eyes.pretrainedLoaded = true
    }
}
