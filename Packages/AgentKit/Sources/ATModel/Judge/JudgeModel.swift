import ATCore
import Foundation
import MLX
import MLXNN

/// The Judge: a small second network that scores moments of play bad, neutral or good.
///
/// Its eye is a frozen copy of the model's own EfficientNet stem (so it sees the game the way the
/// model learned to). Each frame's feature grid is pooled 2×2, squeezed per cell and flattened into
/// one vector; the last `context` vectors (about a second) go through a small MLP to three logits.
/// Seeing a short stretch lets it judge what happens (a crash, a spin-out), not just how a frame looks.
public final class JudgeModel: Module {
    @ModuleInfo var stem: EfficientNetStem
    @ModuleInfo var cell: Linear
    @ModuleInfo var frame: Linear
    @ModuleInfo(key: "frame_norm") var frameNorm: LayerNorm
    @ModuleInfo var hidden: Linear
    @ModuleInfo var out: Linear
    @ModuleInfo var drop: Dropout
    /// What was pressed at each moment (optional).
    @ModuleInfo var act: Linear?

    public let frameSize: Int
    public let context: Int
    public let grayscale: Bool
    /// Action vector length per moment (0 = the picture only).
    public let actionDim: Int
    static let cellDim = 16, frameDim = 96, hiddenDim = 128, actDim = 32
    /// Classes in output order.
    public static let classes = ["bad", "neutral", "good"]

    /// Side of the pooled feature grid (6 at 192 px).
    public var pooled: Int { frameSize / EfficientNetStem.stride / 2 }
    public static let channels = EfficientNetStem.outputChannels

    public init(frameSize: Int, context: Int, grayscale: Bool, actionDim: Int = 0) {
        self.frameSize = frameSize; self.context = context; self.grayscale = grayscale; self.actionDim = actionDim
        let p = frameSize / EfficientNetStem.stride / 2
        _stem.wrappedValue = EfficientNetStem(stochasticDepth: 0)
        _cell.wrappedValue = Linear(Self.channels, Self.cellDim)
        _frame.wrappedValue = Linear(p * p * Self.cellDim, Self.frameDim)
        _frameNorm.wrappedValue = LayerNorm(dimensions: Self.frameDim, eps: 1e-5)
        _act.wrappedValue = actionDim > 0 ? Linear(actionDim, Self.actDim) : nil
        _hidden.wrappedValue = Linear(context * (Self.frameDim + (actionDim > 0 ? Self.actDim : 0)), Self.hiddenDim)
        _out.wrappedValue = Linear(Self.hiddenDim, Self.classes.count)
        _drop.wrappedValue = Dropout(p: 0.4)
        super.init()
    }

    /// Copies the policy's vision stem; it stays frozen (only the judging part learns).
    public func copyStem(from policy: PolicyModel) {
        stem.update(parameters: policy.vision.stem.parameters())
        stem.freeze()
        eval(stem)
    }

    /// uint8 `[N, H, W, 3]` frames → pooled stem features `[N, p, p, 112]` (no gradients).
    public func features(_ frames: MLXArray) -> MLXArray {
        var f = frames.asType(.float32) / 255
        if grayscale {
            let g = f[.ellipsis, 0 ..< 1] * 0.299 + f[.ellipsis, 1 ..< 2] * 0.587 + f[.ellipsis, 2 ..< 3] * 0.114
            f = concatenated([g, g, g], axis: -1)
        }
        let y = stopGradient(stem(f))
        let n = y.dim(0), g = y.dim(1), c = y.dim(3)
        return y.reshaped(n, g / 2, 2, g / 2, 2, c).mean(axes: [2, 4])
    }

    /// Pooled features of the last `context` frames, oldest first, `[B, T, p, p, 112]` (and with
    /// `actionDim`, what was pressed at each, `[B, T, A]`) → logits `[B, 3]`.
    public func logits(_ x: MLXArray, actions: MLXArray? = nil) -> MLXArray {
        let b = x.dim(0), t = x.dim(1)
        var f = x.reshaped(b * t, x.dim(2), x.dim(3), x.dim(4)).asType(.float32)
        if training {
            // hide whole grid cells (30%), so it can't lean on a few spots it memorised
            f = f * MLXRandom.bernoulli(0.7, [b * t, x.dim(2), x.dim(3), 1]) / 0.7
        }
        let c = gelu(cell(f))
        var v = gelu(frameNorm(frame(c.reshaped(b * t, -1)))).reshaped(b, t, Self.frameDim)
        if let act {
            let a = actions ?? MLXArray.zeros([b, t, actionDim])
            var av = gelu(act(a.asType(.float32)))
            if training {
                // now and then hide the picture or the actions for a whole example, so it learns to use
                // both instead of leaning on whichever it memorises first
                let keepPicture = MLXRandom.bernoulli(0.5, [b, 1, 1])
                let keepActions = maximum(MLXRandom.bernoulli(0.7, [b, 1, 1]), 1 - keepPicture)
                v = v * keepPicture
                av = av * keepActions
            }
            v = concatenated([v, av], axis: -1)
        }
        return out(drop(gelu(hidden(drop(v.reshaped(b, -1))))))
    }

    /// Probabilities for one window of features `[T, p, p, 112]` (and actions `[T, A]`).
    public func verdict(_ window: MLXArray, actions: MLXArray? = nil) -> JudgeVerdict {
        let p = softmax(logits(window.expandedDimensions(axis: 0), actions: actions?.expandedDimensions(axis: 0)), axis: -1)[0].asArray(Float.self)
        return JudgeVerdict(bad: p[0], neutral: p[1], good: p[2])
    }

    // MARK: Saving

    public func save(to url: URL) throws {
        try MLX.save(arrays: Dictionary(uniqueKeysWithValues: parameters().flattened()), metadata: ["format": "agenttrainer-judge-1"], url: url)
    }

    /// Loads a Judge saved in a model package.
    public static func load(model: URL) throws -> (JudgeModel, JudgeInfo) {
        guard let info = JudgeInfo.load(model: model) else {
            throw CocoaError(.fileNoSuchFile, userInfo: [NSLocalizedDescriptionKey: "This model has no Judge yet. Train one in Models › Judge."])
        }
        let j = JudgeModel(frameSize: info.frameSize, context: info.context, grayscale: info.grayscale, actionDim: info.actionFeatures ?? 0)
        let arrays = try loadArrays(url: JudgeInfo.url(model: model).appendingPathComponent(JudgeInfo.weights))
        let current = Dictionary(uniqueKeysWithValues: j.parameters().flattened())
        for (k, v) in current {
            guard let w = arrays[k], w.shape == v.shape else { throw WeightIOError.mismatch("judge \(k)") }
        }
        j.update(parameters: ModuleParameters.unflattened(current.keys.map { ($0, arrays[$0]!.asType(current[$0]!.dtype)) }))
        j.stem.freeze()
        j.train(false)
        eval(j)
        return (j, info)
    }
}

/// Scores live play with a Judge: feed it the model's frames as they come (every `every`-th
/// decision is looked at); it keeps the last `context` and returns a verdict each time it looks.
public final class JudgeScorer: @unchecked Sendable {
    public let judge: JudgeModel
    public let info: JudgeInfo
    private var window: [MLXArray] = []
    private var actionWindow: [[Float]] = []
    /// The decisions since it last looked (when it sees actions).
    private var pending: [[Float]] = []
    private var tick = 0
    /// The model's action space (to read its decisions) when the Judge sees actions.
    public var space: ActionSpaceConfig?
    /// The newest verdict (nil until it has looked once).
    public private(set) var last: JudgeVerdict?

    public init(judge: JudgeModel, info: JudgeInfo) { self.judge = judge; self.info = info }

    public static func load(model: URL) throws -> JudgeScorer {
        let (j, info) = try JudgeModel.load(model: model)
        return JudgeScorer(judge: j, info: info)
    }

    /// Forgets what it saw (a new episode).
    public func reset() { window = []; actionWindow = []; pending = []; tick = 0; last = nil }

    /// Whether this Judge sees actions and can read them from `space`.
    public var seesActions: Bool { (info.actionFeatures ?? 0) > 0 }

    /// One decision's frame (`size × size × 3` RGB) and, for a Judge that sees actions, what the AI
    /// chose on it (`classes`). Returns a fresh verdict when it looked at this one, otherwise the last.
    @discardableResult
    public func push(_ rgb: Data, size: Int, classes: [Int32]? = nil) -> JudgeVerdict? {
        defer { tick += 1 }
        if seesActions, let s = space, let c = classes { pending.append(s.judgeFeatures(c)) }
        guard tick % max(1, info.every) == 0, size == info.frameSize else { return last }
        let f = judge.features(MLXArray(rgb, [1, size, size, 3], dtype: .uint8))[0]
        if window.isEmpty { window = Array(repeating: f, count: info.context) } else { window.append(f); window.removeFirst(max(0, window.count - info.context)) }
        var actions: MLXArray?
        if let n = info.actionFeatures, n > 0 {
            let a = ActionSpaceConfig.foldJudgeFeatures(pending).flatMap { $0.count == n ? $0 : nil } ?? Array(repeating: 0, count: n)
            pending = []
            if actionWindow.isEmpty { actionWindow = Array(repeating: a, count: info.context) } else { actionWindow.append(a); actionWindow.removeFirst(max(0, actionWindow.count - info.context)) }
            actions = MLXArray(actionWindow.flatMap { $0 }, [info.context, n])
        }
        let v = judge.verdict(stacked(window, axis: 0), actions: actions)
        last = v
        return v
    }
}
