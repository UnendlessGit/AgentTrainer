import ATCore
import Foundation
import MLX
import MLXNN

/// One extra camera view's image token, built like the main image token (the shared EfficientNet
/// stem's features at this view's resolution → this view's projection → LayerNorm), then this
/// view's output layer. The output layer, the view label and the stand-in for a missing view all
/// start at zero, so a new view adds nothing at first; the output layer's many weights all learn at
/// once, so the view switches on steadily once it helps (a single scalar gate crawls at the learning
/// rate per step; normalising the raw stem features instead loses global differences like brightness).
final class ViewTokenizer: Module {
    @ModuleInfo var proj: Linear
    @ModuleInfo var norm: LayerNorm
    @ModuleInfo var out: Linear
    @ParameterInfo var label: MLXArray
    @ParameterInfo var missing: MLXArray
    let size: Int

    init(size: Int, width d: Int) {
        precondition(size % EfficientNetStem.stride == 0, "view size must be a multiple of 16")
        self.size = size
        let s = size / EfficientNetStem.stride
        _proj.wrappedValue = Linear(EfficientNetStem.outputChannels * s * s, d)
        _norm.wrappedValue = LayerNorm(dimensions: d, eps: 1e-5)
        let o = Linear(d, d)
        o.update(parameters: ModuleParameters.unflattened(["weight": MLXArray.zeros([d, d]), "bias": MLXArray.zeros([d])]))
        _out.wrappedValue = o
        _label.wrappedValue = MLXArray.zeros([1, d])
        _missing.wrappedValue = MLXArray.zeros([1, d])
        super.init()
    }
}

/// Extra views' pictures for a forward pass, keyed by `ExtraView.id`.
/// - frames: uint8 `[B, T, s, s, 3]` per view (absent = the view is missing for the whole clip)
/// - present: float `[B, T]` per view, 1 where the view had a fresh picture (absent = all present)
public struct ViewInputs {
    public var frames: [String: MLXArray]
    public var present: [String: MLXArray]
    public init(frames: [String: MLXArray] = [:], present: [String: MLXArray] = [:]) { self.frames = frames; self.present = present }
}

/// Tiled mode: extra views drawn as tiles along the bottom of the main picture (no extra tokens).
public enum ViewTiling {
    /// `main`: uint8 `[..., H, W, 3]`; each view's frames uint8 `[..., s, s, 3]` (same leading dims).
    /// A missing view (no frames, or present = 0) shows as a black tile, so the model sees the gap.
    public static func compose(main: MLXArray, views: ViewsConfig, inputs: ViewInputs?) -> MLXArray {
        guard views.mode == .tiled, !views.extras.isEmpty else { return main }
        let W = main.dim(-2), H = main.dim(-3)
        var out = main
        for (v, r) in zip(views.extras, views.tileRects(width: W, height: H)) {
            guard let r else { continue }
            let lead = Array(main.shape.dropLast(3))
            var tile: MLXArray
            if let f = inputs?.frames[v.id], f.dim(-2) == r.size {
                tile = f
                if let p = inputs?.present[v.id] {
                    tile = (tile.asType(.float32) * p.reshaped(lead + [1, 1, 1])).asType(main.dtype)
                }
            } else {
                tile = MLXArray.zeros(lead + [r.size, r.size, 3], dtype: main.dtype)
            }
            out[.ellipsis, r.y ..< r.y + r.size, r.x ..< r.x + r.size, 0...] = tile
        }
        return out
    }
}

extension PolicyModel {
    /// The extra views that become tokens (tokens mode), in step order.
    var tokenViews: [ExtraView] { architecture.views?.mode == .tokens ? architecture.extraViews : [] }

    /// Flattened stem features `[N, C·s·s]` for uint8 frames `[N, s, s, 3]`, with stem gradient
    /// sampling in training (as for the main image).
    func stemFeatures(_ frames: MLXArray) -> MLXArray {
        let n = frames.dim(0)
        guard training, visionGradientFrames > 0, n > visionGradientFrames else {
            return stemChunked(normalize(frames)).reshaped(n, -1)
        }
        let k = visionGradientFrames
        let perm = argSort(MLXRandom.uniform(0 ..< 1, [n]))
        let gradIdx = perm[0 ..< k], restIdx = perm[k...]
        let sub = vision.stem(normalize(frames[gradIdx])).reshaped(k, -1)
        let rest = stopGradient(stemChunked(normalize(frames[restIdx]))).reshaped(n - k, -1)
        let scaled = sub + (sub - stopGradient(sub)) * (Float(n) / Float(k) - 1)
        return concatenated([scaled, rest], axis: 0)[argSort(perm)]
    }

    /// One view's tokens `[N, D]` for uint8 frames `[N, s, s, 3]` (nil = missing) and presence `[N]`.
    func viewToken(_ id: String, frames: MLXArray?, present: MLXArray?, count n: Int) -> MLXArray {
        guard let v = viewTokens[id] else { return MLXArray.zeros([n, width], dtype: computeDType) }
        let label = v.label.asType(computeDType)
        guard let frames else {
            return broadcast(v.missing.asType(computeDType) + label, to: [n, width])
        }
        let tok = v.out(v.norm(v.proj(stemFeatures(frames))))
        var mixed = tok
        if let present {
            let p = present.asType(computeDType).reshaped(n, 1)
            mixed = tok * p + v.missing.asType(computeDType) * (1 - p)
        }
        return mixed + label
    }

    /// All views' tokens `[B, T, V, D]` for a clip (nil when the model has no token views).
    func clipViewTokens(_ inputs: ViewInputs?, batch B: Int, steps T: Int) -> MLXArray? {
        let views = tokenViews
        guard !views.isEmpty else { return nil }
        let toks = views.map { v -> MLXArray in
            let f = inputs?.frames[v.id]
            let flat = f.map { $0.reshaped(B * T, $0.dim(-3), $0.dim(-2), $0.dim(-1)) }
            return viewToken(v.id, frames: flat, present: inputs?.present[v.id]?.reshaped(B * T), count: B * T).reshaped(B, T, 1, width)
        }
        return concatenated(toks, axis: 2)
    }

    /// How much each view's output layer has learned (mean |weight|; 0 = not used yet), for display and tests.
    public var viewStrength: [String: Float] {
        var out: [String: Float] = [:]
        for (id, v) in viewTokens { out[id] = abs(v.out.weight.asType(.float32)).mean().item(Float.self) }
        return out
    }
}
