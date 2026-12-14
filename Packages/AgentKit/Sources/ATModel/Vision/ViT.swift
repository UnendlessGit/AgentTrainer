import ATCore
import Foundation
import MLX
import MLXFast
import MLXNN

/// DINOv2 (facebook/dinov2-*): a plain ViT with LayerScale, used frozen as the model's eyes. Same
/// math as Hugging Face's `Dinov2Model` (patch embedding, CLS token, interpolated position
/// embeddings, pre-norm blocks with LayerScale, final LayerNorm).
final class ViTBlock: Module {
    @ModuleInfo var norm1: LayerNorm
    @ModuleInfo var query: Linear
    @ModuleInfo var key: Linear
    @ModuleInfo var value: Linear
    @ModuleInfo var proj: Linear
    @ParameterInfo var ls1: MLXArray
    @ModuleInfo var norm2: LayerNorm
    @ModuleInfo var fc1: Linear
    @ModuleInfo var fc2: Linear
    @ParameterInfo var ls2: MLXArray
    let heads: Int

    /// DINOv3: rotary positions for the patch tokens (`[patches, headDim]` sin and cos, half layout),
    /// applied after the `prefix` CLS and register tokens.
    var rope: (sin: MLXArray, cos: MLXArray)?
    var prefix = 1

    init(width d: Int, heads: Int, eps: Float, qkvBias: Bool = true) {
        self.heads = heads
        _norm1.wrappedValue = LayerNorm(dimensions: d, eps: eps)
        _query.wrappedValue = Linear(d, d, bias: qkvBias); _key.wrappedValue = Linear(d, d, bias: qkvBias); _value.wrappedValue = Linear(d, d, bias: qkvBias)
        _proj.wrappedValue = Linear(d, d)
        _ls1.wrappedValue = MLXArray.ones([d])
        _norm2.wrappedValue = LayerNorm(dimensions: d, eps: eps)
        _fc1.wrappedValue = Linear(d, 4 * d); _fc2.wrappedValue = Linear(4 * d, d)
        _ls2.wrappedValue = MLXArray.ones([d])
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let N = x.dim(0), L = x.dim(1), D = x.dim(2), hd = D / heads
        let h = norm1(x)
        func split(_ t: MLXArray) -> MLXArray { t.reshaped(N, L, heads, hd).transposed(0, 2, 1, 3) }
        var q = split(query(h)), k = split(key(h))
        if let rope {
            func rotate(_ t: MLXArray) -> MLXArray {
                let head = t[0..., 0..., 0 ..< prefix, 0...], p = t[0..., 0..., prefix..., 0...].asType(.float32)
                let half = hd / 2
                let rh = concatenated([-p[.ellipsis, half...], p[.ellipsis, 0 ..< half]], axis: -1)
                return concatenated([head, (p * rope.cos + rh * rope.sin).asType(t.dtype)], axis: 2)
            }
            q = rotate(q); k = rotate(k)
        }
        let a = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: split(value(h)),
                                                  scale: 1 / Float(hd).squareRoot(), mask: .none)
        var y = x + proj(a.transposed(0, 2, 1, 3).reshaped(N, L, D)) * ls1
        y = y + fc2(gelu(fc1(norm2(y)))) * ls2
        return y
    }
}

final class ViTEncoder: Module {
    @ModuleInfo(key: "patch_embed") var patchEmbed: Conv2d
    @ParameterInfo(key: "cls_token") var cls: MLXArray
    /// Position embeddings already resized to this encoder's patch grid (`[1, 1 + gh·gw, D]`).
    @ParameterInfo(key: "pos_embed") var pos: MLXArray
    @ModuleInfo var blocks: [ViTBlock]
    @ModuleInfo var norm: LayerNorm
    /// DINOv3's register tokens (nil for DINOv2).
    @ParameterInfo(key: "registers") var registers: MLXArray?
    let patch: Int, width: Int, kind: VisionEncoderKind

    init(kind: VisionEncoderKind, rows: Int, columns: Int) {
        self.kind = kind
        patch = kind.patchSize; width = kind.width
        _patchEmbed.wrappedValue = Conv2d(inputChannels: 3, outputChannels: width, kernelSize: .init(patch), stride: .init(patch), bias: true)
        _cls.wrappedValue = MLXArray.zeros([1, 1, width])
        _pos.wrappedValue = MLXArray.zeros([1, 1 + rows * columns, width])
        let v3 = kind.isDINOv3, eps: Float = v3 ? 1e-5 : 1e-6
        let list = (0 ..< kind.layers).map { _ in ViTBlock(width: kind.width, heads: kind.heads, eps: eps, qkvBias: !v3) }
        if v3 {
            let r = Self.dinov3Rope(rows: rows, columns: columns, headDim: kind.width / kind.heads)
            for b in list { b.rope = r; b.prefix = 1 + kind.registers }
        }
        _blocks.wrappedValue = list
        _norm.wrappedValue = LayerNorm(dimensions: width, eps: eps)
        if v3 { _registers.wrappedValue = MLXArray.zeros([1, kind.registers, kind.width]) }
    }

    /// DINOv3's rotary table (timm `RotaryEmbeddingDinoV3`, temperature 100): patch centres in −1…1
    /// per axis (y, x), periods 100^(2i / (headDim/2)) for i < headDim/4, angles 2π·coord/period,
    /// laid out [y freqs, x freqs] twice (rotate-half).
    static func dinov3Rope(grid g: Int, headDim: Int) -> (sin: MLXArray, cos: MLXArray) { dinov3Rope(rows: g, columns: g, headDim: headDim) }

    static func dinov3Rope(rows: Int, columns: Int, headDim: Int) -> (sin: MLXArray, cos: MLXArray) {
        let q = headDim / 4
        let periods = (0 ..< q).map { pow(100.0, 2.0 * Double($0) / Double(headDim / 2)) }
        var s = [Float](), c = [Float]()
        // each axis normalised by its own size ("separate"), as DINOv3 does
        for y in 0 ..< rows {
            for x in 0 ..< columns {
                let cy = ((Double(y) + 0.5) / Double(rows)) * 2 - 1, cx = ((Double(x) + 0.5) / Double(columns)) * 2 - 1
                let angles = periods.map { 2 * Double.pi * cy / $0 } + periods.map { 2 * Double.pi * cx / $0 }
                let row = angles + angles
                s += row.map { Float(sin($0)) }; c += row.map { Float(cos($0)) }
            }
        }
        return (MLXArray(s, [rows * columns, headDim]), MLXArray(c, [rows * columns, headDim]))
    }

    /// ImageNet-normalised `[N, H, W, 3]` → `[N, 1 + gh·gw, D]` (CLS first), after the final norm.
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let N = x.dim(0)
        let p = patchEmbed(x)
        var t: MLXArray
        if let registers {
            // DINOv3: CLS, registers, patches; positions come from the rotary table in each block
            t = concatenated([broadcast(cls.asType(p.dtype), to: [N, 1, width]), broadcast(registers.asType(p.dtype), to: [N, registers.dim(1), width]),
                              p.reshaped(N, -1, width)], axis: 1)
        } else {
            t = concatenated([broadcast(cls.asType(p.dtype), to: [N, 1, width]), p.reshaped(N, -1, width)], axis: 1)
            t = t + pos.asType(t.dtype)
        }
        for b in blocks { t = b(t) }
        return norm(t)
    }
}

/// The ViT eyes: the frozen encoder's CLS token and patch grid, pooled to `ViTEyes.cachedTokens`
/// (CLS + 4 × 4 regions: what the feature cache stores), then a small trainable adapter makes the
/// model's image tokens: K = 1 is the CLS token; K = 4 or 16 are pooled regions, each with the CLS
/// token added (the whole picture as context) and its own position.
public final class ViTEyes: Module {
    @ModuleInfo var encoder: ViTEncoder
    @ModuleInfo var region: Linear
    @ModuleInfo var global: Linear
    @ParameterInfo(key: "token_pos") var tokenPos: MLXArray
    @ModuleInfo(key: "token_norm") var tokenNorm: LayerNorm
    public let kind: VisionEncoderKind
    public let frameSize: Int, frameHeight: Int, tokens: Int
    var rows: Int { frameHeight / kind.patchSize }
    var columns: Int { frameSize / kind.patchSize }
    /// CLS + a 4 × 4 grid of pooled patches.
    public static let cachedTokens = 17
    /// Whether the pretrained encoder weights are in (from the Pretrained folder, or from a
    /// fine-tuned model's checkpoint).
    public internal(set) var pretrainedLoaded = false
    /// Fine-tuned eyes: gradients flow into the encoder (frozen eyes stop them).
    public var trainable = false

    init(kind: VisionEncoderKind, frameSize: Int, frameHeight: Int? = nil, tokens: Int, width: Int) {
        self.kind = kind; self.frameSize = frameSize; self.frameHeight = frameHeight ?? frameSize
        self.tokens = tokens <= 1 ? 1 : (tokens < 16 ? 4 : 16)
        _encoder.wrappedValue = ViTEncoder(kind: kind, rows: (frameHeight ?? frameSize) / kind.patchSize, columns: frameSize / kind.patchSize)
        _region.wrappedValue = Linear(kind.width, width)
        _global.wrappedValue = Linear(kind.width, width)
        _tokenPos.wrappedValue = MLXRandom.normal([self.tokens, width]) * 0.02
        _tokenNorm.wrappedValue = LayerNorm(dimensions: width, eps: 1e-5)
    }

    static let mean = MLXArray([Float(0.485), 0.456, 0.406]), std = MLXArray([Float(0.229), 0.224, 0.225])

    /// A standalone encoder (parity checks, benchmarks): loads the pretrained weights itself.
    public static func standalone(kind: VisionEncoderKind, frameSize: Int, frameHeight: Int? = nil, pretrainedRoot: URL) throws -> ViTEyes {
        let e = ViTEyes(kind: kind, frameSize: frameSize, frameHeight: frameHeight, tokens: 16, width: 64)
        try e.loadPretrained(pretrainedRoot.appendingPathComponent("hub").appendingPathComponent(kind.hubFolder!).appendingPathComponent("model.safetensors"))
        return e
    }

    /// The pretrained encoder never trains.
    public func freezeEncoder() { encoder.freeze() }
    /// Runs the encoder in another precision (benchmarks).
    public func castEncoder(to t: DType) {
        encoder.update(parameters: ModuleParameters.unflattened(encoder.parameters().flattened().map { ($0.0, $0.1.asType(t)) }))
    }

    /// Every output token `[N, 1 + patches, D_enc]` for uint8 frames (parity checks).
    public func encode(_ frames: MLXArray) -> MLXArray {
        encoder(((frames.asType(.float32) / 255 - Self.mean) / Self.std).asType(encoder.cls.dtype))
    }

    /// uint8 `[N, H, W, 3]` RGB → the cached form `[N, 17, D_enc]` (frozen: no gradient).
    public func features(_ frames: MLXArray) -> MLXArray {
        let (cls, grid) = patchGrid(frames)
        return Self.cachedForm(cls: cls, grid: grid)
    }

    /// The encoder's CLS output `[N, 1, D_enc]` and patch outputs `[N, rows, cols, D_enc]` (fp32, no gradient).
    func patchGrid(_ frames: MLXArray) -> (cls: MLXArray, grid: MLXArray) {
        let x = (frames.asType(.float32) / 255 - Self.mean) / Self.std
        let raw = encoder(x.asType(encoder.cls.dtype))
        let out = (trainable ? raw : stopGradient(raw)).asType(.float32)
        let N = out.dim(0), D = out.dim(2)
        return (out[0..., 0 ..< 1, 0...], out[0..., (1 + kind.registers)..., 0...].reshaped(N, rows, columns, D))
    }

    /// CLS + the patch grid pooled to 4 × 4: what the cache stores and the tokens are made from.
    static func cachedForm(cls: MLXArray, grid: MLXArray) -> MLXArray {
        let N = grid.dim(0), D = grid.dim(3)
        return concatenated([cls, pool(grid, to: 4).reshaped(N, 16, D)], axis: 1)
    }

    /// Each patch's share of the image tokens (the inside view's encoding map, `[rows · cols]`):
    /// ‖region(patch)‖ times its weight in the pooling (1 / patches in its region). Nil for one
    /// token, which is the CLS token alone (no regions).
    func patchShares(_ grid: MLXArray) -> MLXArray? {
        guard tokens > 1 else { return nil }
        let gh = grid.dim(1), gw = grid.dim(2), D = grid.dim(3)
        let u = region(grid.reshaped(gh * gw, D).asType(region.weight.dtype)) - region(MLXArray.zeros([1, D], dtype: region.weight.dtype))
        let norm = sqrt((u.asType(.float32) * u.asType(.float32)).sum(axis: -1))
        // a patch's weight in its 4 × 4 region; 4 tokens average 2 × 2 regions each
        let rw = Self.poolingMatrix(4, side: gh).max(axis: 0), cw = Self.poolingMatrix(4, side: gw).max(axis: 0)
        let w = (rw.reshaped(gh, 1) * cw.reshaped(1, gw)).reshaped(gh * gw) * (tokens == 4 ? 0.25 : 1)
        return norm * w
    }

    /// Region `i` of `r` along a side of `n` cells: cells ⌊i·n/r⌋ ..< ⌊(i+1)·n/r⌋ (even, never empty while n ≥ r).
    static func regionBounds(_ i: Int, of r: Int, side n: Int) -> Range<Int> { (i * n / r) ..< max(i * n / r + 1, (i + 1) * n / r) }

    /// `[r, n]` averaging weights: row i averages the cells of region i.
    static func poolingMatrix(_ r: Int, side n: Int) -> MLXArray {
        var w = [Float](repeating: 0, count: r * n)
        for i in 0 ..< r { let b = regionBounds(i, of: r, side: n); for j in b where j < n { w[i * n + j] = 1 / Float(b.count) } }
        return MLXArray(w, [r, n])
    }

    /// Average-pools a `[N, rows, cols, D]` grid to `[N, r, r, D]`: each output cell averages its
    /// own region of the grid (any grid size; regions as even as the sides allow).
    static func pool(_ x: MLXArray, to r: Int) -> MLXArray {
        let N = x.dim(0), gh = x.dim(1), gw = x.dim(2), D = x.dim(3)
        if gh % r == 0 && gw % r == 0 { return x.reshaped(N, r, gh / r, r, gw / r, D).mean(axes: [2, 4]) }
        let pr = poolingMatrix(r, side: gh).asType(x.dtype), pc = poolingMatrix(r, side: gw).asType(x.dtype)
        let rows = matmul(pr, x.reshaped(N, gh, gw * D)).reshaped(N, r, gw, D)                 // [N, r, gw, D]
        let both = matmul(rows.transposed(0, 1, 3, 2), pc.transposed())                        // [N, r, D, r]
        return both.transposed(0, 1, 3, 2)
    }

    /// Cached features `[N, 17, D_enc]` → image tokens `[N, K, width]`.
    public func tokens(fromFeatures features: MLXArray) -> MLXArray {
        let f = features.asType(region.weight.dtype)   // the adapter's precision, cached or fresh features alike
        let N = f.dim(0), D = f.dim(2)
        let cls = f[0..., 0 ..< 1, 0...]
        let h: MLXArray
        switch tokens {
        case 1: h = global(cls)
        case 4: h = region(Self.pool(f[0..., 1..., 0...].reshaped(N, 4, 4, D), to: 2).reshaped(N, 4, D)) + global(cls)
        default: h = region(f[0..., 1..., 0...]) + global(cls)
        }
        return tokenNorm(h + tokenPos.asType(h.dtype))
    }
}

extension ViTEyes {
    /// Loads a Hugging Face DINOv2 checkpoint into the encoder, resizing the position embeddings to
    /// this encoder's grid with PyTorch's bicubic interpolation (as `Dinov2Embeddings` does).
    public func loadPretrained(_ url: URL) throws {
        let w = try loadArrays(url: url)
        func t(_ k: String) throws -> MLXArray {
            guard let a = w[k] else { throw WeightIOError.mismatch("\(url.lastPathComponent) has no \(k)") }
            return a.asType(.float32)
        }
        var out: [(String, MLXArray)] = []
        if kind.isDINOv3 {
            // timm names: fused qkv without bias, gamma_1/2 LayerScale, cls and register tokens
            out.append(("encoder.patch_embed.weight", try t("patch_embed.proj.weight").transposed(0, 2, 3, 1)))
            out.append(("encoder.patch_embed.bias", try t("patch_embed.proj.bias")))
            out.append(("encoder.cls_token", try t("cls_token")))
            out.append(("encoder.registers", try t("reg_token")))
            let D = kind.width
            for i in 0 ..< kind.layers {
                let p = "blocks.\(i).", b = "encoder.blocks.\(i)."
                let qkv = try t(p + "attn.qkv.weight")
                out += [(b + "query.weight", qkv[0 ..< D]), (b + "key.weight", qkv[D ..< 2 * D]), (b + "value.weight", qkv[(2 * D)...])]
                for (src, dst) in [("norm1.weight", "norm1.weight"), ("norm1.bias", "norm1.bias"), ("attn.proj.weight", "proj.weight"), ("attn.proj.bias", "proj.bias"),
                                   ("gamma_1", "ls1"), ("gamma_2", "ls2"), ("norm2.weight", "norm2.weight"), ("norm2.bias", "norm2.bias"),
                                   ("mlp.fc1.weight", "fc1.weight"), ("mlp.fc1.bias", "fc1.bias"), ("mlp.fc2.weight", "fc2.weight"), ("mlp.fc2.bias", "fc2.bias")] {
                    out.append((b + dst, try t(p + src)))
                }
            }
            out.append(("encoder.norm.weight", try t("norm.weight")))
            out.append(("encoder.norm.bias", try t("norm.bias")))
            let current = Dictionary(uniqueKeysWithValues: parameters().flattened())
            update(parameters: ModuleParameters.unflattened(out.map { ($0.0, $0.1.asType(current[$0.0]?.dtype ?? .float32)) }))
            eval(self)
            return
        }
        out.append(("encoder.patch_embed.weight", try t("embeddings.patch_embeddings.projection.weight").transposed(0, 2, 3, 1)))
        out.append(("encoder.patch_embed.bias", try t("embeddings.patch_embeddings.projection.bias")))
        out.append(("encoder.cls_token", try t("embeddings.cls_token")))
        out.append(("encoder.pos_embed", Self.resizePositions(try t("embeddings.position_embeddings"), rows: rows, columns: columns)))
        for i in 0 ..< kind.layers {
            let p = "encoder.layer.\(i)."
            let map: [(String, String)] = [
                ("norm1.weight", "norm1.weight"), ("norm1.bias", "norm1.bias"),
                ("attention.attention.query.weight", "query.weight"), ("attention.attention.query.bias", "query.bias"),
                ("attention.attention.key.weight", "key.weight"), ("attention.attention.key.bias", "key.bias"),
                ("attention.attention.value.weight", "value.weight"), ("attention.attention.value.bias", "value.bias"),
                ("attention.output.dense.weight", "proj.weight"), ("attention.output.dense.bias", "proj.bias"),
                ("layer_scale1.lambda1", "ls1"), ("layer_scale2.lambda1", "ls2"),
                ("norm2.weight", "norm2.weight"), ("norm2.bias", "norm2.bias"),
                ("mlp.fc1.weight", "fc1.weight"), ("mlp.fc1.bias", "fc1.bias"), ("mlp.fc2.weight", "fc2.weight"), ("mlp.fc2.bias", "fc2.bias"),
            ]
            for (src, dst) in map { out.append(("encoder.blocks.\(i).\(dst)", try t(p + src))) }
        }
        out.append(("encoder.norm.weight", try t("layernorm.weight")))
        out.append(("encoder.norm.bias", try t("layernorm.bias")))
        let current = Dictionary(uniqueKeysWithValues: parameters().flattened())
        update(parameters: ModuleParameters.unflattened(out.map { ($0.0, $0.1.asType(current[$0.0]?.dtype ?? .float32)) }))
        eval(self)
    }

    /// `[1, 1 + s·s, D]` → `[1, 1 + g·g, D]`: the patch positions resized with bicubic interpolation
    /// (PyTorch `interpolate(mode: "bicubic", align_corners: false)`, A = -0.75; DINOv2 in
    /// transformers ≥ 4.32 resizes to an exact size like this).
    static func resizePositions(_ p: MLXArray, to g: Int) -> MLXArray { resizePositions(p, rows: g, columns: g) }

    static func resizePositions(_ p: MLXArray, rows gh: Int, columns gw: Int) -> MLXArray {
        let D = p.dim(2), n = p.dim(1) - 1, s = Int(Double(n).squareRoot().rounded())
        guard s != gh || s != gw else { return p }
        let src = p[0, 1..., 0...].reshaped(s, s, D).asArray(Float.self)
        func cubic(_ x: Double) -> Double {
            let a = -0.75, t = abs(x)
            if t <= 1 { return ((a + 2) * t - (a + 3)) * t * t + 1 }
            if t < 2 { return ((a * t - 5 * a) * t + 8 * a) * t - 4 * a }
            return 0
        }
        // weights along one axis: for each output index, 4 (index, weight) pairs
        func taps(_ outN: Int, _ inN: Int) -> [[(Int, Double)]] {
            let scale = Double(inN) / Double(outN)
            return (0 ..< outN).map { o in
                let x = (Double(o) + 0.5) * scale - 0.5, f = x.rounded(.down), d = x - f
                return (-1 ... 2).map { k in (min(max(Int(f) + k, 0), inN - 1), cubic(Double(k) - d)) }
            }
        }
        let ty = taps(gh, s), tx = taps(gw, s)
        var out = [Float](repeating: 0, count: gh * gw * D)
        for oy in 0 ..< gh {
            for ox in 0 ..< gw {
                for (iy, wy) in ty[oy] {
                    for (ix, wx) in tx[ox] {
                        let w = Float(wy * wx), base = (iy * s + ix) * D, ob = (oy * gw + ox) * D
                        for d in 0 ..< D { out[ob + d] += w * src[base + d] }
                    }
                }
            }
        }
        return concatenated([p[0..., 0 ..< 1, 0...], MLXArray(out, [1, gh * gw, D])], axis: 1)
    }
}
