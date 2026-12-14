import Foundation
import MLX
import MLXNN
import MLXOptimizers

/// AdamW with decoupled weight decay and bias-corrected moments (as PyTorch's AdamW and
/// `MLXOptimizers.AdamW(biasCorrection: true)`), where each parameter's whole update - gradient
/// clipping scale, weight decay, both moments and the low-precision copy for the compute model -
/// is one fused kernel instead of ~10 separate ones. It saves and loads the same state layout as
/// `MLXOptimizers.AdamW` (`<param>.m/.v/.step`), so existing checkpoints resume unchanged.
///
/// Without bias correction (MLX's default) the moments start at zero and the first steps are
/// (1−β1ᵗ)/√(1−β2ᵗ) times too large: ~3× at step 1, ~6.5× around step 10, still ~1.6× at step 500.
final class FusedAdamW {
    var learningRate: Float
    /// Updates so far (the largest per-parameter step).
    var stepCount: Int { steps.values.max() ?? 0 }
    private var m: [String: MLXArray] = [:]
    private var v: [String: MLXArray] = [:]
    /// Updates each parameter has had (its bias correction; parameters can join late).
    private var steps: [String: Int] = [:]
    private let betas: (Float, Float)
    private var corrections: [Int: (MLXArray, MLXArray)] = [:]
    private let kernel: @Sendable ([MLXArray]) -> [MLXArray]
    private let kernelFP32: @Sendable ([MLXArray]) -> [MLXArray]
    /// Parameters whose compute copy stays fp32.
    var keepsFP32: (String) -> Bool = { _ in false }
    /// Share of the learning rate per parameter (e.g. fine-tuned pretrained eyes learn slower); 1 = all of it.
    var learningRateScale: (String) -> Float = { _ in 1 }
    private var normFn: (@Sendable ([MLXArray]) -> [MLXArray])?

    init(learningRate: Float, betas: (Float, Float), eps: Float, weightDecay: Float, computeType: DType) {
        self.learningRate = learningRate
        self.betas = betas
        let (b1, b2) = betas
        func make(_ copyType: DType) -> @Sendable ([MLXArray]) -> [MLXArray] {
            compile(shapeless: true) { a in
                // a: parameter (fp32), gradient, m, v, learning rate, clip scale,
                //    1 / (1 − β1ᵗ), 1 / √(1 − β2ᵗ)
                let g = a[1].asType(.float32) * a[5]
                let lr = a[4]
                let p = a[0] * (1 - lr * weightDecay)
                let m = b1 * a[2] + (1 - b1) * g
                let v = b2 * a[3] + (1 - b2) * square(g)
                let next = p - (lr * a[6]) * m / (sqrt(v) * a[7] + eps)
                return [next, m, v, next.asType(copyType)]
            }
        }
        kernel = make(computeType)
        kernelFP32 = make(.float32)
    }

    /// Bias-correction factors for update number `t` (1-based), cached as scalars.
    private func correction(_ t: Int) -> (MLXArray, MLXArray) {
        if let c = corrections[t] { return c }
        let c1 = 1 / (1 - pow(Double(betas.0), Double(t)))
        let c2 = 1 / (1 - pow(Double(betas.1), Double(t))).squareRoot()
        let c = (MLXArray(Float(c1)), MLXArray(Float(c2)))
        if corrections.count > 64 { corrections.removeAll() }
        corrections[t] = c
        return c
    }

    /// Arrays to evaluate after an update.
    var arrays: [MLXArray] { Array(m.values) + Array(v.values) }

    /// The L2 norm of all these gradients together (fp32).
    static func globalNorm(_ grads: [MLXArray]) -> MLXArray {
        sqrt(grads.reduce(MLXArray(Float(0))) { $0 + $1.asType(.float32).square().sum() })
    }

    /// Clips the global gradient norm to `clip` (when > 0, exactly like `clipGradNorm`), applies the
    /// update to `master` and writes the low-precision copy into `compute`. Returns the norm.
    /// `norm`: the norm to clip by when these gradients are part of a larger step (several
    /// optimizers updating one model); nil = these gradients' own norm.
    func update(master: Module, compute: Module, gradients: ModuleParameters, clip: Float, norm: MLXArray? = nil) -> MLXArray {
        let grads = gradients.flattened()
        var total = MLXArray(Float(0)), scale = MLXArray(Float(1))
        if clip > 0 {
            if let norm {
                total = norm
            } else {
                if normFn == nil { normFn = compile { gs in [Self.globalNorm(gs)] } }
                total = normFn!(grads.map(\.1))[0]
            }
            scale = which(total .< clip, MLXArray(Float(1)), clip / (total + 1e-6))
        }
        let params = Dictionary(uniqueKeysWithValues: master.parameters().flattened())
        let lr = MLXArray(learningRate)
        var scaled: [Float: MLXArray] = [:]
        var newMaster: [(String, MLXArray)] = [], newCompute: [(String, MLXArray)] = []
        newMaster.reserveCapacity(grads.count); newCompute.reserveCapacity(grads.count)
        for (k, g) in grads {
            guard let p = params[k] else { continue }
            let t = (steps[k] ?? 0) + 1
            let (c1, c2) = correction(t)
            let s = learningRateScale(k)
            let lrk: MLXArray
            if s == 1 { lrk = lr } else if let x = scaled[s] { lrk = x } else { lrk = MLXArray(learningRate * s); scaled[s] = lrk }
            let out = (keepsFP32(k) ? kernelFP32 : kernel)([p, g, m[k] ?? MLXArray.zeros(like: p), v[k] ?? MLXArray.zeros(like: p), lrk, scale, c1, c2])
            newMaster.append((k, out[0])); m[k] = out[1]; v[k] = out[2]; newCompute.append((k, out[3]))
            steps[k] = t
        }
        master.update(parameters: ModuleParameters.unflattened(newMaster))
        compute.update(parameters: ModuleParameters.unflattened(newCompute))
        return total
    }

    /// Same tree as `AdamW.state()`.
    func state() -> ModuleParameters {
        var flat: [(String, MLXArray)] = []
        for (k, a) in m { flat.append(("\(k).m", a)) }
        for (k, a) in v { flat.append(("\(k).v", a)) }
        for k in m.keys { flat.append(("\(k).step", MLXArray(Int32(steps[k] ?? 0)))) }
        return ModuleParameters.unflattened(flat)
    }

    /// Loads a tree written by `state()` or by `AdamW.state()`. A parameter's moments without a
    /// step (never written that way, but harmless) continue at the largest step seen.
    func update(parameters: ModuleParameters) {
        var seen = 0
        for (key, a) in parameters.flattened() {
            guard let dot = key.lastIndex(of: ".") else { continue }
            let k = String(key[..<dot]), suffix = key[key.index(after: dot)...]
            switch suffix {
            case "m": m[k] = a
            case "v": v[k] = a
            case "step":
                let s = Int(a.item(Int32.self))
                steps[k] = s; seen = max(seen, s)
            default: continue
            }
        }
        for k in m.keys where steps[k] == nil { steps[k] = seen }
    }
}

/// Developer check: FusedAdamW against MLXOptimizers.AdamW + clipGradNorm, and their speed.
public enum OptimizerCheck {
    public static func run() {
        let a = Linear(64, 32), b = Linear(64, 32)
        b.update(parameters: a.parameters())
        let c = Linear(64, 32)
        let ref = MLXOptimizers.AdamW(learningRate: 1e-3, betas: (0.9, 0.999), eps: 1e-8, weightDecay: 1e-4, biasCorrection: true)
        let mine = FusedAdamW(learningRate: 1e-3, betas: (0.9, 0.999), eps: 1e-8, weightDecay: 1e-4, computeType: .float32)
        for i in 0 ..< 5 {
            let g = ModuleParameters.unflattened(a.trainableParameters().flattened().map { ($0.0, MLXRandom.normal($0.1.shape) * Float(i + 1)) })
            let lr = Float(1e-3) * Float(i + 1)
            ref.learningRate = lr; mine.learningRate = lr
            let (clipped, _) = clipGradNorm(gradients: g, maxNorm: 1)
            ref.update(model: a, gradients: clipped)
            _ = mine.update(master: b, compute: c, gradients: g, clip: 1)
            eval(a, b, c, ref)
        }
        let d = zip(a.parameters().flattened(), b.parameters().flattened()).map { abs($0.1 - $1.1).max().item(Float.self) }.max() ?? 0
        print(String(format: "FusedAdamW vs AdamW after 5 clipped steps: max |Δparam| %.2e", d))
        // State round trip through the AdamW layout.
        let restored = FusedAdamW(learningRate: 1e-3, betas: (0.9, 0.999), eps: 1e-8, weightDecay: 1e-4, computeType: .float32)
        restored.update(parameters: ref.state())
        print("loaded AdamW state: step \(restored.stepCount), keys \(restored.state().flattened().count) vs \(ref.state().flattened().count)")
    }
}
