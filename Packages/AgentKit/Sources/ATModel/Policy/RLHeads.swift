import ATCore
import Foundation
import MLX
import MLXNN

/// An environment's inputs for a batch of timesteps (all with the same leading dims `[..., K]`).
public struct ObservationInputs {
    /// Values scaled to -1...1.
    public var values: MLXArray   // [..., K] float32
    /// The model's slot for each value (`ReinforcementSettings.inputNames`).
    public var slots: MLXArray    // [..., K] int32
    /// Which of the K entries are real (padding and missing inputs are false).
    public var present: MLXArray  // [..., K] bool
    /// Good-moves training: each step's label, `[...]` int32 (0 unknown, 1 good, 2 bad); nil = unknown.
    public var quality: MLXArray?
    public init(values: MLXArray, slots: MLXArray, present: MLXArray, quality: MLXArray? = nil) {
        self.values = values; self.slots = slots; self.present = present; self.quality = quality
    }
}

/// Turns any number of named inputs into one vector added to the thinking token. Each input is a
/// learned vector for its name plus an encoding of its value; the set is pooled, so inputs can be
/// added, dropped or reordered without breaking the model. The last layer starts at zero: a model
/// behaves exactly as before until training teaches it to use the inputs, and with no inputs the
/// output is exactly zero.
final class ObservationEncoder: Module {
    @ModuleInfo(key: "names") var names: Embedding
    @ModuleInfo(key: "value_in") var valueIn: Linear
    @ModuleInfo(key: "mix") var mix: Linear
    @ModuleInfo(key: "pool") var pool: Linear
    @ModuleInfo(key: "out") var out: Linear

    static let features = 9

    init(slots: Int, hidden: Int, width: Int) {
        let e = Embedding(embeddingCount: slots, dimensions: hidden)
        e.update(parameters: ModuleParameters.unflattened(["weight": MLXRandom.normal([slots, hidden]) * 0.5]))
        _names.wrappedValue = e
        _valueIn.wrappedValue = Linear(Self.features, hidden)
        _mix.wrappedValue = Linear(hidden, hidden)
        _pool.wrappedValue = Linear(hidden, hidden)
        let o = Linear(hidden, width, bias: false)
        o.update(parameters: ModuleParameters.unflattened(["weight": MLXArray.zeros([width, hidden])]))
        _out.wrappedValue = o
        super.init()
    }

    /// [v, sin/cos of π·v·2^k for k = 0...3]: lets a small network react to fine differences.
    static func featurize(_ v: MLXArray) -> MLXArray {
        var parts = [v.expandedDimensions(axis: -1)]
        for k in 0 ..< 4 {
            let a = v * Float(Double.pi * pow(2, Double(k)))
            parts.append(sin(a).expandedDimensions(axis: -1))
            parts.append(cos(a).expandedDimensions(axis: -1))
        }
        return concatenated(parts, axis: -1)
    }

    /// `[..., K]` inputs → `[..., D]`.
    func callAsFunction(_ o: ObservationInputs) -> MLXArray {
        let v = clip(o.values.asType(.float32), min: -1, max: 1)
        var t = gelu(names(o.slots) + valueIn(Self.featurize(v)))
        t = t + gelu(mix(t))
        let m = o.present.asType(.float32).expandedDimensions(axis: -1)
        let count = m.sum(axis: -2)
        let pooled = (t * m).sum(axis: -2) / maximum(count, MLXArray(Float(1)))
        let any = (count .> 0).asType(.float32)
        return out(gelu(pool(pooled))) * any
    }
}

/// Predicts the reward still to come from the backbone's decision token (the critic).
final class ValueHead: Module {
    @ModuleInfo(key: "hidden") var hidden: Linear
    @ModuleInfo(key: "out") var out: Linear

    init(width: Int) {
        let h = max(64, width / 2)
        _hidden.wrappedValue = Linear(width, h)
        let o = Linear(h, 1)
        o.update(parameters: ModuleParameters.unflattened(["weight": MLXArray.zeros([1, h]), "bias": MLXArray.zeros([1])]))
        _out.wrappedValue = o
        super.init()
    }

    /// `[..., D]` → `[...]`.
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        out(gelu(hidden(x.asType(.float32)))).squeezed(axis: -1)
    }
}

extension PolicyModel {
    /// Excludes the input encoder and value head from training (training on recordings).
    public func freezeReinforcementParts() {
        rlObs?.freeze()
        rlValue?.freeze()
        rlQuality?.freeze()   // behaviour training mustn't wear the good-moves label down (weight decay)
    }
}
