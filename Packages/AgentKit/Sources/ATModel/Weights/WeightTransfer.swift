import ATCore
import Foundation
import MLX
import MLXNN

/// What `PolicyModel.transferWeights` carried over from another model.
public struct WeightTransfer: Sendable, Equatable {
    /// Weights copied whole (same name and shape).
    public var copied = 0
    /// Per-key weights rebuilt row by row (key and button lists differ): rows of keys both models know.
    public var remapped = 0
    /// Weights that start fresh (no counterpart, or a different shape).
    public var fresh = 0
    /// Share of this model's numbers that came from the other model (0...1).
    public var share = 0.0

    public var summary: String {
        var s = String(format: "%.0f%% of the weights", share * 100)
        if remapped > 0 { s += ", keys matched by name" }
        if fresh > 0 { s += " (\(fresh) parts start fresh)" }
        return s
    }
}

extension PolicyModel {
    /// Starts this model from another model's weights (a checkpoint written by `saveWeights`):
    /// - every weight with the same name and shape is copied;
    /// - weights with one row (or column) per key or mouse button (the action heads and embeddings,
    ///   the plan head and the plan summary) are rebuilt row by row when the two models' key lists
    ///   differ, so W stays W even if the keys are in another order;
    /// - everything else (another size, new parts) keeps its fresh initial values.
    /// Frozen pretrained eyes come from the Pretrained folder as usual.
    @discardableResult
    public func transferWeights(from url: URL, source: ActionSpaceConfig) throws -> WeightTransfer {
        let loaded = try loadArrays(url: url)
        // a fine-tuned encoder carries over to a model that fine-tunes it too (its adapter was trained
        // against it); frozen eyes always come from the Pretrained folder
        let takesEncoder = architecture.finetunesEyes && loaded.keys.contains { $0.hasPrefix("eyes.encoder.") }
        let current = Dictionary(uniqueKeysWithValues: parameters().flattened().filter { takesEncoder || !$0.0.hasPrefix("eyes.encoder.") })
        // Broken checkpoints (NaN from a failed run) would poison the new model: refuse them.
        let probes = loaded.keys.sorted().map { ($0, loaded[$0]!.asType(.float32).abs().sum()) }
        eval(probes.map(\.1))
        if let bad = probes.first(where: { !$0.1.item(Float.self).isFinite }) { throw WeightIOError.notFinite(bad.0) }

        let target = actions
        // Row maps: for each row of this model, the other model's row with the same meaning (nil = none).
        func rows(_ mine: [String], _ theirs: [String], leading: Int = 0, trailing: Int = 0) -> [Int?] {
            let index = Dictionary(theirs.enumerated().map { ($1, $0) }, uniquingKeysWith: { a, _ in a })
            let lead = (0 ..< leading).map { Optional($0) }
            let body = mine.map { index[$0].map { $0 + leading } }
            let tail = (0 ..< trailing).map { Optional(leading + theirs.count + $0) }
            return lead + body + tail
        }
        let keyRows = rows(target.keys, source.keys, leading: 1)                       // class 0 = no key
        let ptrRows = rows(target.pointerEvents.map(\.rawValue), source.pointerEvents.map(\.rawValue), leading: 1)
        // plan outputs: keys, then buttons, then mouse x, y
        let planNames = target.keys.map { "k:" + $0 } + target.pointerEvents.map { "p:" + $0.rawValue }
        let sourcePlan = source.keys.map { "k:" + $0 } + source.pointerEvents.map { "p:" + $0.rawValue }
        let planRows = rows(planNames, sourcePlan, trailing: 2)
        /// (rows of this weight follow keys / buttons / plan outputs, along which axis)
        func layout(_ k: String) -> ([Int?], Int)? {
            switch k {
            case "head_key.weight", "head_key.bias", "emb_key.weight": (keyRows, 0)
            case "head_pointer.weight", "head_pointer.bias", "emb_pointer.weight": (ptrRows, 0)
            case "plan_head.out.weight", "plan_head.out.bias": (planRows, 0)
            case "plan_history.weight": (planRows, 1)
            default: nil
            }
        }

        var out: [(String, MLXArray)] = []
        var report = WeightTransfer()
        var carried = 0, all = 0
        for (k, v) in current {
            all += v.size
            guard let w = loaded[k] else { report.fresh += 1; continue }
            if w.shape == v.shape, layout(k) == nil || target.keys == source.keys && target.pointerEvents == source.pointerEvents {
                out.append((k, w.asType(v.dtype))); report.copied += 1; carried += v.size
                continue
            }
            // Row by row by key name; other dimensions must agree.
            guard let (map, axis) = layout(k), w.ndim == v.ndim, map.count == v.dim(axis),
                  (0 ..< v.ndim).allSatisfy({ $0 == axis || w.dim($0) == v.dim($0) }) else { report.fresh += 1; continue }
            var parts: [MLXArray] = []
            var kept = 0
            for (i, j) in map.enumerated() {
                if let j, j < w.dim(axis) {
                    parts.append(axis == 0 ? w[j ..< j + 1] : w[0..., j ..< j + 1]); kept += 1
                } else {
                    parts.append(axis == 0 ? v[i ..< i + 1] : v[0..., i ..< i + 1])
                }
            }
            out.append((k, concatenated(parts, axis: axis).asType(v.dtype)))
            report.remapped += 1
            carried += v.size * kept / max(1, map.count)
        }
        update(parameters: ModuleParameters.unflattened(out))
        eval(self)
        report.share = all > 0 ? Double(carried) / Double(all) : 0
        if takesEncoder { eyes?.pretrainedLoaded = true } else { try loadEyes() }
        return report
    }
}
