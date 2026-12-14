import Foundation
import MLX
import MLXNN

public enum WeightIOError: Error, LocalizedError {
    case mismatch(String)
    case notFinite(String)
    public var errorDescription: String? {
        switch self {
        case .mismatch(let m): "Saved weights don't match this model: \(m)"
        case .notFinite(let k): "This checkpoint is broken: its weights contain NaN or infinite values (\(k)), left by a training run that went wrong. Choose another checkpoint or train again."
        }
    }
}

extension PolicyModel {
    /// Writes all parameters (and BatchNorm statistics) as safetensors.
    public func saveWeights(to url: URL, metadata: [String: String] = [:]) throws {
        // a frozen pretrained encoder comes from the Pretrained folder, not from checkpoints; a
        // fine-tuned one is part of the model
        let keepsEncoder = architecture.finetunesEyes
        let flat = Dictionary(uniqueKeysWithValues: parameters().flattened().filter { keepsEncoder || !$0.0.hasPrefix("eyes.encoder.") })
        try save(arrays: flat, metadata: metadata, url: url)
    }

    /// Loads weights written by `saveWeights`, verifying every name and shape.
    public func loadWeights(from url: URL) throws {
        let loaded = try loadArrays(url: url)
        let current = Dictionary(uniqueKeysWithValues: parameters().flattened())
        // Parameters added after a checkpoint was written keep their (neutral) initial values.
        let optional: Set<String> = ["action_unknown"]
        // A camera view whose resolution changed starts afresh as a whole (its parts belong together).
        let resetViews = Set(current.compactMap { k, v -> String? in
            guard k.hasPrefix("view_tokens."), let w = loaded[k], w.shape != v.shape else { return nil }
            return k.split(separator: ".").dropFirst().first.map(String.init)
        })
        func isReset(_ k: String) -> Bool {
            // models with pretrained eyes never use the Pixel2Play stem: older checkpoints hold it at another shape
            if eyes != nil, k.hasPrefix("vision.") { return true }
            return k.hasPrefix("view_tokens.") && resetViews.contains(k.split(separator: ".").dropFirst().first.map(String.init) ?? "")
        }
        for (k, v) in current {
            guard let w = loaded[k] else {
                // Reinforcement-learning parts are added the first time a model trains in a game.
                // So are extra camera views, whenever one is added.
                if optional.contains(k) || k.hasPrefix("rl_") || k.hasPrefix("view_tokens.") || k.hasPrefix("aux_") || k.hasPrefix("eyes.encoder.") { continue }
                throw WeightIOError.mismatch("missing \(k)")
            }
            if isReset(k) { continue }
            guard w.shape == v.shape else { throw WeightIOError.mismatch("\(k) is \(w.shape), expected \(v.shape)") }
        }
        // One reduction over all weights: NaN/inf anywhere makes the sum non-finite.
        let probes = current.keys.sorted().compactMap { k in loaded[k].map { (k, $0.asType(.float32).abs().sum()) } }
        eval(probes.map(\.1))
        if let bad = probes.first(where: { !$0.1.item(Float.self).isFinite }) { throw WeightIOError.notFinite(bad.0) }
        update(parameters: ModuleParameters.unflattened(current.keys.compactMap { k in loaded[k].flatMap { $0.shape == current[k]!.shape && !isReset(k) ? (k, $0.asType(current[k]!.dtype)) : nil } }))
        eval(self)
        if let eyes {
            if loaded.keys.contains(where: { $0.hasPrefix("eyes.encoder.") }) { eyes.pretrainedLoaded = true } else { try loadEyes() }
        }
    }
}
