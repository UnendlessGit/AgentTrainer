import ATCore
import Foundation
import MLX

/// Constrained decoding: the classes each action slot may take, applied identically when the
/// model samples (`PolicyStepper`) and when reinforcement learning scores what it sampled, so the
/// probability being trained is the probability of what was actually done.
///
/// Key and pointer slots follow the sorted-set rule: class 0 is always allowed; after a 0 only 0;
/// otherwise only classes above the previous slot's. Every set has exactly one such sequence (the
/// form training labels have), so sampling never produces duplicates or reorderings that would
/// have to be tidied afterwards.
public enum ActionMasking {
    /// Logit for a class that may not be chosen (finite, so masked entropies stay 0 instead of NaN).
    public static let blocked: Float = -1e9

    /// The sorted-set rule for a slot whose group's previous slot took `previous` (`-1` = the first
    /// slot of its group, unconstrained). `previous` `[...]` → mask `[..., classes]`.
    public static func sequence(previous: MLXArray, classes: Int) -> MLXArray {
        let idx = MLXArray(Int32(0) ..< Int32(classes))
        let p = previous.asType(.int32).expandedDimensions(axis: -1)
        return (p .< 0) .|| (idx .== 0) .|| ((p .> 0) .&& (idx .> p))
    }

    /// Mask `[..., s, C]` for one slot group given the classes it took (`labels` `[..., s]`):
    /// the sorted-set rule when `sortedSet`, and `allowed` (broadcastable to `[..., s, C]`).
    /// nil = nothing is ruled out.
    public static func groupMask(labels: MLXArray, classes: Int, sortedSet: Bool, allowed: MLXArray?) -> MLXArray? {
        var mask: MLXArray?
        let s = labels.dim(-1)
        if sortedSet && s > 1 {
            let first = MLXArray.full(Array(labels.shape.dropLast()) + [1], values: MLXArray(Int32(-1)))
            let prev = concatenated([first, labels[.ellipsis, 0 ..< (s - 1)].asType(.int32)], axis: -1)
            mask = sequence(previous: prev, classes: classes)
        }
        if let allowed { mask = mask.map { $0 .&& allowed } ?? allowed }
        return mask
    }

    /// `[S, maxC]` bool: the classes each slot may take on its own (before the sorted-set rule).
    public static func slotTable(_ space: ActionSpaceConfig, _ c: ActionConstraints) -> MLXArray {
        let counts = space.slotClassCounts
        let maxC = counts.max() ?? 1
        var flat: [Bool] = []
        for s in 0 ..< space.slotCount {
            let row = c.allowed(space.kind(ofSlot: s), in: space)
            flat += row + Array(repeating: false, count: maxC - row.count)
        }
        return MLXArray(flat, [space.slotCount, maxC])
    }

    /// Log-probability of `actions` (`[..., slots]`) under the constrained policy, summed over all
    /// slots, and the entropy of each slot's constrained distribution scaled by 1 / log(#classes)
    /// and summed (an unbiased estimate of the whole action's scaled entropy): `[...]` each.
    /// `allowed`: per group (keys, pointer, x, y) a mask broadcastable to `[..., s, C]`, or nil.
    public static func logProbAndEntropy(_ l: PolicyLogits, actions: MLXArray, space: ActionSpaceConfig,
                                         allowed: [MLXArray?] = [nil, nil, nil, nil]) -> (MLXArray, MLXArray) {
        let ks = space.keySlots, ps = space.pointerSlots
        let groups: [(MLXArray, MLXArray, Int, Bool)] = [
            (l.keys, actions[.ellipsis, 0 ..< ks], space.keyClasses, true),
            (l.pointer, actions[.ellipsis, ks ..< ks + ps], space.pointerClasses, true),
            (l.x, actions[.ellipsis, (ks + ps) ..< (ks + ps + 1)], space.xClasses, false),
            (l.y, actions[.ellipsis, (ks + ps + 1) ..< (ks + ps + 2)], space.yClasses, false),
        ]
        var logp = MLXArray(Float(0)), ent = MLXArray(Float(0))
        for (i, (lg, lb, classes, sorted)) in groups.enumerated() {
            var lf = lg.asType(.float32)
            if let mask = groupMask(labels: lb, classes: classes, sortedSet: sorted, allowed: allowed[i]) {
                lf = which(mask, lf, MLXArray(blocked))
            }
            let lsm = lf - logSumExp(lf, axis: -1, keepDims: true)
            logp = logp + takeAlong(lsm, lb.expandedDimensions(axis: -1).asType(.int32), axis: -1).squeezed(axis: -1).sum(axis: -1)
            ent = ent + (-(exp(lsm) * lsm).sum(axis: -1)).sum(axis: -1) * Float(ActionSpaceConfig.lossScale(classes: classes))
        }
        return (logp, ent)
    }
}
