import ATCore
import ATModel
import Foundation
import MLX
import MLXNN

/// One batch of training clips.
public struct TrainingBatch {
    /// `[B, T, S, S, 3]` uint8 or float (0-255) frames.
    public var frames: MLXArray
    /// `[B, T, slots]` int32: the action taken after each frame (fed back as history and to the decoder).
    public var actions: MLXArray
    /// `[B, T]` bool: steps that contribute to the loss (human-controlled, not padding).
    public var lossMask: MLXArray
    /// `[B, T, 768]` instruction embeddings and `[B, T]` presence.
    public var text: MLXArray
    public var textPresent: MLXArray
    /// Optional `[B, T, D]` screen-text summary added to the thinking token.
    public var thinkingExtra: MLXArray?

    public init(frames: MLXArray, actions: MLXArray, lossMask: MLXArray, text: MLXArray, textPresent: MLXArray, thinkingExtra: MLXArray? = nil) {
        self.frames = frames; self.actions = actions; self.lossMask = lossMask; self.text = text; self.textPresent = textPresent; self.thinkingExtra = thinkingExtra
    }
}

/// Pixel2Play's objective: per-head cross-entropy divided by log(#classes), summed, plus z-loss.
public enum PolicyLoss {
    public struct Parts {
        public let total: MLXArray
        public let perHead: [MLXArray] // keys, pointer, x, y (raw CE, masked mean)
        public let z: MLXArray
    }

    static func maskedCE(_ logits: MLXArray, _ labels: MLXArray, _ mask: MLXArray) -> (ce: MLXArray, z: MLXArray) {
        // logits [B,T,s,C], labels [B,T,s], mask [B,T]
        let lf = logits.asType(.float32)
        let lse = logSumExp(lf, axis: -1)
        let picked = takeAlong(lf, labels.expandedDimensions(axis: -1).asType(.int32), axis: -1).squeezed(axis: -1)
        let ce = lse - picked
        let m = broadcast(mask.expandedDimensions(axis: -1), to: ce.shape).asType(.float32)
        let n = maximum(m.sum(), MLXArray(Float(1)))
        return ((ce * m).sum() / n, ((lse * lse) * m).sum() / n)
    }

    public static func compute(_ logits: PolicyLogits, actions: MLXArray, mask: MLXArray, space: ActionSpaceConfig, zWeight: Float) -> Parts {
        let ks = space.keySlots, ps = space.pointerSlots
        let groups: [(MLXArray, MLXArray, Int)] = [
            (logits.keys, actions[.ellipsis, 0 ..< ks], space.keyClasses),
            (logits.pointer, actions[.ellipsis, ks ..< ks + ps], space.pointerClasses),
            (logits.x, actions[.ellipsis, (ks + ps) ..< (ks + ps + 1)], space.xClasses),
            (logits.y, actions[.ellipsis, (ks + ps + 1) ..< (ks + ps + 2)], space.yClasses),
        ]
        var total = MLXArray(Float(0)), z = MLXArray(Float(0))
        var heads: [MLXArray] = []
        for (lg, lb, classes) in groups {
            let (ce, zl) = maskedCE(lg, lb, mask)
            heads.append(ce)
            total = total + ce * Float(ActionSpaceConfig.lossScale(classes: classes))
            z = z + zl
        }
        return Parts(total: total + z * zWeight, perHead: heads, z: z)
    }
}

extension PolicyLoss {
    /// Extra goal: the previous step's action from `[B, T, keyC + ptrC + xC + yC]` logits (one row
    /// per step, from that step's a_out). Counted at steps t ≥ 1 where t and t − 1 are both the
    /// person's (`mask`) and the action of t − 1 was hidden from the model (`keep[t − 1]` false; nil:
    /// past actions are off, always hidden). Keys and buttons are sets: the target spreads evenly
    /// over the classes held ("none" when nothing was). Each head is scaled by 1/log(#classes) like
    /// the main loss.
    public static func previousAction(_ logits: MLXArray, actions: MLXArray, mask: MLXArray, keep: MLXArray?, space: ActionSpaceConfig) -> MLXArray {
        let T = logits.dim(1)
        guard T > 1 else { return MLXArray(Float(0)) }
        let lg = logits[0..., 1..., 0...].asType(.float32)
        let prev = actions[0..., 0 ..< (T - 1), 0...]
        var valid = mask[0..., 1...] .&& mask[0..., 0 ..< (T - 1)]
        if let keep { valid = valid .&& logicalNot(keep[0..., 0 ..< (T - 1)]) }
        let ks = space.keySlots, ps = space.pointerSlots
        let kc = space.keyClasses, pc = space.pointerClasses, xc = space.xClasses, yc = space.yClasses

        func setCE(_ l: MLXArray, _ cls: MLXArray?, _ C: Int) -> MLXArray {
            let col = MLXArray(Int32(0) ..< Int32(C))
            let none = (col .== Int32(0)).asType(.float32)
            guard let cls, cls.dim(-1) > 0 else { return -(none * logSoftmax(l, axis: -1)).sum(axis: -1) }
            let counts = (cls.expandedDimensions(axis: -1) .== col).asType(.float32).sum(axis: -2)
            let held = counts * (1 - none)
            let n = held.sum(axis: -1, keepDims: true)
            let target = which(n .> 0, held / maximum(n, MLXArray(Float(1))), none)
            return -(target * logSoftmax(l, axis: -1)).sum(axis: -1)
        }
        func ce(_ l: MLXArray, _ cls: MLXArray) -> MLXArray {
            -takeAlong(logSoftmax(l, axis: -1), cls.asType(.int32), axis: -1).squeezed(axis: -1)
        }
        var o = 0
        func take(_ c: Int) -> MLXArray { defer { o += c }; return lg[.ellipsis, o ..< (o + c)] }
        let lk = take(kc), lp = take(pc), lx = take(xc), ly = take(yc)
        var total = setCE(lk, prev[.ellipsis, 0 ..< ks], kc) * Float(ActionSpaceConfig.lossScale(classes: kc))
        total = total + setCE(lp, ps > 0 ? prev[.ellipsis, ks ..< (ks + ps)] : nil, pc) * Float(ActionSpaceConfig.lossScale(classes: pc))
        total = total + ce(lx, prev[.ellipsis, (ks + ps) ..< (ks + ps + 1)]) * Float(ActionSpaceConfig.lossScale(classes: xc))
        total = total + ce(ly, prev[.ellipsis, (ks + ps + 1) ..< (ks + ps + 2)]) * Float(ActionSpaceConfig.lossScale(classes: yc))
        let v = valid.asType(.float32)
        return (total * v).sum() / maximum(v.sum(), MLXArray(Float(1)))
    }
}
