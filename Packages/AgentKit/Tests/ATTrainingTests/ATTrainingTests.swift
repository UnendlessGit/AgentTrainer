import ATCore
import Foundation
import MLX
import MLXNN
import MLXOptimizers
import MLXRandom
import Testing
@testable import ATTraining

@Suite(.serialized) struct ATTrainingTests {
    @Test func fusedAdamWMatchesMLXAdamW() {
        let a = Linear(16, 8), b = Linear(16, 8), copy = Linear(16, 8)
        b.update(parameters: a.parameters())
        let ref = AdamW(learningRate: 1e-3, betas: (0.9, 0.999), eps: 1e-8, weightDecay: 1e-4, biasCorrection: true)
        let mine = FusedAdamW(learningRate: 1e-3, betas: (0.9, 0.999), eps: 1e-8, weightDecay: 1e-4, computeType: .float32)
        for i in 0 ..< 4 {
            let g = ModuleParameters.unflattened(a.trainableParameters().flattened().map { ($0.0, MLXRandom.normal($0.1.shape) * Float(i + 1)) })
            ref.learningRate = 1e-3 * Float(i + 1); mine.learningRate = ref.learningRate
            ref.update(model: a, gradients: clipGradNorm(gradients: g, maxNorm: 1).0)
            _ = mine.update(master: b, compute: copy, gradients: g, clip: 1)
            eval(a, b, copy, ref)
        }
        for (x, y) in zip(a.parameters().flattened(), b.parameters().flattened()) {
            #expect(abs(x.1 - y.1).max().item(Float.self) < 1e-6)
        }
        // Checkpoints written by MLX's AdamW load into the fused one.
        let loaded = FusedAdamW(learningRate: 1e-3, betas: (0.9, 0.999), eps: 1e-8, weightDecay: 1e-4, computeType: .float32)
        loaded.update(parameters: ref.state())
        #expect(loaded.stepCount == 4)
        #expect(loaded.state().flattened().count == ref.state().flattened().count)
    }

    /// A point of the picture ends up where `Geometry.map` says after the warp (labels follow it).
    @Test func warpGeometryMovesPointsWithThePicture() {
        let S = 64
        for (angle, scale, tx, ty) in [(Float(0.05), Float(1.04), Float(1.9), Float(-0.6)), (-0.05, 0.96, -1.9, 0.6)] {
            for (u, v) in [(0.2, 0.3), (0.75, 0.6), (0.5, 0.5)] {
                var px = [UInt8](repeating: 0, count: S * S * 3)
                let cx = Int(u * Double(S)), cy = Int(v * Double(S))
                for y in cy - 1 ... cy + 1 { for x in cx - 1 ... cx + 1 { for ch in 0 ..< 3 { px[(y * S + x) * 3 + ch] = 255 } } }
                let warped = Augmenter.warpUInt8(MLXArray(px, [1, S, S, 3]), angle: angle, scale: scale, tx: tx, ty: ty, final: true, dtype: .float32)
                let lum = warped[0, 0..., 0..., 0].asArray(Float.self)
                var sx = 0.0, sy = 0.0, w = 0.0
                for i in lum.indices where lum[i] > 0 { let f = Double(lum[i]); sx += f * Double(i % S); sy += f * Double(i / S); w += f }
                let g = Augmenter.Geometry(angle: angle, scale: scale, tx: tx, ty: ty, size: S)
                let (mu, mv) = g.map((Double(cx) + 0.5) / Double(S), (Double(cy) + 0.5) / Double(S))
                #expect(abs(sx / w + 0.5 - mu * Double(S)) < 0.6 && abs(sy / w + 0.5 - mv * Double(S)) < 0.6,
                        "point moved to \(sx / w), \(sy / w); map says \(mu * Double(S) - 0.5), \(mv * Double(S) - 0.5)")
            }
        }
    }

    @Test func absolutePointerLabelsFollowTheWarp() {
        var space = ActionSpaceConfig.appDefault
        space.movesMouse = true
        let S = space.slotCount, ix = space.keySlots + space.pointerSlots
        var c = [Int32](repeating: 0, count: 2 * S)
        c[ix] = 100; c[ix + 1] = 10; c[S + ix] = 64; c[S + ix + 1] = 36
        let g = Augmenter.Geometry(angle: 0.04, scale: 1.03, tx: 3, ty: -2, size: 192)
        let out = Trainer.warpPointer(c, g, space: space)
        for t in 0 ..< 2 {
            let (u, v) = g.map((Double(c[t * S + ix]) + 0.5) / 128, (Double(c[t * S + ix + 1]) + 0.5) / 72)
            #expect(out[t * S + ix] == Int32(u * 128) && out[t * S + ix + 1] == Int32(v * 72))
        }
        #expect(out[100 % S] == c[100 % S]) // keys untouched
        #expect(Trainer.warpPointer(c, g, space: .gameDefault) == c) // relative mouse: nothing to move
    }

    @Test func clipPlanTrainsEachStepOnce() {
        for (n, phase) in [(1000, 0), (1000, 130), (1000, 299), (950, 12), (310, 200)] {
            let mask = [Bool](repeating: true, count: n)
            var counts = [Int](repeating: 0, count: n)
            for c in TrainingDataset.plan(lossMask: mask, length: 300, phase: phase) {
                for t in 0 ..< min(c.trainEnd ?? 300, 300) where c.start + t < n { counts[c.start + t] += 1 }
            }
            // every step at most once (short tails and tiny heads may be skipped)
            #expect(counts.allSatisfy { $0 <= 1 }, "n \(n) phase \(phase)")
            #expect(counts[phase ..< max(phase, n - 75)].allSatisfy { $0 == 1 })
        }
    }

    @Test func metalAugmentationsMatchReference() {
        let frames = MLXRandom.randInt(low: 0, high: 256, [4, 32, 32, 3]).asType(.uint8)
        let aug = Augmenter([.spatial], strength: 1)
        let ref = clip(aug.warp(frames.asType(.float32), angle: 0.04, scale: 1.03, tx: 1.5, ty: -0.7), min: 0, max: 255).round()
        let mine = Augmenter.warpUInt8(frames, angle: 0.04, scale: 1.03, tx: 1.5, ty: -0.7, final: true, dtype: .float32)
        let diff = abs(ref - mine)
        #expect(diff.max().item(Float.self) <= 1)
        #expect((diff .> 0).asType(.float32).mean().item(Float.self) < 0.002)
        let f = frames.asType(.float32)
        let cref = aug.colorJitter(f, brightness: 1.1, contrast: 0.9, saturation: 1.2, hue: 0.03) * MLXArray([Float(1.05), 0.97, 0.9])
        let cm = Augmenter.color(f, brightness: 1.1, contrast: 0.9, saturation: 1.2, hue: 0.03, gains: [1.05, 0.97, 0.9], jitter: true)
        #expect(abs(cref - cm).max().item(Float.self) < 0.01)
        #expect(abs(aug.blur(f, sigma: 1.3) - Augmenter.fastBlur(f, sigma: 1.3)).max().item(Float.self) < 0.01)
    }
}
