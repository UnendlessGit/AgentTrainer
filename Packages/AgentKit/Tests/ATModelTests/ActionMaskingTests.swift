import ATCore
import Foundation
import MLX
import MLXNN
import MLXRandom
import Testing
@testable import ATModel

/// Constrained decoding: sampling and RL scoring use the same distribution over valid actions.
@Suite(.serialized) struct ActionMaskingTests {
    /// A space small enough to enumerate every valid action.
    static var small: ActionSpaceConfig {
        ActionSpaceConfig(keys: ["w", "a", "s"], keySlots: 3, pointerEvents: [.left, .right], pointerSlots: 2,
                          mouseXEdges: [-0.1, 0], mouseYEdges: [-0.1, 0])
    }

    /// Every key / pointer sequence the sorted-set rule allows (`classes` incl. 0, `slots` long).
    static func sortedSequences(classes: Int, slots: Int) -> [[Int32]] {
        var out: [[Int32]] = []
        func go(_ prefix: [Int32]) {
            if prefix.count == slots { out.append(prefix); return }
            let last = prefix.last
            if last == 0 { go(prefix + [0]); return }
            go(prefix + [0])
            for c in Int32((last ?? 0) + 1) ..< Int32(classes) { go(prefix + [c]) }
        }
        go([])
        return out
    }

    @Test func constrainedProbabilitiesSumToOne() {
        MLXRandom.seed(11)
        let space = Self.small
        for still in [false, true] {
            let limits = ActionConstraints(mouseMoves: !still)
            let keys = Self.sortedSequences(classes: space.keyClasses, slots: space.keySlots)
            let ptrs = Self.sortedSequences(classes: space.pointerClasses, slots: space.pointerSlots)
            var all: [[Int32]] = []
            for k in keys { for p in ptrs { for x in 0 ..< space.xClasses { for y in 0 ..< space.yClasses {
                let a = k + p + [Int32(x), Int32(y)]
                if limits.sanitize(a, space: space) == a { all.append(a) }
            } } } }
            #expect(all.count == (still ? 8 * 4 : 8 * 4 * 9))
            let N = all.count
            func logits(_ s: Int, _ c: Int) -> MLXArray { broadcast(MLXRandom.normal([1, 1, s, c]) * 2, to: [N, 1, s, c]) }
            let l = PolicyLogits(keys: logits(space.keySlots, space.keyClasses), pointer: logits(space.pointerSlots, space.pointerClasses),
                                 x: logits(1, space.xClasses), y: logits(1, space.yClasses))
            let kinds: [ActionSpaceConfig.SlotKind] = [.key, .pointer, .x, .y]
            let allowed = kinds.map { k -> MLXArray? in
                let row = limits.allowed(k, in: space)
                return MLXArray(row, [1, 1, 1, row.count])
            }
            let actions = MLXArray(all.flatMap { $0 }, [N, 1, space.slotCount])
            let (lp, ent) = ActionMasking.logProbAndEntropy(l, actions: actions, space: space, allowed: allowed)
            let total = exp(lp).sum().item(Float.self)
            #expect(abs(total - 1) < 1e-4, "constrained probabilities over all valid actions sum to \(total)")
            #expect(ent.asArray(Float.self).allSatisfy { $0.isFinite && $0 >= 0 })
        }
    }

    @Test func stillMouseAddsNothing() {
        MLXRandom.seed(5)
        let space = Self.small
        let limits = ActionConstraints(mouseMoves: false)
        let x = MLXRandom.normal([2, 3, 1, space.xClasses]), y = MLXRandom.normal([2, 3, 1, space.yClasses])
        let zero = { (s: Int, c: Int) in MLXArray.zeros([2, 3, s, c]) }
        // keys / pointer logits equal → their part is the same with any mouse logits
        let base = PolicyLogits(keys: zero(space.keySlots, space.keyClasses), pointer: zero(space.pointerSlots, space.pointerClasses), x: x, y: y)
        let other = PolicyLogits(keys: base.keys, pointer: base.pointer, x: x * 5 + 3, y: -y)
        var a = [Int32](repeating: 0, count: space.slotCount)
        a[space.keySlots + space.pointerSlots] = Int32(space.zeroXClass); a[space.keySlots + space.pointerSlots + 1] = Int32(space.zeroYClass)
        let actions = broadcast(MLXArray(a).reshaped(1, 1, -1), to: [2, 3, space.slotCount])
        let kinds: [ActionSpaceConfig.SlotKind] = [.key, .pointer, .x, .y]
        let allowed = kinds.map { k -> MLXArray? in let r = limits.allowed(k, in: space); return MLXArray(r, [1, 1, 1, r.count]) }
        let (lp1, e1) = ActionMasking.logProbAndEntropy(base, actions: actions, space: space, allowed: allowed)
        let (lp2, e2) = ActionMasking.logProbAndEntropy(other, actions: actions, space: space, allowed: allowed)
        #expect(abs(lp1 - lp2).max().item(Float.self) < 1e-5)
        #expect(abs(e1 - e2).max().item(Float.self) < 1e-5)
    }

    @Test func stepperSamplesOnlyAllowedCanonicalActions() {
        MLXRandom.seed(9)
        var space = ActionSpaceConfig.gameDefault
        space.movesMouse = false
        let model = PolicyModel(architecture: tinyArchitecture(), actions: space)
        model.train(false)
        let allowedKeys = Set(["w", "a", "s", "d"].compactMap { space.keyIndex[$0] }.map(Int32.init))
        let keyMask = (0 ..< space.keyClasses).map { $0 == 0 || allowedKeys.contains(Int32($0)) }
        let limits = ActionConstraints(keys: keyMask, pointer: [true] + Array(repeating: false, count: space.pointerClasses - 1), mouseMoves: false)
        for eager in [false, true] {
            let stepper = PolicyStepper(model: model, contextSteps: 4)
            stepper.temperature = 4 // flat: an unconstrained sampler would break every rule
            stepper.constraints = limits
            let frame = MLXRandom.randInt(low: 0, high: 256, [32, 32, 3]).asType(.uint8)
            for _ in 0 ..< 12 {
                let c = stepper.step(frame: frame, text: nil, returnLogits: eager).classes
                #expect(c == space.canonical(c))
                #expect(c[0 ..< space.keySlots].allSatisfy { $0 == 0 || allowedKeys.contains($0) })
                #expect(c[space.keySlots ..< space.keySlots + space.pointerSlots].allSatisfy { $0 == 0 })
                #expect(c[space.keySlots + space.pointerSlots] == Int32(space.zeroXClass))
                #expect(c[space.keySlots + space.pointerSlots + 1] == Int32(space.zeroYClass))
            }
        }
    }

    /// What the stepper records while playing (log-probability of the sampled action, value
    /// estimate) is what the training forward computes for the same steps: PPO's behaviour numbers.
    @Test func playedLogProbsAndValuesMatchTheTrainingForward() {
        MLXRandom.seed(21)
        var space = ActionSpaceConfig.gameDefault
        space.movesMouse = false
        let model = PolicyModel(architecture: tinyArchitecture(), actions: space, reinforcement: true)
        // give the (zero-initialised) value head something to say
        let w = model.parameters().flattened().first { $0.0 == "rl_value.out.weight" }!.1
        model.update(parameters: ModuleParameters.unflattened([("rl_value.out.weight", MLXRandom.normal(w.shape) * 0.5)]))
        model.train(false)
        let T = 6, S = space.slotCount
        let frames = MLXRandom.randInt(low: 0, high: 256, [T, 32, 32, 3]).asType(.uint8)
        let stepper = PolicyStepper(model: model)
        stepper.computesValue = true
        var classes: [Int32] = [], logps: [Float] = [], values: [Float] = []
        for t in 0 ..< T {
            let r = stepper.step(frame: frames[t], text: nil)
            classes += r.classes; logps.append(r.logProb!); values.append(r.value!)
        }
        let (logits, v) = model.forwardWithValues(frames: frames.reshaped(1, T, 32, 32, 3), actionsIn: MLXArray(classes, [1, T, S]),
                                                  text: MLXArray.zeros([1, T, 768]), textPresent: MLXArray.zeros([1, T], dtype: .bool))
        let limits = ActionConstraints(space: space)
        let kinds: [ActionSpaceConfig.SlotKind] = [.key, .pointer, .x, .y]
        let allowed = kinds.map { k -> MLXArray? in let r = limits.allowed(k, in: space); return MLXArray(r, [1, 1, 1, r.count]) }
        let (lp, _) = ActionMasking.logProbAndEntropy(logits, actions: MLXArray(classes, [1, T, S]), space: space, allowed: allowed)
        let full = lp.reshaped(-1).asArray(Float.self), fullV = v.reshaped(-1).asArray(Float.self)
        for t in 0 ..< T {
            #expect(abs(full[t] - logps[t]) < 2e-3, "step \(t): played log-prob \(logps[t]) vs training \(full[t])")
            #expect(abs(fullV[t] - values[t]) < 2e-3, "step \(t): played value \(values[t]) vs training \(fullV[t])")
        }
        #expect(values.contains { abs($0) > 1e-3 })
    }

    @Test func trainingNeverAttendsBeyondTheMemory() {
        var a = tinyArchitecture()
        a.stepRateHz = 10; a.memorySeconds = 0.4 // 4 steps of memory
        let model = PolicyModel(architecture: a, actions: .gameDefault)
        #expect(model.history(forLayer: 0, steps: 3) == 2)
        #expect(model.history(forLayer: 0, steps: 4) == 3)
        #expect(model.history(forLayer: 0, steps: 12) == 3)
        a.historySteps = [2, 9]
        let windowed = PolicyModel(architecture: a, actions: .gameDefault)
        #expect(windowed.history(forLayer: 0, steps: 12) == 1)
        #expect(windowed.history(forLayer: 1, steps: 12) == 3)
    }
}
