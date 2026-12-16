import ATCore
import Foundation
import MLX
import MLXNN
import MLXOptimizers
import MLXRandom
import Testing
@testable import ATModel

@Suite(.serialized) struct PlanTests {
    let space = ActionSpaceConfig.gameDefault

    @Test func rowsRoundTrip() {
        var a = TimestepAction()
        a.keys = ["w", "space"]; a.pointer = [.left]; a.dx = 12.5; a.dy = -3
        let row = space.planRow(a)
        #expect(row.count == space.planWidth)
        let back = space.planAction(held: row[0 ..< space.planHeldCount].map { $0 > 0.5 }, mouseX: Double(row[space.planWidth - 2]), mouseY: Double(row[space.planWidth - 1]))
        #expect(back.keys == a.keys && back.pointer == a.pointer)
        #expect(abs(back.dx - a.dx) < 1e-3 && abs(back.dy - a.dy) < 1e-3)
        #expect(abs(ActionSpaceConfig.mouseToUnit(500)) <= 1.0001)
    }

    @Test func summaryHoldsPressesAndAddsMovement() {
        var a = TimestepAction(); a.keys = ["w"]; a.dx = 10
        var b = TimestepAction(); b.keys = ["d"]; b.dx = 5
        let s = space.planSummary([space.planRow(a), space.planRow(b)][...])
        let held = space.planAction(held: s[0 ..< space.planHeldCount].map { $0 > 0.5 }, mouseX: Double(s[space.planWidth - 2]), mouseY: 0)
        #expect(held.keys == ["w", "d"])   // w was pressed during the interval, d held at the end
        #expect(abs(held.dx - 15) < 1e-3)
    }

    @Test func coherentSamplingHoldsRunsAndCapsKeys() {
        let nH = space.planHeldCount, H = 4
        var held = [Float](repeating: 0.01, count: H * nH)
        let w = space.keys.firstIndex(of: "w")!
        for (h, p) in [0.2, 0.6, 0.7, 0.4].enumerated() { held[h * nH + w] = Float(p) }
        // six keys all very likely: only keySlots (4) may be held at once
        for k in 0 ..< 6 where k != w { for h in 0 ..< H { held[h * nH + k] = 0.9 } }
        let out = PlanOutput(steps: H, heldCount: nH, held: held, mouse: [Float](repeating: 0, count: 2 * H))
        var r = [Float](repeating: 0.5, count: nH)   // the six others are held (0.9 > 0.5); w would be at steps 1-2
        let acts = out.actions(space: space, random: r)
        #expect(acts.map { $0.keys.contains("w") } == [false, false, false, false])  // w capped out: the others are likelier
        r = [Float](repeating: 0.99, count: nH); r[w] = 0.35
        let solo = PlanOutput(steps: H, heldCount: nH, held: (0 ..< H * nH).map { i in i % nH == w ? held[i] : 0.01 }, mouse: [Float](repeating: 0, count: 2 * H))
        #expect(solo.actions(space: space, random: r).map { $0.keys.contains("w") } == [false, true, true, true])
        #expect(acts.allSatisfy { $0.keys.count <= space.keySlots })
    }

    /// A held key keeps its random number (its hold isn't cut by a new draw); a released one gets a new one.
    @Test func noiseKeepsHeldKeys() {
        PlanNoise.keepsWhileHeld = true
        defer { PlanNoise.keepsWhileHeld = false }
        var n = PlanNoise()
        let k = space.planHeldCount, w = space.keys.firstIndex(of: "w")!, d = space.keys.firstIndex(of: "d")!
        let first = n.next(count: k, held: [Bool](repeating: false, count: k))
        var held = [Bool](repeating: false, count: k); held[w] = true
        var changed = 0
        for _ in 0 ..< 20 {
            let u = n.next(count: k, held: held)
            #expect(u[w] == first[w])
            if u[d] != first[d] { changed += 1 }
        }
        #expect(changed > 0)
        var a = TimestepAction(); a.keys = ["w"]; a.pointer = [.left]
        let h = PlanNoise.held(a, space: space)
        #expect(h[w] && !h[d] && h[space.keys.count + space.pointerEvents.firstIndex(of: .left)!])
    }

    @Test func ratesAndMemory() {
        var a = PolicyArchitecture()
        a.stepRateHz = 60; a.hands = .plans; a.lookRateHz = 14; a.memorySeconds = 10
        #expect(a.lookRate == 12)            // the nearest whole fraction of 60 at or below 14
        #expect(a.actStepsPerLook == 5)
        #expect(a.contextSteps == 120)       // memory counts looks
        a.planSeconds = 0.05
        #expect(a.planSteps == 5)            // a plan always reaches the next look
        a.hands = .classic
        #expect(a.lookRate == 60 && a.contextSteps == 600)
    }

    @Test(arguments: [PastActions.off, .summary])
    func streamingMatchesPlanForward(past: PastActions) {
        MLXRandom.seed(11)
        var arch = tinyArchitecture()
        arch.hands = .plans; arch.pastActions = past; arch.stepRateHz = 30; arch.lookRateHz = 10
        let model = PolicyModel(architecture: arch, actions: space)
        model.train(false)
        let T = 5, A = space.planWidth
        let frames = PolicyModel.randomFrames(T, size: 32).reshaped(1, T, 32, 32, 3)
        let history = MLXRandom.uniform(0 ..< 1, [1, T, A])
        let text = MLXArray.zeros([1, T, 768]), present = MLXArray.zeros([1, T], dtype: .bool)
        let batch = model.planForward(frames: frames, history: history, text: text, textPresent: present).plan
        let stepper = PolicyStepper(model: model, contextSteps: T)
        stepper.temperature = 1
        let nH = space.planHeldCount, H = arch.planSteps
        var worst: Float = 0
        func logit(_ p: Float) -> Float { log(max(p, 1e-7) / max(1 - p, 1e-7)) }
        for t in 0 ..< T {
            // step t's past-action tokens follow its a_out, so look t reads history[t - 1] (Run: since the last look)
            let prev = t > 0 ? history[0, t - 1].asArray(Float.self) : nil
            let r = stepper.step(frame: frames[0, t], text: nil, previousPlan: prev)
            let want = batch[0, t, 0..., 0 ..< nH].asType(.float32).reshaped(-1).asArray(Float.self)
            // compare logits: near the −4 start bias probabilities hide differences
            worst = max(worst, zip(r.plan!.held.map(logit), want).map { abs($0 - $1) }.max() ?? 0)
            #expect(r.plan!.steps == H)
        }
        #expect(worst < 2e-2)
    }

    /// The plan head starts with the mouse exactly still (its rows zero: random ones taught keyboard-only
    /// models to ignore the picture) and keys at their share in the data once training sets it.
    @Test func headStartsStillAndAtBaseRates() {
        let model = PolicyModel(architecture: { var a = tinyArchitecture(); a.hands = .plans; return a }(), actions: space)
        let head = model.planHead!
        let out = head(MLXRandom.normal([3, model.width]))
        let nH = space.planHeldCount
        #expect(abs(out[.ellipsis, nH...]).max().item(Float.self) == 0)
        var rates = [Float](repeating: 0.01, count: nH); rates[0] = 0.3
        head.setHeldRates(rates)
        let b = sigmoid(head.out.bias![0 ..< nH]).asArray(Float.self)
        #expect(abs(b[0] - 0.3) < 1e-4 && abs(b[1] - 0.01) < 1e-4)
        // Data that moves the mouse wakes its rows (zero rows pass no gradient back to the trunk);
        // the key and button rows and the biases stay as they were.
        let before = head.out.weight[0 ..< nH].asType(.float32)
        head.wakeMouse()
        let w = head.out.weight.asType(.float32)
        #expect(abs(w[nH...]).max().item(Float.self) > 0)
        #expect(abs(w[0 ..< nH] - before).max().item(Float.self) == 0)
        #expect(abs(sigmoid(head.out.bias![0]).item(Float.self) - 0.3) < 1e-4)
        #expect(abs(head(MLXRandom.normal([3, model.width]))[.ellipsis, nH...]).max().item(Float.self) > 0)
    }

    @Test func plansStartQuiet() {
        // before training sets the data's rates: every key and button biased to ~2% held
        let model = PolicyModel(architecture: { var a = tinyArchitecture(); a.hands = .plans; return a }(), actions: space)
        let b = sigmoid(model.planHead!.out.bias![0 ..< space.planHeldCount]).asArray(Float.self)
        #expect(b.allSatisfy { $0 < 0.05 })
    }
}

/// The flow mouse head keeps two different moves apart where a single guess would average them.
@Suite(.serialized) struct FlowMouseTests {
    /// Its own random state: the shared one is a lazy chain that other suites, building models in parallel,
    /// make hundreds of draws long, and walking it for the gradient overflows a 512 KB test thread.
    @Test func learnsBothOfTwoMoves() {
        withRandomState(MLXRandom.RandomState(seed: 5)) { trainOnTwoMoves() }
    }

    private func trainOnTwoMoves() {
        let head = FlowMouseHead(width: 16, steps: 4)
        let opt = Adam(learningRate: 3e-3)
        let state = MLXArray.ones([64, 16])
        let lossGrad = valueAndGrad(model: head) { (h: FlowMouseHead, x: [MLXArray]) -> [MLXArray] in
            [h.loss(state: x[0], target: x[1], mask: MLXArray.ones([64, 4]))]
        }
        for _ in 0 ..< 600 {
            // half the paths go +0.5 the whole way, half −0.5
            let sign = MLXRandom.randInt(low: 0, high: 2, [64, 1, 1]).asType(.float32) * 2 - 1
            let target = broadcast(sign * 0.5, to: [64, 4, 2])
            let (_, g) = lossGrad(head, [state, target])
            opt.update(model: head, gradients: g)
            eval(head, opt)
        }
        let draws = head.sample(state: MLXArray.ones([400, 16])).mean(axes: [1, 2]).asArray(Float.self)
        let up = draws.filter { $0 > 0.3 }.count, down = draws.filter { $0 < -0.3 }.count, middle = draws.filter { abs($0) < 0.15 }.count
        #expect(up > 100 && down > 100, "both moves: \(up) up, \(down) down")
        #expect(middle < 40, "few averaged paths: \(middle)")
    }

    @Test func stepperDrawsTheSteadiestPathAtZeroTemperature() {
        MLXRandom.seed(6)
        var a = tinyArchitecture()
        a.hands = .plans; a.pastActions = .off; a.stepRateHz = 20; a.lookRateHz = 20; a.mouseHead = .flow
        let model = PolicyModel(architecture: a, actions: .gameDefault)
        model.train(false)
        let flow = try! #require(model.planHead?.flow)
        // give the head something to say
        flow.update(parameters: ModuleParameters.unflattened(flow.parameters().flattened().map { ($0.0, MLXRandom.normal($0.1.shape) * 0.1) }))
        let T = 3
        let frames = PolicyModel.randomFrames(T, size: 32).reshaped(1, T, 32, 32, 3)
        let (_, aOut) = model.planForward(frames: frames, history: nil, text: MLXArray.zeros([1, T, 768]), textPresent: MLXArray.zeros([1, T], dtype: .bool))
        let want = flow.sample(state: aOut, noiseScale: 0)
        let stepper = PolicyStepper(model: model, contextSteps: T)
        stepper.temperature = 0
        for t in 0 ..< T {
            let p = stepper.step(frame: frames[0, t], text: nil).plan!
            let w = want[0, t].reshaped(-1).asArray(Float.self)
            #expect(zip(p.mouse, w).allSatisfy { abs($0 - $1) < 2e-3 })
        }
    }
}
