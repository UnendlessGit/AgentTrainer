import ATCore
import Foundation
import MLX
import MLXNN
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
        for t in 0 ..< T {
            let r = stepper.step(frame: frames[0, t], text: nil, previousPlan: history[0, t].asArray(Float.self))
            let want = sigmoid(batch[0, t, 0..., 0 ..< nH].asType(.float32)).reshaped(-1).asArray(Float.self)
            worst = max(worst, zip(r.plan!.held, want).map { abs($0 - $1) }.max() ?? 0)
            #expect(r.plan!.steps == H)
        }
        #expect(worst < 1e-3)
    }

    @Test func plansStartQuiet() {
        let model = PolicyModel(architecture: { var a = tinyArchitecture(); a.hands = .plans; return a }(), actions: space)
        let out = model.planHead!(MLXArray.zeros([1, model.width]))
        let p = sigmoid(out[0, 0, 0 ..< space.planHeldCount]).asArray(Float.self)
        #expect(p.allSatisfy { $0 < 0.05 })
    }
}
