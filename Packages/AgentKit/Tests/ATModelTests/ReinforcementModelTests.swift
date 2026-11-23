import ATCore
import Foundation
import MLX
import MLXNN
import MLXRandom
import Testing
@testable import ATModel

@Suite(.serialized) struct ReinforcementModelTests {
    func inputs(T: Int, K: Int) -> ObservationInputs {
        ObservationInputs(values: MLXRandom.uniform(low: -1, high: 1, [1, T, K]),
                          slots: MLXArray((0 ..< T * K).map { Int32(($0 % K) * 7) }, [1, T, K]),
                          present: MLXArray((0 ..< T * K).map { $0 % 5 != 3 }, [1, T, K]))
    }

    /// A freshly added input encoder changes nothing: RL can start from any trained model.
    @Test func newReinforcementPartsLeaveThePolicyUnchanged() throws {
        MLXRandom.seed(21)
        let T = 4
        let plain = PolicyModel(architecture: tinyArchitecture(window: 3), actions: .gameDefault)
        plain.train(false)
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("rl-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        try plain.saveWeights(to: url)
        // A checkpoint without RL parts loads into a model with them.
        let rl = PolicyModel(architecture: tinyArchitecture(window: 3), actions: .gameDefault, reinforcement: true)
        try rl.loadWeights(from: url)
        rl.train(false)
        #expect(rl.hasReinforcement)
        let frames = PolicyModel.randomFrames(T, size: 32).reshaped(1, T, 32, 32, 3)
        let acts = MLXArray.zeros([1, T, plain.actions.slotCount], dtype: .int32)
        let text = MLXArray.zeros([1, T, 768]), present = MLXArray.zeros([1, T], dtype: .bool)
        let a = plain(frames: frames, actionsIn: acts, text: text, textPresent: present)
        let (b, values) = rl.forwardWithValues(frames: frames, actionsIn: acts, text: text, textPresent: present, observations: inputs(T: T, K: 5))
        #expect(abs(a.keys - b.keys).max().item(Float.self) < 1e-5)
        #expect(abs(a.x - b.x).max().item(Float.self) < 1e-5)
        #expect(values.shape == [1, T])
        #expect(values.abs().max().item(Float.self) == 0) // value head starts at zero
    }

    /// Once trained, inputs matter, and the live stepper sees them exactly as training does.
    @Test func streamingMatchesBatchWithInputs() {
        MLXRandom.seed(22)
        let W = 3, T = 7, K = 6
        let model = PolicyModel(architecture: tinyArchitecture(window: W), actions: .gameDefault, reinforcement: true)
        // give the encoder's output layer weights, as training would
        model.rlObs!.out.update(parameters: ModuleParameters.unflattened(["weight": MLXRandom.normal([model.width, model.rlObs!.out.weight.dim(1)]) * 0.2]))
        model.train(false)
        let S = model.actions.slotCount
        let frames = PolicyModel.randomFrames(T, size: 32).reshaped(1, T, 32, 32, 3)
        let counts = model.actions.slotClassCounts
        let acts = stacked((0 ..< S).map { MLXRandom.randInt(low: 0, high: counts[$0], [1, T]).asType(.int32) }, axis: -1)
        let text = MLXArray.zeros([1, T, 768]), present = MLXArray.zeros([1, T], dtype: .bool)
        let obs = inputs(T: T, K: K)
        let withInputs = model(frames: frames, actionsIn: acts, text: text, textPresent: present, observations: obs)
        let without = model(frames: frames, actionsIn: acts, text: text, textPresent: present)
        #expect(abs(withInputs.keys - without.keys).max().item(Float.self) > 1e-3)

        let stepper = PolicyStepper(model: model, contextSteps: W)
        let a = acts.asArray(Int32.self)
        var worst: Float = 0
        for t in 0 ..< T {
            let o = ObservationInputs(values: obs.values[0, t], slots: obs.slots[0, t], present: obs.present[0, t])
            let r = stepper.step(frame: frames[0, t], text: nil, previousAction: t > 0 ? Array(a[(t - 1) * S ..< t * S]) : nil,
                                 forced: Array(a[t * S ..< (t + 1) * S]), returnLogits: true, observation: o)
            worst = max(worst, abs(MLXArray(r.logits![0]) - withInputs.keys[0, t, 0]).max().item(Float.self))
            worst = max(worst, abs(MLXArray(r.logits![S - 1]) - withInputs.y[0, t, 0]).max().item(Float.self))
        }
        #expect(worst < 1e-3)
    }

    /// Inputs are a set: order doesn't matter, missing ones are ignored.
    @Test func inputOrderDoesNotMatter() {
        MLXRandom.seed(23)
        let enc = ObservationEncoder(slots: 32, hidden: 16, width: 24)
        enc.out.update(parameters: ModuleParameters.unflattened(["weight": MLXRandom.normal([24, 16])]))
        let v = MLXArray([0.5, -0.2, 0.9] as [Float]).reshaped(1, 3)
        let a = enc(ObservationInputs(values: v, slots: MLXArray([1, 4, 9] as [Int32]).reshaped(1, 3), present: MLXArray([true, true, true]).reshaped(1, 3)))
        let b = enc(ObservationInputs(values: MLXArray([0.9, 0.5, -0.2] as [Float]).reshaped(1, 3), slots: MLXArray([9, 1, 4] as [Int32]).reshaped(1, 3),
                                      present: MLXArray([true, true, true]).reshaped(1, 3)))
        #expect(abs(a - b).max().item(Float.self) < 1e-5)
        let none = enc(ObservationInputs(values: v, slots: MLXArray([1, 4, 9] as [Int32]).reshaped(1, 3), present: MLXArray([false, false, false]).reshaped(1, 3)))
        #expect(none.abs().max().item(Float.self) == 0)
    }

    @Test func inputNamesKeepTheirSlots() {
        var s = ReinforcementSettings()
        #expect(s.slots(for: ["speed", "x"]) == [0, 1])
        #expect(s.slots(for: ["x", "y", "speed"]) == [1, 2, 0])
        #expect(s.inputNames == ["speed", "x", "y"])
        s.inputNames = (0 ..< ReinforcementSettings.inputSlots).map { "n\($0)" }
        #expect(s.slots(for: ["n3", "new"]) == [3, nil])
    }
}
