import ATCore
import Foundation
import MLX
import MLXNN
import MLXRandom
import Testing
@testable import ATModel

/// Past actions (classic / summary / off) and image tokens (1 or a resampler with K): the streaming
/// stepper must match the full forward pass in every layout, and classic models must be unchanged.
@Suite(.serialized) struct LayoutOptionsTests {
    func arch(_ past: PastActions?, _ k: Int?, _ kind: ImageTokenizerKind? = nil) -> PolicyArchitecture {
        var a = tinyArchitecture()
        a.pastActions = past
        a.imageTokens = k
        a.imageTokenizer = kind
        return a
    }

    func streamingWorstError(_ a: PolicyArchitecture, history: Bool = true) -> Float {
        MLXRandom.seed(5)
        let T = 6
        let actions = ActionSpaceConfig.gameDefault
        let model = PolicyModel(architecture: a, actions: actions)
        model.train(false)
        let S = actions.slotCount
        let frames = PolicyModel.randomFrames(T, size: 32).reshaped(1, T, 32, 32, 3)
        let counts = actions.slotClassCounts
        let acts = stacked((0 ..< S).map { MLXRandom.randInt(low: 0, high: counts[$0], [1, T]).asType(.int32) }, axis: -1)
        let text = MLXRandom.normal([1, T, 768])
        let present = MLXArray((0 ..< T).map { $0 % 2 == 0 }).reshaped(1, T)
        let keep = history ? nil : MLXArray.zeros([1, T], dtype: .bool)
        let batch = model(frames: frames, actionsIn: acts, text: text, textPresent: present, historyKeep: keep)
        let stepper = PolicyStepper(model: model, contextSteps: T)
        stepper.useActionHistory = history
        let av = acts.asArray(Int32.self), pres = present.asArray(Bool.self)
        var worst: Float = 0
        for t in 0 ..< T {
            let r = stepper.step(frame: frames[0, t], text: pres[t] ? text[0, t].asArray(Float.self) : nil,
                                 previousAction: t > 0 ? Array(av[(t - 1) * S ..< t * S]) : nil,
                                 forced: Array(av[t * S ..< (t + 1) * S]), returnLogits: true)
            worst = max(worst, abs(MLXArray(r.logits![0]) - batch.keys[0, t, 0]).max().item(Float.self))
            worst = max(worst, abs(MLXArray(r.logits![S - 1]) - batch.y[0, t, 0]).max().item(Float.self))
        }
        return worst
    }

    @Test(arguments: [(PastActions.summary, 1), (.off, 1), (.classic, 4), (.summary, 9), (.off, 16)])
    func streamingMatchesBatch(past: PastActions, tokens: Int) {
        #expect(streamingWorstError(arch(past, tokens)) < 1e-3)
    }

    @Test(arguments: [(PastActions.off, 4), (.summary, 16), (.classic, 9)])
    func streamingMatchesBatchWithAttentionTokens(past: PastActions, tokens: Int) {
        #expect(streamingWorstError(arch(past, tokens, .attention)) < 1e-3)
    }

    @Test func patchesCoverTheGridInOrder() {
        // 2 × 2 cells of 1 channel each, 4 patches of one cell: token i must come from cell i only.
        let p = PatchTokenizer(channels: 1, side: 2, tokens: 4, width: 1)
        p.update(parameters: ModuleParameters.unflattened(["proj.weight": MLXArray.ones([1, 1]), "proj.bias": MLXArray.zeros([1]),
                                                           "token_pos": MLXArray.zeros([4, 1])]))
        let out = p(MLXArray([Float(1), 2, 3, 4]).reshaped(1, 4)).reshaped(4).asArray(Float.self)
        #expect(out == [1, 2, 3, 4])
        // a 3 × 3 grid in 2 × 2 patches is padded to 4 × 4
        let q = PatchTokenizer(channels: 1, side: 3, tokens: 4, width: 2)
        #expect(q(MLXArray.zeros([2, 9])).shape == [2, 4, 2])
    }

    @Test func streamingMatchesBatchWithHistoryHidden() {
        #expect(streamingWorstError(arch(.summary, 4), history: false) < 1e-3)
        #expect(streamingWorstError(arch(nil, nil), history: false) < 1e-3)
    }

    @Test func tokensPerStepAndParameters() {
        let actions = ActionSpaceConfig.gameDefault
        let classic = PolicyModel(architecture: arch(nil, nil), actions: actions)
        #expect(classic.layout.tokensPerStep == 4 + actions.slotCount)
        let keys = Set(classic.parameters().flattened().map(\.0))
        #expect(keys.contains("vision.proj.weight") && !keys.contains { $0.hasPrefix("vision.resampler") })
        let off = PolicyModel(architecture: arch(.off, 16), actions: actions)
        #expect(off.layout.tokensPerStep == 1 + 16 + 1 + 1)
        #expect(arch(.off, 16).tokensPerStep(slots: actions.slotCount) == off.layout.tokensPerStep)
        #expect(PolicyModel(architecture: arch(.summary, nil), actions: actions).layout.tokensPerStep == 5)
        let rk = Set(off.parameters().flattened().map(\.0))
        #expect(!rk.contains("vision.proj.weight") && rk.contains("vision.patches.token_pos"))
        let att = Set(PolicyModel(architecture: arch(.off, 4, .attention), actions: actions).parameters().flattened().map(\.0))
        #expect(att.contains("vision.resampler.queries") && !att.contains { $0.hasPrefix("vision.patches") })
        // Past-action settings keep the same parameters (only the layout differs).
        #expect(Set(PolicyModel(architecture: arch(.summary, nil), actions: actions).parameters().flattened().map(\.0)) == keys)
    }

    @Test func classicWeightsLoadIntoATrainingCopyWithTheExtraHead() throws {
        let actions = ActionSpaceConfig.gameDefault
        let a = PolicyModel(architecture: arch(.off, 4), actions: actions)
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("w-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        try a.saveWeights(to: url)
        let b = PolicyModel(architecture: arch(.off, 4), actions: actions, auxiliary: true)
        try b.loadWeights(from: url)   // aux head missing from the file: keeps its fresh weights
        #expect(b.auxPrevious != nil)
        try b.saveWeights(to: url)
        try a.loadWeights(from: url)   // and a Run copy ignores the head in the file
    }

    @Test(arguments: [ImageTokenizerKind.patches, .attention])
    func insideViewWorksWithSeveralImageTokensAndNoHistory(kind: ImageTokenizerKind) {
        MLXRandom.seed(9)
        let model = PolicyModel(architecture: arch(.off, 4, kind), actions: .gameDefault)
        model.train(false)
        let stepper = PolicyStepper(model: model, contextSteps: 4)
        let frames = PolicyModel.randomFrames(3, size: 32)
        var last: StepResult?
        for t in 0 ..< 3 {
            last = stepper.step(frame: frames[t], text: nil, insight: InsightRequest(heatmap: .decision, intents: true, occlusion: false))
        }
        let heat = last?.insight?.heat ?? []
        #expect(heat.count == 4)   // a 2 × 2 grid for 32-pixel frames
        #expect(heat.allSatisfy { $0.isFinite })
        let enc = stepper.step(frame: frames[0], text: nil, insight: InsightRequest(heatmap: .encoding, intents: false))
        #expect((enc.insight?.heat ?? []).count == 4)
    }
}
