import ATCore
import Foundation
import MLX
import MLXNN
import MLXRandom
import Testing
@testable import ATModel

@Suite(.serialized) struct MultiViewTests {
    func architecture(_ mode: ViewsConfig.Mode, sizes: [Int] = [32, 16]) -> PolicyArchitecture {
        var a = tinyArchitecture(window: 3)
        a.views = ViewsConfig(mode: mode, extras: sizes.enumerated().map { ExtraView(id: "v\($0.offset)", name: "View \($0.offset)", size: $0.element) })
        return a
    }

    /// Streaming one step at a time gives the same logits as the batch forward, with extra views
    /// (one of them missing on some steps).
    @Test(arguments: [ViewsConfig.Mode.tokens, .tiled]) func streamingMatchesBatchWithViews(mode: ViewsConfig.Mode) {
        MLXRandom.seed(5)
        let T = 7
        let arch = mode == .tiled ? architecture(.tiled, sizes: [16, 8]) : architecture(.tokens)
        let actions = ActionSpaceConfig.gameDefault
        let model = PolicyModel(architecture: arch, actions: actions)
        // give the views learned-looking weights so they actually matter
        for (_, v) in model.viewTokens { v.update(parameters: ModuleParameters.unflattened(["out.weight": MLXRandom.normal(v.out.weight.shape) * 0.05, "label": MLXRandom.normal([1, 128]) * 0.1])) }
        model.train(false)
        let S = actions.slotCount
        let frames = PolicyModel.randomFrames(T, size: 32).reshaped(1, T, 32, 32, 3)
        var vframes: [String: MLXArray] = [:]
        for v in arch.extraViews { vframes[v.id] = MLXRandom.randInt(low: 0, high: 256, [1, T, v.size, v.size, 3]).asType(.uint8) }
        // view 1 is missing on odd steps
        let presentB = MLXArray((0 ..< T).map { Float($0 % 2 == 0 ? 1 : 0) }).reshaped(1, T)
        let inputs = ViewInputs(frames: vframes, present: ["v1": presentB])
        let counts = actions.slotClassCounts
        let acts = stacked((0 ..< S).map { MLXRandom.randInt(low: 0, high: counts[$0], [1, T]).asType(.int32) }, axis: -1)
        let text = MLXRandom.normal([1, T, 768])
        let present = MLXArray((0 ..< T).map { _ in false }).reshaped(1, T)
        let batch = model(frames: frames, actionsIn: acts, text: text, textPresent: present, views: inputs)
        let stepper = PolicyStepper(model: model, contextSteps: 3)
        let a = acts.asArray(Int32.self)
        var worst: Float = 0
        for t in 0 ..< T {
            var step: [String: MLXArray] = ["v0": vframes["v0"]![0, t]]
            if t % 2 == 0 { step["v1"] = vframes["v1"]![0, t] }
            var frame = frames[0, t]
            if mode == .tiled {
                let p = ViewInputs(frames: step.mapValues { $0 }, present: [:])
                frame = ViewTiling.compose(main: frame, views: arch.views!, inputs: p)
            }
            let r = stepper.step(frame: frame, text: nil, previousAction: t > 0 ? Array(a[(t - 1) * S ..< t * S]) : nil,
                                 forced: Array(a[t * S ..< (t + 1) * S]), returnLogits: true, views: mode == .tokens ? step : nil)
            worst = max(worst, abs(MLXArray(r.logits![0]) - batch.keys[0, t, 0]).max().item(Float.self))
            worst = max(worst, abs(MLXArray(r.logits![S - 1]) - batch.y[0, t, 0]).max().item(Float.self))
        }
        #expect(worst < 1e-3)
    }

    /// Token mode adds one image-type token per view; tiled mode adds none.
    @Test func layoutCountsViewTokens() {
        let base = PolicyModel(architecture: tinyArchitecture(), actions: .gameDefault).layout.tokensPerStep
        #expect(PolicyModel(architecture: architecture(.tokens), actions: .gameDefault).layout.tokensPerStep == base + 2)
        #expect(PolicyModel(architecture: architecture(.tiled, sizes: [16, 8]), actions: .gameDefault).layout.tokensPerStep == base)
    }

    /// A checkpoint without views loads into a model with views (they start closed), and a view's
    /// weights follow its id when another view is removed.
    @Test func viewWeightsLoadByID() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("at-views-\(UUID()).safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        let plain = PolicyModel(architecture: tinyArchitecture(window: 3), actions: .gameDefault)
        try plain.saveWeights(to: url)
        let withViews = PolicyModel(architecture: architecture(.tokens), actions: .gameDefault)
        try withViews.loadWeights(from: url)
        #expect(withViews.viewStrength.values.allSatisfy { $0 == 0 }) // new views start switched off

        let v1 = withViews.viewTokens["v1"]!
        v1.update(parameters: ModuleParameters.unflattened(["out.weight": MLXArray.ones(v1.out.weight.shape) * 0.42, "label": MLXArray.ones([1, 128]) * 0.3]))
        try withViews.saveWeights(to: url)
        var fewer = architecture(.tokens)
        fewer.views!.extras.removeFirst() // drop v0, keep v1
        let later = PolicyModel(architecture: fewer, actions: .gameDefault)
        try later.loadWeights(from: url)
        #expect(abs(later.viewStrength["v1"]! - 0.42) < 1e-6)

        var resized = architecture(.tokens)
        resized.views!.extras[1].size = 48 // a new resolution starts that view's projection afresh
        let again = PolicyModel(architecture: resized, actions: .gameDefault)
        try again.loadWeights(from: url)
        #expect(again.viewStrength["v1"]! == 0) // the whole view starts afresh
        #expect(again.viewTokens["v1"]!.label.abs().sum().item(Float.self) == 0)
    }

    /// Model files from before window numbers get their views numbered in order; numbers stay.
    @Test func olderViewsGetNumbersInOrder() throws {
        let old = #"{"mode":"tokens","extras":[{"id":"a","name":"Rear","size":128},{"id":"b","name":"Left","size":64}]}"#
        let c = try JSONDecoder().decode(ViewsConfig.self, from: Data(old.utf8))
        #expect(c.extras.map(\.number) == [1, 2])
        let mixed = #"{"mode":"tiled","extras":[{"id":"a","name":"Rear","size":64,"number":3},{"id":"b","name":"Left","size":64}]}"#
        let m = try JSONDecoder().decode(ViewsConfig.self, from: Data(mixed.utf8))
        #expect(m.extras.map(\.number) == [3, 1])
        #expect(m.nextFreeNumber(after: m.extras) == 2)
        let back = try JSONDecoder().decode(ViewsConfig.self, from: JSONEncoder().encode(m))
        #expect(back == m)
    }

    @Test func tilesLandAlongTheBottomRight() {
        let cfg = ViewsConfig(mode: .tiled, extras: [ExtraView(id: "a", name: "A", size: 16), ExtraView(id: "b", name: "B", size: 8), ExtraView(id: "c", name: "C", size: 16)])
        let r = cfg.tileRects(mainSize: 32)
        #expect(r[0]! == (16, 16, 16))
        #expect(r[1]! == (8, 24, 8))
        #expect(r[2] == nil) // doesn't fit
        let main = MLXArray.zeros([32, 32, 3], dtype: .uint8)
        let tile = MLXArray.ones([16, 16, 3], dtype: .uint8) * 200
        let out = ViewTiling.compose(main: main, views: cfg, inputs: ViewInputs(frames: ["a": tile]))
        #expect(out[20, 20, 0].item(UInt8.self) == 200)
        #expect(out[0, 0, 0].item(UInt8.self) == 0)
    }
}
