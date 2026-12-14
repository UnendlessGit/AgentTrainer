import ATCore
import Foundation
import MLX
import MLXNN
import MLXRandom
import Testing
@testable import ATModel

/// 16:9 pictures: heights are whole patches, the grid is rows × columns, and the streaming stepper
/// matches the full forward pass for wide frames as it does for square ones.
@Suite(.serialized) struct WideFrameTests {
    func wide(_ a: PolicyArchitecture) -> PolicyArchitecture { var a = a; a.frameAspect = .wide; return a }

    @Test func heightsAreWholePatchesOfTheEyes() {
        var a = PolicyArchitecture()
        a.frameSize = 192
        #expect(a.frameHeight == 192 && a.gridRows == 12 && a.gridColumns == 12)   // square by default
        a.frameAspect = .wide
        #expect(a.frameHeight == 112 && a.gridRows == 7 && a.gridColumns == 12)    // 108 → 7 rows of 16
        a.encoder = .dinov2Small; a.frameSize = 224
        #expect(a.frameHeight == 126 && a.gridRows == 9 && a.gridColumns == 16)    // DINOv2: 14-pixel patches
        a.encoder = .dinov3Small
        #expect(a.frameHeight == 128 && a.gridRows == 8 && a.gridColumns == 14)
        #expect(a.frameHeight(width: 256) == 144)
    }

    @Test(arguments: [(1, ImageTokenizerKind.patches), (4, .patches), (4, .attention)])
    func streamingMatchesBatch(tokens: Int, kind: ImageTokenizerKind) {
        MLXRandom.seed(3)
        var a = wide(tinyArchitecture())
        a.frameSize = 64; a.pastActions = .summary; a.imageTokens = tokens; a.imageTokenizer = kind
        #expect(a.frameHeight == 32)
        let T = 5, actions = ActionSpaceConfig.gameDefault, S = actions.slotCount
        let model = PolicyModel(architecture: a, actions: actions)
        model.train(false)
        let frames = PolicyModel.randomFrames(T, for: a).reshaped(1, T, a.frameHeight, a.frameWidth, 3)
        let counts = actions.slotClassCounts
        let acts = stacked((0 ..< S).map { MLXRandom.randInt(low: 0, high: counts[$0], [1, T]).asType(.int32) }, axis: -1)
        let text = MLXArray.zeros([1, T, 768]), present = MLXArray.zeros([1, T], dtype: .bool)
        let batch = model(frames: frames, actionsIn: acts, text: text, textPresent: present)
        let stepper = PolicyStepper(model: model, contextSteps: T)
        let av = acts.asArray(Int32.self)
        var worst: Float = 0
        for t in 0 ..< T {
            let r = stepper.step(frame: frames[0, t], text: nil, previousAction: t > 0 ? Array(av[(t - 1) * S ..< t * S]) : nil,
                                 forced: Array(av[t * S ..< (t + 1) * S]), returnLogits: true)
            worst = max(worst, abs(MLXArray(r.logits![0]) - batch.keys[0, t, 0]).max().item(Float.self))
        }
        #expect(worst < 1e-3)
    }

    @Test func plansStreamOnWidePictures() {
        MLXRandom.seed(4)
        var a = wide(tinyArchitecture())
        a.frameSize = 64; a.hands = .plans; a.pastActions = .off; a.stepRateHz = 30; a.lookRateHz = 10; a.imageTokens = 4
        let space = ActionSpaceConfig.gameDefault
        let model = PolicyModel(architecture: a, actions: space)
        model.train(false)
        let T = 4
        let frames = PolicyModel.randomFrames(T, for: a).reshaped(1, T, a.frameHeight, a.frameWidth, 3)
        let out = model.planForward(frames: frames, history: nil, text: MLXArray.zeros([1, T, 768]), textPresent: MLXArray.zeros([1, T], dtype: .bool)).plan
        let stepper = PolicyStepper(model: model, contextSteps: T)
        let nH = space.planHeldCount
        var worst: Float = 0
        for t in 0 ..< T {
            let held = stepper.step(frame: frames[0, t], text: nil).plan!.held
            let want = out[0, t, 0..., 0 ..< nH].asType(.float32).reshaped(-1).asArray(Float.self)
            worst = max(worst, zip(held, want).map { abs(log(max($0, 1e-7) / max(1 - $0, 1e-7)) - $1) }.max() ?? 0)
        }
        #expect(worst < 2e-2)
    }

    @Test func randomFramesAnySize() {
        #expect(PolicyModel.randomFrames(2, width: 168, height: 98).shape == [2, 98, 168, 3])
    }

    @Test func poolingAveragesRealCellsOnly() {
        // 14 × 14 grid to 4 × 4: regions of 3, 4, 3 and 4 rows/columns, each the mean of its own values
        let g = MLXArray((0 ..< 196).map { Float($0) }, [1, 14, 14, 1])
        let p = ViTEyes.pool(g, to: 4).asArray(Float.self)
        let v = g.asArray(Float.self)
        func mean(_ rows: Range<Int>, _ cols: Range<Int>) -> Float {
            var s: Float = 0, n: Float = 0
            for r in rows { for c in cols { s += v[r * 14 + c]; n += 1 } }
            return s / n
        }
        let edges = [0 ..< 3, 3 ..< 7, 7 ..< 10, 10 ..< 14]
        for (i, r) in edges.enumerated() { for (j, c) in edges.enumerated() { #expect(abs(p[i * 4 + j] - mean(r, c)) < 1e-3) } }
        // wide grids: 9 × 16 to 4 × 4 (no region left empty)
        let w = ViTEyes.pool(MLXArray.ones([1, 9, 16, 2]), to: 4)
        #expect(w.shape == [1, 4, 4, 2] && abs(w - 1).max().item(Float.self) < 1e-6)
        #expect((0 ..< 4).allSatisfy { !ViTEyes.regionBounds($0, of: 4, side: 5).isEmpty })
    }

    @Test func wideEyesFeatures() {
        let e = ViTEyes(kind: .dinov2Small, frameSize: 112, frameHeight: 70, tokens: 4, width: 32)
        let f = e.features(MLXArray.zeros([1, 70, 112, 3], dtype: .uint8))
        #expect(f.shape == [1, ViTEyes.cachedTokens, VisionEncoderKind.dinov2Small.width])
        #expect(e.tokens(fromFeatures: f).shape == [1, 4, 32])
    }

    @Test func tilesSitAlongTheBottomOfWidePictures() {
        var c = ViewsConfig()
        c.mode = .tiled
        c.extras = [ExtraView(name: "a", size: 32, number: 1), ExtraView(name: "b", size: 32, number: 2)]
        let r = c.tileRects(width: 128, height: 72)
        #expect(r[0]! == (x: 96, y: 40, size: 32) && r[1]! == (x: 64, y: 40, size: 32))
    }
}
