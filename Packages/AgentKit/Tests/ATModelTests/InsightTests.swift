import ATCore
import Foundation
import MLX
import MLXNN
import MLXRandom
import Testing
@testable import ATModel

@Suite(.serialized) struct InsightTests {
    static func makeModel() -> PolicyModel {
        var a = tinyArchitecture()
        a.frameSize = 64
        let model = PolicyModel(architecture: a, actions: .gameDefault)
        // a random stem outputs ~0 for any picture: use Pixel2Play's when it's downloaded
        let ckpt = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Application Support/AgentTrainer/Pretrained/p2p-150M/checkpoint.ckpt")
        if FileManager.default.fileExists(atPath: ckpt.path) { try? P2PImporter.loadVisionStem(checkpoint: ckpt, into: model) }
        model.train(false)
        return model
    }

    /// `deterministic`: frames from fixed keys and forced (not sampled) actions at every step, so two
    /// runs see identical inputs even while other suites use MLX's global random state in parallel.
    func run(_ request: InsightRequest, steps: Int = 5, model given: PolicyModel? = nil, deterministic: Bool = false) -> (StepResult, PolicyModel) {
        MLXRandom.seed(11)
        let model = given ?? Self.makeModel()
        let stepper = PolicyStepper(model: model, contextSteps: 4)
        let S = model.actions.slotCount
        var last: StepResult!
        for t in 0 ..< steps {
            let frame = deterministic ? MLXRandom.randInt(low: 0, high: 256, [64, 64, 3], key: MLXRandom.key(UInt64(100 + t))).asType(.uint8)
                                      : MLXRandom.randInt(low: 0, high: 256, [64, 64, 3]).asType(.uint8)
            let forced = (0 ..< S).map { _ in Int32(0) }
            last = stepper.step(frame: frame, text: nil, forced: t == steps - 1 || deterministic ? forced : nil, returnLogits: t == steps - 1,
                                insight: t == steps - 1 ? request : nil)
        }
        return (last, model)
    }

    /// Re-running the step from the image features gives exactly the probability the step had.
    @Test func rerunMatchesTheStep() throws {
        let (r, _) = run(InsightRequest(heatmap: .decision, intents: true, occlusion: true))
        let i = try #require(r.insight)
        let p = try #require(i.chosenProbability), q = try #require(i.rerunProbability)
        #expect(abs(p - q) < 1e-4 * max(1, p) + 1e-6, "rerun \(q) vs step \(p)")
        // and the step's own logits agree (forced classes = chosen)
        let logits = try #require(r.logits)
        var lp: Float = 0
        for (s, l) in logits.enumerated() {
            let v = MLXArray(l)
            lp += logSoftmax(v).asArray(Float.self)[Int(r.classes[s])]
        }
        #expect(abs(exp(lp) - p) < 1e-4)
    }

    @Test func heatmapsAndMemoryAreWellFormed() throws {
        let (r, model) = run(InsightRequest(heatmap: .decision, perAction: true, intents: true, memory: true, state: true))
        let i = try #require(r.insight)
        let s = 64 / 16
        #expect(i.grid == s)
        let heat = try #require(i.heat)
        #expect(heat.count == s * s)
        #expect(heat.allSatisfy { $0.isFinite && $0 >= 0 && $0 <= 1 })
        #expect(abs((heat.max() ?? 0) - 1) < 1e-5 || heat.allSatisfy { $0 == 0 })
        #expect(i.memory.count == 4)
        #expect(abs(i.memory.reduce(0, +) - 1) < 1e-3, "memory sums to \(i.memory.reduce(0, +))")
        #expect(i.memory.allSatisfy { $0 >= 0 })
        #expect(i.state?.count == model.width)
        #expect(i.confidence >= 0 && i.confidence <= 1)
        for h in i.actionHeats { #expect(h.values.count == s * s) }
    }

    /// The compiled gradient pass gives the same heatmap as the plain one.
    @Test func compiledHeatmapMatchesPlain() throws {
        let (a, model) = run(InsightRequest(heatmap: .decision, intents: false), deterministic: true)
        PolicyStepper.compilesInsight = false
        defer { PolicyStepper.compilesInsight = true }
        let (b, _) = run(InsightRequest(heatmap: .decision, intents: false), model: model, deterministic: true)
        let x = try #require(a.insight?.heat), y = try #require(b.insight?.heat)
        let worst = zip(x, y).map { abs($0 - $1) }.max() ?? 0
        #expect(worst < 0.02, "compiled vs plain differ by \(worst)")
    }

    @Test func encodingHeatIsEachCellsShare() throws {
        let (r, _) = run(InsightRequest(heatmap: .encoding, intents: false))
        let heat = try #require(r.insight?.heat)
        #expect(heat.count == 16)
        #expect((heat.max() ?? 0) > 0.99 || heat.allSatisfy { $0 == 0 })
    }

    /// Key probabilities equal the step's own slot distributions (summed over key slots).
    @Test func intentsMatchTheLogits() throws {
        let (r, model) = run(InsightRequest(intents: true))
        let i = try #require(r.insight), logits = try #require(r.logits)
        let ks = model.actions.keySlots
        var expected = [Float](repeating: 0, count: model.actions.keyClasses)
        for s in 0 ..< ks { let p = softmax(MLXArray(logits[s])).asArray(Float.self); for k in p.indices { expected[k] += p[k] } }
        for k in i.keys {
            let idx = model.actions.keys.firstIndex(of: k.id)! + 1
            #expect(abs(k.p - min(1, expected[idx])) < 1e-4, "\(k.id)")
        }
    }
}

/// The inside view of models with pretrained eyes: heatmaps over the patch grid (16:9 too), and the
/// re-run from the patch grid reproduces the step.
@Suite(.serialized) struct EyesInsightTests {
    func model(wide: Bool) -> PolicyModel {
        var a = tinyArchitecture()
        a.encoder = .dinov2Small; a.frameSize = 56; a.imageTokens = 4; a.pastActions = .off
        if wide { a.frameAspect = .wide }
        let m = PolicyModel(architecture: a, actions: .gameDefault)
        m.train(false)
        return m
    }

    @Test(arguments: [false, true])
    func heatmapsCoverThePatchGrid(wide: Bool) throws {
        MLXRandom.seed(21)
        let m = model(wide: wide), a = m.architecture
        let stepper = PolicyStepper(model: m, contextSteps: 3)
        let S = m.actions.slotCount
        var r: StepResult!
        for t in 0 ..< 3 {
            let frame = MLXRandom.randInt(low: 0, high: 256, [a.frameHeight, a.frameWidth, 3], key: MLXRandom.key(UInt64(40 + t))).asType(.uint8)
            r = stepper.step(frame: frame, text: nil, forced: (0 ..< S).map { _ in Int32(0) },
                             insight: t == 2 ? InsightRequest(heatmap: .decision, perAction: true, intents: true, occlusion: true, alsoEncoding: true) : nil)
        }
        let i = try #require(r.insight)
        #expect(i.grid == a.gridRows && i.columns == a.gridColumns)
        let n = a.gridRows * a.gridColumns
        #expect(i.heat?.count == n && i.encoding?.count == n && i.occlusion?.count == n)
        #expect((i.encoding ?? []).contains { $0 > 0 })
        #expect(i.actionHeats.allSatisfy { $0.values.count == n })
        let p = try #require(i.chosenProbability), q = try #require(i.rerunProbability)
        #expect(abs(p - q) < 1e-3 * max(1, p) + 1e-6, "rerun \(q) vs step \(p)")
    }
}

/// Plan models' inside view: intents and the decision map from the plan's first act step.
@Suite(.serialized) struct PlanInsightTests {
    @Test func plansHaveIntentsAndDecisionMaps() throws {
        MLXRandom.seed(31)
        var a = tinyArchitecture()
        a.frameSize = 64; a.hands = .plans; a.pastActions = .summary; a.stepRateHz = 20; a.lookRateHz = 10
        let m = PolicyModel(architecture: a, actions: .gameDefault)
        m.train(false)
        let stepper = PolicyStepper(model: m, contextSteps: 3)
        var r: StepResult!
        for t in 0 ..< 3 {
            let frame = MLXRandom.randInt(low: 0, high: 256, [64, 64, 3], key: MLXRandom.key(UInt64(60 + t))).asType(.uint8)
            r = stepper.step(frame: frame, text: nil, insight: t == 2 ? InsightRequest(heatmap: .decision, intents: true, memory: true) : nil)
        }
        let i = try #require(r.insight)
        #expect(i.heatKind == .decision && i.heat?.count == 16)
        #expect(!(i.keys.isEmpty && i.pointer.isEmpty))
        #expect(i.confidence >= 0 && i.confidence <= 1)
        #expect(i.memory.count > 0)
    }
}
