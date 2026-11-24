@testable import ATCore
@testable import ATModel
@testable import ATTraining
import Foundation
import MLX
import MLXRandom
import XCTest

/// RL Training with an extra camera view: the only clue to the right key is in the view.
final class RLViewsTests: XCTestCase {
    struct Setup {
        let root: URL, session: URL, modelURL: URL
        let arch: PolicyArchitecture
        let def: ModelDefinition
    }

    func setup(learningRate: Double = 3e-5) throws -> Setup {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("rl-views-\(UUID().uuidString)")
        var a = PolicyArchitecture()
        a.width = 128; a.layers = 2; a.heads = 2; a.kvHeads = 2; a.decoderHeads = 2; a.decoderLayers = 1
        a.frameSize = 32; a.stepRateHz = 10; a.memorySeconds = 1
        a.views = ViewsConfig(mode: .tokens, extras: [ExtraView(id: "rear", name: "Rear", size: 32)])
        var def = ModelDefinition(name: "rl-views", initialization: .blank, architecture: a, actions: .gameDefault, training: TrainingHyperparameters())
        def.usesInstructions = false
        var rl = ReinforcementSettings()
        rl.hyperparameters = .forNewModel
        rl.hyperparameters.learningRate = learningRate
        rl.hyperparameters.rewardHalfLifeSeconds = 0.1
        rl.hyperparameters.epochs = 4
        rl.hyperparameters.minibatchClips = 16
        rl.hyperparameters.saveEveryUpdates = 100
        def.reinforcement = rl
        let modelURL = root.appendingPathComponent("rl-views.atmodel")
        try ModelPackage.write(def, to: modelURL)
        return Setup(root: root, session: root.appendingPathComponent("session"), modelURL: modelURL, arch: a, def: def)
    }

    final class Run {
        let lock = NSCondition()
        var weights: URL?
        var updates: [RLUpdateStats] = []
        var failure: String?
        var trainer: RLTrainer!

        /// The app's Pixel2Play weights: blank models take their vision stem from it (a random stem
        /// sees nothing at all). Nil when they aren't downloaded.
        static var pretrainedRoot: URL? {
            let r = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Application Support/AgentTrainer/Pretrained")
            return FileManager.default.fileExists(atPath: r.appendingPathComponent("p2p-150M/checkpoint.ckpt").path) ? r : nil
        }

        init(_ s: Setup, realStem: Bool = false) {
            trainer = RLTrainer(request: RLSessionRequest(modelURL: s.modelURL, sessionDirectory: s.session,
                                                          pretrainedRoot: (realStem ? Self.pretrainedRoot : nil) ?? s.root.appendingPathComponent("none"),
                                                          memoryLimitGB: 8)) { [weak self] e in
                guard let self else { return }
                lock.lock()
                switch e {
                case .rlReady(let w, _): weights = w
                case .rlUpdate(let st): updates.append(st); weights = st.weights
                case .failed(let m): failure = m
                default: break
                }
                lock.broadcast(); lock.unlock()
            }
            let t = Thread { [trainer] in trainer!.run() }
            t.stackSize = 16 << 20
            t.start()
        }

        func wait(_ cond: () -> Bool) {
            lock.lock(); while !cond() && failure == nil { _ = lock.wait(until: Date().addingTimeInterval(120)) }; lock.unlock()
        }
    }

    /// A view picture: a white block on the left half (A is right) or the right half (D is right).
    static func viewPicture(left: Bool) -> Data {
        var px = [UInt8](repeating: 20, count: 32 * 32 * 3)
        for y in 0 ..< 32 { for x in 0 ..< 32 where (x < 16) == left { for c in 0 ..< 3 { px[(y * 32 + x) * 3 + c] = 230 } } }
        return Data(px)
    }

    /// Plays `count` episodes with the current weights; the view's white block shows which key is right.
    func play(_ s: Setup, _ run: Run, episodes count: Int, from first: Int, version: Int) throws -> (dirs: [URL], hits: Int, total: Int) {
        let space = s.def.actions
        let aClass = Int32(space.keys.firstIndex(of: "a")! + 1), dClass = Int32(space.keys.firstIndex(of: "d")! + 1)
        run.lock.lock(); let w = run.weights!; run.lock.unlock()
        let model = PolicyModel(architecture: s.arch, actions: space, reinforcement: true)
        try model.loadWeights(from: w)
        model.train(false)
        let stepper = PolicyStepper(model: model)
        let frame = MLXArray.zeros([32, 32, 3], dtype: .uint8), frameData = Data(count: 32 * 32 * 3)
        var dirs: [URL] = [], hits = 0, total = 0
        for e in 0 ..< count {
            stepper.reset()
            let dir = s.session.appendingPathComponent("ep-\(first + e)")
            let writer = try RLEpisodeWriter(directory: dir, frameSize: 32, slots: space.slotCount, inputCount: 0, viewSizes: ["rear": 32])
            var sum = 0.0
            for _ in 0 ..< 20 {
                let bright = Bool.random()
                let view = Self.viewPicture(left: bright)
                let r = stepper.step(frame: frame, text: nil, views: ["rear": MLXArray(view, [32, 32, 3], dtype: .uint8)])
                let keys = Set(r.classes.prefix(space.keySlots))
                let right = keys.contains(bright ? aClass : dClass), wrong = keys.contains(bright ? dClass : aClass)
                let reward: Float = (right ? 1 : 0) - (wrong ? 1 : 0)
                writer.append(frame: frameData, classes: r.classes, values: [], present: [], views: ["rear": view])
                writer.reward(reward)
                sum += Double(reward)
                hits += right && !wrong ? 1 : 0; total += 1
            }
            try writer.finish(RLEpisodeMeta(index: first + e, environmentEpisode: first + e, steps: 20, reward: sum, endReason: .timeout, terminal: false,
                                            seconds: 2, timeLimit: 2, frameSize: 32, slots: space.slotCount, inputSlots: [], stepRateHz: 10,
                                            usedActionHistory: true, policyVersion: version))
            dirs.append(dir)
        }
        return (dirs, hits, total)
    }

    /// Quick: episodes with a view round-trip, and one PPO update trains the view's parts.
    func testUpdateTrainsTheView() throws {
        MLXRandom.seed(2)
        let s = try setup(learningRate: 1e-4)
        defer { try? FileManager.default.removeItem(at: s.root) }
        let run = Run(s)
        run.wait { run.weights != nil }
        XCTAssertNil(run.failure)
        let (dirs, _, _) = try play(s, run, episodes: 8, from: 1, version: 0)
        let ep = try RLEpisode(directory: dirs[0])
        XCTAssertEqual(ep.meta.viewSizes, ["rear": 32])
        XCTAssertEqual(ep.viewFrames["rear"]?.count, 20 * 32 * 32 * 3)
        XCTAssertEqual(ep.viewPresent["rear"]?.allSatisfy { $0 }, true)
        run.trainer.enqueue(RLUpdateRequest(episodes: dirs))
        run.wait { !run.updates.isEmpty }
        XCTAssertNil(run.failure)
        run.lock.lock(); let w = run.weights!; run.lock.unlock()
        let model = PolicyModel(architecture: s.arch, actions: s.def.actions, reinforcement: true)
        try model.loadWeights(from: w)
        XCTAssertGreaterThan(model.viewStrength["rear"] ?? 0, 0, "the view's output layer should start to learn")
        run.trainer.stop()
    }

    /// Slow (minutes): set AT_RL_LEARNING_TEST=1. The policy learns to read the camera view.
    func testLearnsFromTheView() throws {
        try XCTSkipUnless(ProcessInfo.processInfo.environment["AT_RL_LEARNING_TEST"] != nil, "set AT_RL_LEARNING_TEST=1 to run the PPO learning test")
        try XCTSkipIf(Run.pretrainedRoot == nil, "needs the Pixel2Play weights (vision stem)")
        MLXRandom.seed(1)
        let s = try setup()
        defer { try? FileManager.default.removeItem(at: s.root) }
        let run = Run(s, realStem: true)
        run.wait { run.weights != nil }
        var rates: [Double] = []
        var next = 1
        for u in 0 ..< 25 {
            let (dirs, hits, total) = try play(s, run, episodes: 32, from: next, version: u)
            next += 32
            rates.append(Double(hits) / Double(total))
            let before = run.updates.count
            run.trainer.enqueue(RLUpdateRequest(episodes: dirs))
            run.wait { run.updates.count > before }
            XCTAssertNil(run.failure)
            if run.failure != nil { break }
        }
        run.trainer.stop()
        print("right-key rate per update:", rates.map { String(format: "%.2f", $0) }.joined(separator: " "))
        XCTAssertGreaterThan(rates.suffix(3).reduce(0, +) / 3, rates.prefix(3).reduce(0, +) / 3 + 0.3, "the policy should learn to read the view")
    }
}
