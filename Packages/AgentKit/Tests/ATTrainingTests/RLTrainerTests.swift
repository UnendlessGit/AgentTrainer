@testable import ATCore
@testable import ATModel
@testable import ATTraining
import Foundation
import MLX
import MLXNN
import MLXRandom
import XCTest

/// PPO end to end without a game: a task only solvable by reading an input.
final class RLTrainerTests: XCTestCase {
    func testGAE() {
        // terminal: the last step has no future
        let g = RLTrainer.gae(rewards: [0, 0, 1], values: [0, 0, 0], terminal: true, gamma: 0.5, lambda: 1)
        XCTAssertEqual(g.ret, [0.25, 0.5, 1])
        // cut off: the last value stands in for the future
        let h = RLTrainer.gae(rewards: [0, 0], values: [0, 2], terminal: false, gamma: 0.5, lambda: 1)
        XCTAssertEqual(h.ret, [0.5, 1])
    }

    func testBestRewardScorePenalisesLuckyBatches() {
        // same mean, but one batch is a single lucky outlier among poor episodes
        let steady = RLTrainer.rewardScore([2, 2, 2, 2])
        let lucky = RLTrainer.rewardScore([0, 0, 0, 8])
        XCTAssertEqual(steady, 2, accuracy: 1e-9)
        XCTAssertLessThan(lucky, steady)
        XCTAssertEqual(RLTrainer.rewardScore([3]), 3)
    }

    func testEpisodeConstraintsRoundTrip() throws {
        var meta = RLEpisodeMeta(index: 1, environmentEpisode: 1, steps: 2, reward: 0, endReason: .timeout, terminal: false, seconds: 1,
                                 timeLimit: nil, frameSize: 32, slots: 8, inputSlots: [], stepRateHz: 10, usedActionHistory: true, policyVersion: 0)
        meta.constraints = ActionConstraints(keys: [true, false, true], mouseMoves: false)
        let back = try JSONDecoder().decode(RLEpisodeMeta.self, from: JSONEncoder().encode(meta))
        XCTAssertEqual(back.constraints, meta.constraints)
        // and files written before constraints existed still read
        var old = try JSONSerialization.jsonObject(with: JSONEncoder().encode(meta)) as! [String: Any]
        old["constraints"] = nil
        XCTAssertNil(try JSONDecoder().decode(RLEpisodeMeta.self, from: JSONSerialization.data(withJSONObject: old)).constraints)
    }

    func testClipsTrainEveryStepOnceWithFullMemory() {
        // memory of 10 decisions (9 of context), 8 trained per clip
        let dir = FileManager.default.temporaryDirectory
        let t = RLTrainer(request: RLSessionRequest(modelURL: dir, sessionDirectory: dir, pretrainedRoot: dir, memoryLimitGB: 4), emit: { _ in })
        t.setClipsForTesting(context: 9, span: 8)
        let counts = t.trainedStepCounts(episodeSteps: [50, 7, 17, 18])
        XCTAssertEqual(counts[0], Array(repeating: 1, count: 50))
        XCTAssertEqual(counts[1], Array(repeating: 1, count: 7))
        XCTAssertEqual(counts[2], Array(repeating: 1, count: 17))
        XCTAssertEqual(counts[3], Array(repeating: 1, count: 18))
        // every trained decision sees as much of the past as it had while playing (attention
        // reaches at most 9 back in both)
        for c in t.clipsFor(steps: [50]) {
            for (i, trained) in c.train.enumerated() where trained {
                XCTAssertEqual(min(i, 9), min(c.start + i, 9), "step \(c.start + i) trained with \(i) decisions of context")
            }
        }
    }

    func testBootstrapAndCreditHorizon() {
        // cut off with a known future: the bootstrap value stands in for it
        let g = RLTrainer.gae(rewards: [0, 0], values: [0, 2], terminal: false, bootstrap: 4, gamma: 0.5, lambda: 1)
        XCTAssertEqual(g.ret, [1, 2])
        var hp = RLHyperparameters()
        XCTAssertEqual(hp.lambda(rate: 30), pow(0.5, 1.0 / 30), accuracy: 1e-12) // 1 s half-life
        hp.creditHalfLifeSeconds = nil; hp.gaeLambda = 0.9
        XCTAssertEqual(hp.lambda(rate: 30), 0.9)
    }

    func testOldLambdaSettingsMigrate() throws {
        func decode(_ lambda: Double) throws -> RLHyperparameters {
            try JSONDecoder().decode(RLHyperparameters.self, from: JSONSerialization.data(withJSONObject: ["gaeLambda": lambda]))
        }
        XCTAssertEqual(try decode(0.95).creditHalfLifeSeconds, 1.0) // the old default → the new default
        XCTAssertNil(try decode(0.9).creditHalfLifeSeconds)          // a chosen λ stays
        let round = try JSONDecoder().decode(RLHyperparameters.self, from: JSONEncoder().encode(RLHyperparameters()))
        XCTAssertEqual(round.creditHalfLifeSeconds, 1.0)
    }

    /// One seeded PPO learning run (see `testLearnsToReadAnInput`), with the trainer's pieces
    /// switchable back to their earlier behaviour for controlled comparisons.
    struct LearnConfig {
        var name = "new"
        var seed: UInt64 = 1
        var epochs = 4
        var updates = 20
        var ablation = RLTrainer.Ablation()
        /// Per-decision λ instead of the credit horizon in seconds (the earlier setting: 0.95).
        var lambda: Double?
        var stratifiedStem = true
        /// Store the playing policy's log-probabilities and values with each decision.
        var storeStats = true
        /// PPO (nil) or good moves.
        var method: RLMethod?
        /// Updates whose play comes from a random behaviour policy (A or D 20% each) instead of the
        /// model: good moves learns from rewarded play it didn't produce (recordings, other runs).
        var behaviourUpdates = 0

        /// "new" or "old" (everything as before the second round of fixes), then factors switched to
        /// old ("-x") or new ("+x"): clips, stats, lambda, norm, compile, stem.
        init(spec: String, seed: UInt64, epochs: Int) {
            name = spec; self.seed = seed; self.epochs = epochs
            var tokens = spec.split(whereSeparator: { $0 == "-" || $0 == "+" }).map(String.init)
            let signs = spec.filter { $0 == "-" || $0 == "+" }.map { $0 == "-" }
            let base = tokens.removeFirst()
            let all = ["clips", "stats", "lambda", "norm", "compile", "stem"]
            var old = Set(base == "old" ? all : [])
            for (t, toOld) in zip(tokens, signs) { if toOld { old.insert(t) } else { old.remove(t) } }
            ablation.halfMemoryClips = old.contains("clips")
            ablation.recomputeStats = old.contains("stats")
            storeStats = !old.contains("stats")
            lambda = old.contains("lambda") ? 0.95 : nil
            ablation.perOptimizerClip = old.contains("norm")
            ablation.noCompile = old.contains("compile")
            stratifiedStem = !old.contains("stem")
        }
        init() {}
    }

    struct LearnResult {
        var rewards: [Double] = []
        var steps: [Int] = []
        var stats: [RLUpdateStats] = []
        var pressA: [Float: Float] = [:], pressD: [Float: Float] = [:]
        var line: String {
            func f(_ x: [Double]) -> String { x.map { String(format: "%.1f", $0) }.joined(separator: " ") }
            let last = rewards.suffix(5).reduce(0, +) / Double(max(1, min(5, rewards.count)))
            let clip = stats.map(\.clipFraction).reduce(0, +) / Double(max(1, stats.count))
            let kl = stats.map(\.kl).reduce(0, +) / Double(max(1, stats.count))
            return String(format: "last5 %.1f | P(A|+) %.2f P(D|-) %.2f P(A|-) %.2f P(D|+) %.2f | grad steps %d | clip %.2f kl %.3f | ",
                          last, pressA[1] ?? -1, pressD[-1] ?? -1, pressA[-1] ?? -1, pressD[1] ?? -1, steps.reduce(0, +), clip, kl) + f(rewards)
        }
    }

    func runLearning(_ cfg: LearnConfig) throws -> LearnResult {
        MLXRandom.seed(cfg.seed)
        PolicyModel.stratifiedStemSampling = cfg.stratifiedStem
        defer { PolicyModel.stratifiedStemSampling = true }
        var inputs = SplitMix(cfg.seed &* 0x9E37_79B9 &+ 17)
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("rl-learn-\(UUID().uuidString)")
        defer { try? fm.removeItem(at: root) }
        var a = PolicyArchitecture()
        a.width = 128; a.layers = 2; a.heads = 2; a.kvHeads = 2; a.decoderHeads = 2; a.decoderLayers = 1
        a.frameSize = 32; a.stepRateHz = 10; a.memorySeconds = 1
        var def = ModelDefinition(name: "rl-test", initialization: .blank, architecture: a, actions: .gameDefault, training: TrainingHyperparameters())
        def.usesInstructions = false
        var rl = ReinforcementSettings()
        rl.hyperparameters = .forNewModel
        rl.hyperparameters.learningRate = 3e-5
        // each step's reward is about that step only: a short horizon (a game would use seconds)
        rl.hyperparameters.rewardHalfLifeSeconds = 0.1
        rl.hyperparameters.epochs = cfg.epochs
        rl.hyperparameters.minibatchClips = 16
        rl.hyperparameters.saveEveryUpdates = 100
        if let l = cfg.lambda { rl.hyperparameters.creditHalfLifeSeconds = nil; rl.hyperparameters.gaeLambda = l }
        rl.hyperparameters.method = cfg.method
        // good moves relearns everything it remembers each update: keep the last ~3 updates' play
        rl.hyperparameters.episodeMemoryMinutes = 3
        def.reinforcement = rl
        let modelURL = root.appendingPathComponent("rl-test.atmodel")
        try ModelPackage.write(def, to: modelURL)
        // laid out like the app's sessions (<model>-<time>/episodes/…), so good moves finds earlier episodes
        let session = root.appendingPathComponent("rltest-1")

        let lock = NSCondition()
        var weights: URL?
        var result = LearnResult()
        var failure: String?
        let trainer = RLTrainer(request: RLSessionRequest(modelURL: modelURL, sessionDirectory: session, pretrainedRoot: root.appendingPathComponent("none"),
                                                          memoryLimitGB: 8)) { e in
            lock.lock()
            switch e {
            case .rlReady(let w, _): weights = w
            case .rlUpdate(let s): result.stats.append(s); weights = s.weights
            case .failed(let m): failure = m
            default: break
            }
            lock.broadcast(); lock.unlock()
        }
        trainer.ablation = cfg.ablation
        trainer.ablation.shuffleSeed = cfg.seed
        let thread = Thread { trainer.run() }
        thread.stackSize = 16 << 20
        thread.start()
        func wait(_ cond: () -> Bool) {
            lock.lock(); while !cond() && failure == nil { _ = lock.wait(until: Date().addingTimeInterval(60)) }; lock.unlock()
        }
        wait { weights != nil }
        XCTAssertNil(failure)

        let space = def.actions
        let aClass = Int32(space.keys.firstIndex(of: "a")! + 1), dClass = Int32(space.keys.firstIndex(of: "d")! + 1)
        let frame = MLXArray.zeros([32, 32, 3], dtype: .uint8)
        let frameData = Data(count: 32 * 32 * 3)
        var episodeIndex = 0
        for u in 0 ..< cfg.updates {
            lock.lock(); let w = weights!; lock.unlock()
            let model = PolicyModel(architecture: a, actions: space, reinforcement: true)
            try model.loadWeights(from: w)
            model.train(false)
            let stepper = PolicyStepper(model: model)
            stepper.computesValue = cfg.storeStats // as in a game: PPO learns from the playing policy's own numbers
            stepper.quality = cfg.method == .goodMoves ? 1 : nil
            var dirs: [URL] = []
            for _ in 0 ..< 32 {
                episodeIndex += 1
                stepper.reset()
                let dir = session.appendingPathComponent("episodes").appendingPathComponent("ep-\(episodeIndex)")
                let writer = try RLEpisodeWriter(directory: dir, frameSize: 32, slots: space.slotCount, inputCount: 1)
                var sum = 0.0
                for _ in 0 ..< 20 {
                    let v: Float = inputs.next() & 1 == 0 ? 1 : -1
                    let r = stepper.step(frame: frame, text: nil, observation: ObservationInputs(values: MLXArray([v]), slots: MLXArray([Int32(0)]), present: MLXArray([true])))
                    var classes = r.classes, logProb = r.logProb, value = r.value
                    if u < cfg.behaviourUpdates {
                        var act = TimestepAction()
                        let roll = inputs.next() % 10
                        if roll < 2 { act.keys = ["a"] } else if roll < 4 { act.keys = ["d"] }
                        classes = space.encode(act); logProb = nil; value = nil
                    }
                    let keys = Set(classes.prefix(space.keySlots))
                    let right = keys.contains(v > 0 ? aClass : dClass), wrong = keys.contains(v > 0 ? dClass : aClass)
                    let reward: Float = (right ? 1 : 0) - (wrong ? 1 : 0)
                    writer.append(frame: frameData, classes: classes, values: [v], present: [true],
                                  logProb: cfg.storeStats ? logProb : nil, value: cfg.storeStats ? value : nil)
                    writer.reward(reward)
                    sum += Double(reward)
                }
                try writer.finish(RLEpisodeMeta(index: episodeIndex, environmentEpisode: episodeIndex, steps: 20, reward: sum, endReason: .timeout, terminal: false,
                                                seconds: 2, timeLimit: 2, frameSize: 32, slots: space.slotCount, inputSlots: [0], stepRateHz: 10,
                                                usedActionHistory: true, policyVersion: u))
                dirs.append(dir)
            }
            let before = result.stats.count
            trainer.enqueue(RLUpdateRequest(episodes: dirs))
            wait { result.stats.count > before }
            result.steps.append(trainer.lastUpdateSteps)
            XCTAssertNil(failure)
            if failure != nil { break }
        }
        // What the trained policy does, measured on sampled actions (with sorted-set decoding A can
        // come after another, free key, so one slot's probability doesn't say whether it's pressed).
        do {
            lock.lock(); let w = weights!; lock.unlock()
            let model = PolicyModel(architecture: a, actions: space, reinforcement: true)
            try model.loadWeights(from: w)
            model.train(false)
            for v: Float in [1, -1] {
                let st = PolicyStepper(model: model)
                st.quality = cfg.method == .goodMoves ? 1 : nil
                var pa = 0, pd = 0
                let n = 200
                for _ in 0 ..< n {
                    st.reset()
                    let r = st.step(frame: frame, text: nil, observation: ObservationInputs(values: MLXArray([v]), slots: MLXArray([Int32(0)]), present: MLXArray([true])))
                    let keys = r.classes.prefix(space.keySlots)
                    if keys.contains(aClass) { pa += 1 }
                    if keys.contains(dClass) { pd += 1 }
                }
                result.pressA[v] = Float(pa) / Float(n); result.pressD[v] = Float(pd) / Float(n)
            }
            // Good moves: what the policy does for each label (it should press the right key when
            // asked for good moves, and the wrong one when asked for bad ones).
            if cfg.method == .goodMoves {
                for q: Int32 in [0, 1, 2] {
                    var line = "label \(q):"
                    for v: Float in [1, -1] {
                        let st = PolicyStepper(model: model)
                        st.quality = q
                        var pa = 0, pd = 0
                        for _ in 0 ..< 100 {
                            st.reset()
                            let r = st.step(frame: frame, text: nil, observation: ObservationInputs(values: MLXArray([v]), slots: MLXArray([Int32(0)]), present: MLXArray([true])))
                            let keys = r.classes.prefix(space.keySlots)
                            if keys.contains(aClass) { pa += 1 }
                            if keys.contains(dClass) { pd += 1 }
                        }
                        line += String(format: " input %+.0f: A %.2f D %.2f", v, Float(pa) / 100, Float(pd) / 100)
                    }
                    print("Good-moves", line)
                }
            }
        }
        trainer.stop()
        thread.cancel()
        while !thread.isFinished { Thread.sleep(forTimeInterval: 0.05) }
        result.rewards = result.stats.map(\.meanReward)
        XCTAssertEqual(try ModelPackage.read(modelURL).reinforcement?.updates, result.stats.count)
        return result
    }

    /// Slow (minutes): set AT_RL_LEARNING_TEST=1 to run it.
    func testLearnsToReadAnInput() throws {
        try XCTSkipUnless(ProcessInfo.processInfo.environment["AT_RL_LEARNING_TEST"] != nil, "set AT_RL_LEARNING_TEST=1 to run the PPO learning test")
        let r = try runLearning(LearnConfig())
        print("PPO learning:", r.line)
        XCTAssertGreaterThan(r.pressA[1] ?? 0, 0.5, "the policy should press A when the input is positive")
        XCTAssertLessThan(r.pressA[-1] ?? 1, 0.05, "and not when it's negative")
        XCTAssertGreaterThan(r.rewards.suffix(3).reduce(0, +) / 3, r.rewards.prefix(3).reduce(0, +) / 3 + 4)
    }

    /// Good moves on the same task (slow; AT_RL_LEARNING_TEST=1): labels from the value head's
    /// advantages, every earlier episode reused, "good" asked for when playing. Like RL Training in
    /// the app it starts from play that already holds right and wrong presses (two updates of a
    /// random behaviour policy, as a model trained on recordings would give): good moves re-weights
    /// what it has seen and can't discover a key that's never pressed (from a blank model D never
    /// is, and A only 2% of the time; that is PPO's job).
    func testGoodMovesLearnsToReadAnInput() throws {
        try XCTSkipUnless(ProcessInfo.processInfo.environment["AT_RL_LEARNING_TEST"] != nil, "set AT_RL_LEARNING_TEST=1 to run the good-moves learning test")
        var cfg = LearnConfig()
        cfg.method = .goodMoves
        cfg.behaviourUpdates = 2
        if let u = ProcessInfo.processInfo.environment["AT_RL_UPDATES"].flatMap(Int.init) { cfg.updates = u }
        let r = try runLearning(cfg)
        print("Good-moves learning:", r.line)
        XCTAssertGreaterThan(r.pressA[1] ?? 0, 0.5, "the policy should press A when the input is positive")
        XCTAssertLessThan(r.pressA[-1] ?? 1, 0.1, "and not when it's negative")
    }

    func testGoodMovesLabels() {
        // the best 30% by advantage are good (1), the rest bad (2)
        let adv: [[Float]] = [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]
        let l = RLTrainer.goodMovesLabels(adv, goodShare: 0.3)
        XCTAssertEqual(l[0], [2, 2, 2, 2, 2])
        XCTAssertEqual(l[1], [2, 2, 1, 1, 1])
        XCTAssertEqual(RLTrainer.goodMovesLabels([[]], goodShare: 0.3), [[]])
    }

    /// The label starts at zero: asking for good moves changes nothing until training teaches it,
    /// and "unknown" (0) never adds anything.
    func testGoodMovesLabelStartsNeutral() {
        MLXRandom.seed(3)
        var a = PolicyArchitecture()
        a.width = 64; a.layers = 1; a.heads = 2; a.kvHeads = 2; a.decoderHeads = 2; a.decoderLayers = 1; a.frameSize = 32
        let m = PolicyModel(architecture: a, actions: .gameDefault, reinforcement: true)
        m.train(false)
        let frame = MLXRandom.randInt(low: 0, high: 256, [32, 32, 3]).asType(.uint8)
        let S = m.actions.slotCount, forced = (0 ..< S).map { _ in Int32(0) }
        let plain = PolicyStepper(model: m), asked = PolicyStepper(model: m)
        asked.quality = 1
        let p = plain.step(frame: frame, text: nil, forced: forced, returnLogits: true).logits!, q = asked.step(frame: frame, text: nil, forced: forced, returnLogits: true).logits!
        XCTAssertEqual(p, q)
        // a trained label row moves the output; row 0 stays out of it
        m.update(parameters: ModuleParameters.unflattened(["rl_quality.weight": MLXRandom.normal([3, 64])]))
        let o = ObservationInputs(values: MLXArray.zeros([1, 1, 1]), slots: MLXArray.zeros([1, 1, 1], dtype: .int32), present: MLXArray.zeros([1, 1, 1], dtype: .bool),
                                  quality: MLXArray([Int32(0)], [1, 1]))
        XCTAssertEqual(abs(m.observationExtra(o)!).max().item(Float.self), 0)
        var o1 = o; o1.quality = MLXArray([Int32(1)], [1, 1])
        XCTAssertGreaterThan(abs(m.observationExtra(o1)!).max().item(Float.self), 0)
    }

    /// Controlled comparisons (each run several minutes): AT_RL_EXPERIMENT="new:1,old:1,new-clips:2:6"
    /// = configuration (see `LearnConfig(spec:)`), seed, optional epochs.
    func testLearningExperiments() throws {
        guard let spec = ProcessInfo.processInfo.environment["AT_RL_EXPERIMENT"] else { throw XCTSkip("set AT_RL_EXPERIMENT to run learning experiments") }
        for token in spec.split(separator: ",") {
            let p = token.split(separator: ":").map(String.init)
            let cfg = LearnConfig(spec: p[0], seed: UInt64(p.count > 1 ? p[1] : "1") ?? 1, epochs: p.count > 2 ? Int(p[2]) ?? 4 : 4)
            let t0 = Date()
            let r = try runLearning(cfg)
            print(String(format: "EXPERIMENT %@ seed %llu epochs %d (%.0f s): ", cfg.name, cfg.seed, cfg.epochs, Date().timeIntervalSince(t0)) + r.line)
            fflush(stdout)
        }
    }
}
