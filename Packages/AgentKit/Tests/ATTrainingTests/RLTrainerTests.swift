@testable import ATCore
@testable import ATModel
@testable import ATTraining
import Foundation
import MLX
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

    /// Slow (minutes): set AT_RL_LEARNING_TEST=1 to run it.
    func testLearnsToReadAnInput() throws {
        try XCTSkipUnless(ProcessInfo.processInfo.environment["AT_RL_LEARNING_TEST"] != nil, "set AT_RL_LEARNING_TEST=1 to run the PPO learning test")
        MLXRandom.seed(1)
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
        rl.hyperparameters.epochs = 4
        rl.hyperparameters.minibatchClips = 16
        rl.hyperparameters.saveEveryUpdates = 100
        def.reinforcement = rl
        let modelURL = root.appendingPathComponent("rl-test.atmodel")
        try ModelPackage.write(def, to: modelURL)
        let session = root.appendingPathComponent("session")

        let lock = NSCondition()
        var weights: URL?
        var updates: [RLUpdateStats] = []
        var failure: String?
        let trainer = RLTrainer(request: RLSessionRequest(modelURL: modelURL, sessionDirectory: session, pretrainedRoot: root.appendingPathComponent("none"),
                                                          memoryLimitGB: 8)) { e in
            lock.lock()
            switch e {
            case .rlReady(let w, _): weights = w
            case .rlUpdate(let s): updates.append(s); weights = s.weights
            case .failed(let m): failure = m
            default: break
            }
            lock.broadcast(); lock.unlock()
        }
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
        for u in 0 ..< 20 {
            lock.lock(); let w = weights!; lock.unlock()
            let model = PolicyModel(architecture: a, actions: space, reinforcement: true)
            try model.loadWeights(from: w)
            model.train(false)
            let stepper = PolicyStepper(model: model)
            stepper.computesValue = true // as in a game: PPO learns from the playing policy's own numbers
            var dirs: [URL] = [], hits = 0, total = 0
            for _ in 0 ..< 32 {
                episodeIndex += 1
                stepper.reset()
                let dir = session.appendingPathComponent("ep-\(episodeIndex)")
                let writer = try RLEpisodeWriter(directory: dir, frameSize: 32, slots: space.slotCount, inputCount: 1)
                var sum = 0.0
                for _ in 0 ..< 20 {
                    let v: Float = Bool.random() ? 1 : -1
                    let r = stepper.step(frame: frame, text: nil, observation: ObservationInputs(values: MLXArray([v]), slots: MLXArray([Int32(0)]), present: MLXArray([true])))
                    let keys = Set(r.classes.prefix(space.keySlots))
                    let right = keys.contains(v > 0 ? aClass : dClass), wrong = keys.contains(v > 0 ? dClass : aClass)
                    let reward: Float = (right ? 1 : 0) - (wrong ? 1 : 0)
                    writer.append(frame: frameData, classes: r.classes, values: [v], present: [true], logProb: r.logProb, value: r.value)
                    writer.reward(reward)
                    sum += Double(reward)
                    hits += right && !wrong ? 1 : 0; total += 1
                }
                try writer.finish(RLEpisodeMeta(index: episodeIndex, environmentEpisode: episodeIndex, steps: 20, reward: sum, endReason: .timeout, terminal: false,
                                                seconds: 2, timeLimit: 2, frameSize: 32, slots: space.slotCount, inputSlots: [0], stepRateHz: 10,
                                                usedActionHistory: true, policyVersion: u))
                dirs.append(dir)
            }
            _ = (hits, total)
            let before = updates.count
            trainer.enqueue(RLUpdateRequest(episodes: dirs))
            wait { updates.count > before }
            XCTAssertNil(failure)
            if failure != nil { break }
        }
        // The trained policy presses A for a positive input and not for a negative one. Measured on
        // sampled actions: with sorted-set decoding A can come after another (free) key, so the
        // first slot's probability alone doesn't say whether A is pressed.
        var pA: [Float: Float] = [:]
        do {
            lock.lock(); let w = weights!; lock.unlock()
            let model = PolicyModel(architecture: a, actions: space, reinforcement: true)
            try model.loadWeights(from: w)
            model.train(false)
            for v: Float in [1, -1] {
                let st = PolicyStepper(model: model)
                var pressed = 0
                let n = 200
                for _ in 0 ..< n {
                    st.reset()
                    let r = st.step(frame: frame, text: nil, observation: ObservationInputs(values: MLXArray([v]), slots: MLXArray([Int32(0)]), present: MLXArray([true])))
                    if r.classes.prefix(space.keySlots).contains(aClass) { pressed += 1 }
                }
                pA[v] = Float(pressed) / Float(n)
            }
        }
        trainer.stop()
        let rewards = updates.map(\.meanReward)
        print("reward per update:", rewards.map { String(format: "%.1f", $0) }.joined(separator: " "), "· P(A) for +1:", pA[1] ?? -1, "for -1:", pA[-1] ?? -1)
        XCTAssertGreaterThan(pA[1] ?? 0, 0.5, "the policy should press A when the input is positive")
        XCTAssertLessThan(pA[-1] ?? 1, 0.05, "and not when it's negative")
        XCTAssertGreaterThan(rewards.suffix(3).reduce(0, +) / 3, rewards.prefix(3).reduce(0, +) / 3 + 4)
        // checkpoints and settings were kept
        XCTAssertEqual(try ModelPackage.read(modelURL).reinforcement?.updates, updates.count)
    }
}
