@testable import ATCore
@testable import ATModel
@testable import ATTraining
import Foundation
import MLX
import MLXNN
import XCTest

/// One RL update on a copy of a real model with synthetic episodes shaped like its game
/// (AT_RL_REPRO=<path to .atmodel>; the model itself is not touched).
final class RLReproTests: XCTestCase {
    func testOneUpdateOnACopy() throws {
        guard let src = ProcessInfo.processInfo.environment["AT_RL_REPRO"] else { throw XCTSkip("set AT_RL_REPRO") }
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("rl-repro-\(UUID().uuidString)")
        defer { try? fm.removeItem(at: root) }
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        let modelURL = root.appendingPathComponent("m.atmodel")
        try fm.copyItem(at: URL(fileURLWithPath: src), to: modelURL)
        let def = try ModelPackage.read(modelURL)
        let space = def.actions, a = def.architecture
        let inputs = def.reinforcement?.inputNames.count ?? 0
        let limit = Double(ProcessInfo.processInfo.environment["AT_RL_REPRO_GB"] ?? "24") ?? 24
        let session = root.appendingPathComponent("session")
        let lock = NSCondition()
        var ready = false, done = false, failure: String?, logs: [String] = []
        let trainer = RLTrainer(request: RLSessionRequest(modelURL: modelURL, sessionDirectory: session, pretrainedRoot: root, memoryLimitGB: limit)) { e in
            lock.lock()
            switch e {
            case .rlReady: ready = true
            case .rlUpdate(let s): done = true; print("UPDATE ok: kl \(s.kl) clip \(s.clipFraction) epochs \(s.epochs) \(s.seconds) s")
            case .failed(let m): failure = m
            case .log(let l): logs.append(l)
            default: break
            }
            lock.broadcast(); lock.unlock()
        }
        let thread = Thread { trainer.run() }
        thread.stackSize = 16 << 20
        thread.start()
        func wait(_ c: () -> Bool) { lock.lock(); while !c() && failure == nil { _ = lock.wait(until: Date().addingTimeInterval(30)) }; lock.unlock() }
        wait { ready }
        let n = Int(ProcessInfo.processInfo.environment["AT_RL_REPRO_EPISODES"] ?? "15") ?? 15, steps = 144
        let fb = a.frameSize * a.frameSize * 3
        var dirs: [URL] = []
        let ks = space.keySlots
        for e in 0 ..< n {
            let dir = session.appendingPathComponent("ep-\(e)")
            let w = try RLEpisodeWriter(directory: dir, frameSize: a.frameSize, slots: space.slotCount, inputCount: inputs)
            for _ in 0 ..< steps {
                var c = [Int32](repeating: 0, count: space.slotCount)
                let keys = Array(Set((0 ..< Int.random(in: 0 ... 2)).map { _ in Int32.random(in: 1 ..< Int32(space.keyClasses)) })).sorted()
                for (i, k) in keys.enumerated() where i < ks { c[i] = k }
                c[ks + space.pointerSlots] = Int32(space.zeroXClass); c[ks + space.pointerSlots + 1] = Int32(space.zeroYClass)
                w.append(frame: Data((0 ..< fb).map { _ in UInt8.random(in: 0 ... 255) }), classes: c,
                         values: (0 ..< inputs).map { _ in Float.random(in: -1 ... 1) }, present: Array(repeating: true, count: inputs),
                         logProb: -3, value: 0)
                w.reward(Float.random(in: -0.1 ... 0.3))
            }
            var meta = RLEpisodeMeta(index: e + 1, environmentEpisode: e + 1, steps: steps, reward: 2, endReason: .failure, terminal: true, seconds: 4.8,
                                     timeLimit: nil, frameSize: a.frameSize, slots: space.slotCount, inputSlots: (0 ..< inputs).map(Int32.init),
                                     stepRateHz: a.stepRateHz, usedActionHistory: true, policyVersion: def.reinforcement?.updates ?? 0)
            meta.constraints = ActionConstraints(space: space)
            try w.finish(meta)
            dirs.append(dir)
        }
        MLX.GPU.resetPeakMemory()
        trainer.enqueue(RLUpdateRequest(episodes: dirs))
        wait { done }
        print(String(format: "peak GPU memory %.1f GB", Double(MLX.GPU.peakMemory) / 1e9))
        if let failure { print("FAILED: \(failure)") }
        print(logs.joined(separator: "\n"))
        trainer.stop()
        XCTAssertNil(failure)
    }

    /// The log-probabilities stored while playing (bf16 runtime copy, streaming) against what the
    /// trainer computes for the same steps (bf16 compute copy, whole clip, training mode).
    func testStoredLogProbsMatchTheTrainer() throws {
        guard let src = ProcessInfo.processInfo.environment["AT_RL_REPRO"] else { throw XCTSkip("set AT_RL_REPRO") }
        let url = URL(fileURLWithPath: src)
        let def = try ModelPackage.read(url)
        let space = def.actions, a = def.architecture
        let ck = url.appendingPathComponent(ModelPackage.checkpoints).appendingPathComponent(ModelPackage.checkpointNames(url).filter { $0.hasPrefix("step-") }.last!)
            .appendingPathComponent(ModelPackage.weights)
        let master = PolicyModel(architecture: a, actions: space, reinforcement: true)
        try master.loadWeights(from: ck)
        // the runtime's copy (ReinforceController): bf16, eval mode
        let play = PolicyModel(architecture: a, actions: space, reinforcement: true)
        try play.loadWeights(from: ck); play.train(false); play.convert(to: .bfloat16)
        // the trainer's compute copy: bf16 except embeddings / RL parts, no dropout, training mode
        var ca = a; ca.dropout = 0; ca.stochasticDepth = 0
        let compute = PolicyModel(architecture: ca, actions: space, reinforcement: true)
        compute.update(parameters: ModuleParameters.unflattened(master.parameters().flattened().map { ($0.0, $0.1.asType(PolicyModel.keepsFP32($0.0) ? .float32 : .bfloat16)) }))
        compute.setTraining(); compute.freezeBatchNormStatistics(); compute.recordsDebug = false
        compute.visionGradientFrames = 32
        let T = 300, K = def.reinforcement?.inputNames.count ?? 0, S = a.frameSize
        let limits = ActionConstraints(space: space)
        let stepper = PolicyStepper(model: play)
        stepper.constraints = limits; stepper.computesValue = true
        // a smoothly changing picture and inputs, like a game
        var frames: [MLXArray] = [], obs: [[Float]] = [], classes: [Int32] = [], logps: [Float] = []
        let base = MLXRandom.randInt(low: 0, high: 256, [S, S, 3]).asType(.float32)
        for t in 0 ..< T {
            let f = clip(base + Float(t % 60) * 2, min: 0, max: 255).asType(.uint8)
            let v = (0 ..< K).map { Float(sin(Double(t) / 20 + Double($0))) }
            let r = stepper.step(frame: f, text: nil, observation: ObservationInputs(values: MLXArray(v), slots: MLXArray((0 ..< K).map(Int32.init)), present: MLXArray(Array(repeating: true, count: K))))
            frames.append(f); obs.append(v); classes += r.classes; logps.append(r.logProb!)
        }
        let o = ObservationInputs(values: MLXArray(obs.flatMap { $0 }, [1, T, K]), slots: broadcast(MLXArray((0 ..< K).map(Int32.init)).reshaped(1, 1, K), to: [1, T, K]),
                                  present: MLXArray.ones([1, T, K], dtype: .bool))
        let (logits, _) = compute.forwardWithValues(frames: stacked(frames).reshaped(1, T, S, S, 3), actionsIn: MLXArray(classes, [1, T, space.slotCount]),
                                                    text: MLXArray.zeros([1, T, a.textEmbeddingDim]), textPresent: MLXArray.zeros([1, T], dtype: .bool),
                                                    historyKeep: MLXArray.ones([1, T], dtype: .bool), observations: o)
        let kinds: [ActionSpaceConfig.SlotKind] = [.key, .pointer, .x, .y]
        let allowed = kinds.map { k -> MLXArray in let r = limits.allowed(k, in: space); return MLXArray(r, [1, 1, 1, r.count]) }
        let (lp, _) = RLTrainer.logProbAndEntropy(logits, actions: MLXArray(classes, [1, T, space.slotCount]), space: space, allowed: allowed)
        let train = lp.reshaped(-1).asArray(Float.self)
        let d = zip(train, logps).map { abs($0 - $1) }
        let clipped = zip(train, logps).filter { abs(exp($0 - $1) - 1) > 0.2 }.count
        print(String(format: "STORED vs TRAINER log-prob: mean |Δ| %.4f, max %.4f, |ratio-1| > 0.2 for %d of %d steps; mean log-prob %.3f",
                     d.reduce(0, +) / Float(T), d.max()!, clipped, T, logps.reduce(0, +) / Float(T)))
        XCTAssertLessThan(Float(clipped) / Float(T), 0.05)
    }
}
