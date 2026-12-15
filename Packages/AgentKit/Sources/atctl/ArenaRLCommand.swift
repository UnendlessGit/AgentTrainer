import ATCapture
import ATCore
import ATModel
import ATRuntime
import ATTraining
import CoreVideo
import Foundation
import MLX

/// RL Training in the Test Arena, end to end without a game: the model plays arena episodes (score
/// up = reward, a crash / fall = penalty), the real RL trainer (PPO or good moves) learns from them
/// in rounds, and each round's weights play the next episodes. Compares RL methods on equal terms.
///
///     atctl arena-rl --model m.atmodel --mode drive [--method ppo|goodMoves] [--rounds 6]
///                    [--episodes 8] [--seconds 30] [--lr 1e-5] [--seed 1] [--sessions <folder>]
enum ArenaRLCommand {
    static func run(_ args: [String]) throws {
        let o = Options(args)
        let modelURL = URL(fileURLWithPath: o.value("--model") ?? "model.atmodel")
        guard let mode = ArenaGame.Mode(rawValue: o.value("--mode") ?? "drive") else { throw CLIError("Unknown --mode") }
        let rounds = o.int("--rounds", 6), perRound = o.int("--episodes", 8), seconds = o.double("--seconds", 30)
        let seed = UInt64(o.int("--seed", 1))
        var def = try ModelPackage.read(modelURL)
        var settings = def.reinforcement ?? ReinforcementSettings()
        if let m = o.value("--method") { guard let method = RLMethod(rawValue: m) else { throw CLIError("--method ppo or goodMoves") }; settings.hyperparameters.method = method }
        if let lr = o.value("--lr").flatMap(Double.init) { settings.hyperparameters.learningRate = lr }
        settings.hyperparameters.epochs = o.int("--epochs", settings.hyperparameters.epochs)
        def.reinforcement = settings
        try ModelPackage.write(def, to: modelURL)

        // one folder per model file: copies of a model share its id, and good moves learns from every
        // session in this folder whose name starts with it
        let sessions = URL(fileURLWithPath: o.value("--sessions") ?? modelURL.deletingLastPathComponent().appendingPathComponent("rl-sessions")
            .appendingPathComponent(modelURL.deletingPathExtension().lastPathComponent).path)
        let session = sessions.appendingPathComponent("\(def.id.uuidString.prefix(8))-\(Int(Date().timeIntervalSince1970))")
        try FileManager.default.createDirectory(at: session.appendingPathComponent("episodes"), withIntermediateDirectories: true)
        let paths = AppPaths.standard
        let req = RLSessionRequest(modelURL: modelURL, sessionDirectory: session, pretrainedRoot: paths.pretrainedRoot, memoryLimitGB: o.double("--memory", 24))

        // The trainer runs on its own thread; each update hands back the weights for the next round.
        let done = DispatchSemaphore(value: 0)
        var latestWeights: URL?, failure: String?
        let trainer = RLTrainer(request: req) { e in
            switch e {
            case .rlUpdate(let s):
                print(String(format: "  update %d: %@ policy %.3f value %.3f entropy %.2f explained %.2f · %.0f s", s.update,
                             s.valueWarmup ? "(value warm-up)" : "", s.policyLoss, s.valueLoss, s.entropy, s.explainedVariance, s.seconds))
                latestWeights = s.weights
                done.signal()
            case .log(let l): print("  · \(l)")
            case .failed(let m): failure = m; done.signal()
            default: break
            }
        }
        let thread = Thread { trainer.run() }
        thread.stackSize = 64 << 20
        thread.start()

        var (model, current, _) = try ModelLoader.load(modelURL)
        print("\(current.name): \(mode.rawValue), \(rounds) rounds × \(perRound) episodes of \(Int(seconds)) s, \(current.rlMethod.label)")
        var episodeIndex = 0
        for round in 1 ... rounds {
            var urls: [URL] = [], rewards: [Double] = []
            for _ in 0 ..< perRound {
                episodeIndex += 1
                let dir = session.appendingPathComponent("episodes").appendingPathComponent(String(format: "ep%05d", episodeIndex))
                let r = try play(model: model, def: current, mode: mode, seconds: seconds, seed: seed &* 100_003 &+ UInt64(episodeIndex),
                                 index: episodeIndex, policyVersion: round - 1, to: dir)
                urls.append(dir); rewards.append(r)
            }
            let mean = rewards.reduce(0, +) / Double(rewards.count)
            print(String(format: "round %d: mean reward %.2f (%@)", round, mean, rewards.map { String(format: "%.0f", $0) }.joined(separator: " ")))
            trainer.enqueue(RLUpdateRequest(episodes: urls))
            done.wait()
            if let failure { throw CLIError(failure) }
            if let w = latestWeights {
                try model.loadWeights(from: w)
                current = try ModelPackage.read(modelURL)
            }
        }
        trainer.stop()
        while thread.isExecuting { Thread.sleep(forTimeInterval: 0.1) }
        print("done: checkpoints saved in \(modelURL.lastPathComponent); session in \(session.path)")
    }

    /// One arena episode played by the model (sampling), written as an RL episode. Reward: +1 per
    /// point scored, −1 per failure (crash, fall, wrong target).
    static func play(model: PolicyModel, def: ModelDefinition, mode: ArenaGame.Mode, seconds: Double, seed: UInt64, index: Int,
                     policyVersion: Int, to dir: URL) throws -> Double {
        let a = def.architecture, rate = a.stepRateHz, n = Int(seconds * Double(rate))
        let W = a.frameWidth, H = a.frameHeight
        let game = ArenaGame(mode: mode, seed: seed)
        let stepper = PolicyStepper(model: model)
        stepper.computesValue = true
        stepper.quality = def.learnsGoodMoves ? 1 : nil
        let resizer = FrameResizer()!
        let pb = ArenaRecorder.makePixelBuffer(width: 480, height: 480)!
        let absolute = def.actions.mouseMode == .absolute
        let writer = try RLEpisodeWriter(directory: dir, frameSize: W, frameHeight: H == W ? nil : H, slots: def.actions.slotCount, inputCount: 0)
        var total = 0.0
        // plan models look every R act steps (one recorded decision per look) and play their plan in between
        let plans = a.usesPlans, R = a.actStepsPerLook
        var plan: [TimestepAction] = [], played: [[Float]] = []
        var noise = PlanNoise(), lastPlayed = TimestepAction()
        for k in 0 ..< n {
            var act: TimestepAction
            if plans {
                if k % R == 0 {
                    game.render(into: pb)
                    var rgb = Data()
                    let frame: MLXArray = resizer.resize(pb, width: W, height: H, cursor: absolute ? game.pointer : nil) { buf in
                        rgb = Data(buf)
                        return MLXArray(rgb, [H, W, 3], dtype: .uint8)
                    }!
                    let r = stepper.step(frame: frame, text: nil, previousPlan: played.isEmpty ? nil : def.actions.planSummary(played[...]))
                    plan = r.plan.map { p in p.actions(space: def.actions, random: noise.next(count: p.heldCount, held: PlanNoise.held(lastPlayed, space: def.actions))) } ?? [TimestepAction()]
                    played = []
                    let rows = (0 ..< R).flatMap { def.actions.planRow(plan[min($0, plan.count - 1)]) }
                    writer.append(frame: rgb, classes: def.actions.encode(plan[0]), values: [], present: [], value: r.value)
                    writer.appendPlanRows(rows)
                }
                act = plan[min(k % R, plan.count - 1)]
                played.append(def.actions.planRow(act))
                lastPlayed = act
                if !absolute { act.absX = game.pointer.x; act.absY = game.pointer.y }
                let (s0, f0) = (game.score, game.failures)
                game.step(act, dt: 1 / Double(rate))
                let reward = Double(game.score - s0) - Double(game.failures - f0)
                if reward != 0 { writer.reward(Float(reward)) }
                total += reward
                continue
            }
            game.render(into: pb)
            var rgb = Data()
            let frame: MLXArray = resizer.resize(pb, width: W, height: H, cursor: absolute ? game.pointer : nil) { buf in
                rgb = Data(buf)
                return MLXArray(rgb, [H, W, 3], dtype: .uint8)
            }!
            let r = stepper.step(frame: frame, text: nil)
            writer.append(frame: rgb, classes: r.classes, values: [], present: [], logProb: r.logProb, value: r.value)
            act = def.actions.decode(r.classes)
            if !absolute { act.absX = game.pointer.x; act.absY = game.pointer.y }
            let (s0, f0) = (game.score, game.failures)
            game.step(act, dt: 1 / Double(rate))
            let reward = Double(game.score - s0) - Double(game.failures - f0)
            if reward != 0 { writer.reward(Float(reward)) }
            total += reward
        }
        var meta = RLEpisodeMeta(index: index, environmentEpisode: index, steps: writer.steps, reward: total, endReason: .timeout, terminal: false,
                                 seconds: seconds, timeLimit: seconds, frameSize: W, slots: def.actions.slotCount, inputSlots: [],
                                 stepRateHz: rate, usedActionHistory: stepper.useActionHistory, policyVersion: policyVersion)
        meta.constraints = ActionConstraints(space: def.actions)
        if H != W { meta.frameHeight = H }
        if plans { meta.actPerLook = R; meta.planWidth = def.actions.planWidth; meta.stepRateHz = a.lookRate }
        try writer.finish(meta)
        return total
    }
}
