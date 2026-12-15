import ATCapture
import ATLanguage
import ATCore
import ATModel
import Foundation
import MLX

/// Closed-loop evaluation in the simulated Test Arena: the model sees rendered frames (same GPU
/// resize as live play) and its sampled actions drive the game.
public enum ArenaEvaluator {
    public struct Result: Sendable, CustomStringConvertible {
        public var score: Int
        public var expertScore: Int
        public var randomScore: Int
        public var steps: Int
        public var msPerStep: Double
        public var failures = 0
        public var expertFailures = 0
        public var description: String {
            String(format: "model %d · expert %d · random %d over %d steps (%.1f ms/step)", score, expertScore, randomScore, steps, msPerStep)
                + (failures + expertFailures > 0 ? " · failures \(failures) (expert \(expertFailures))" : "")
        }
        public var relative: Double { expertScore > randomScore ? Double(score - randomScore) / Double(expertScore - randomScore) : 0 }
    }

    /// - goodMoves: ask a good-moves model for good moves, as Run does (`ModelDefinition.learnsGoodMoves`).
    public static func evaluate(model: PolicyModel, mode: ArenaGame.Mode, seconds: Double, seed: UInt64, temperature: Float = 1, useHistory: Bool = true,
                                pixelSize: Int = 480, embed: ((String) -> [Float]?)? = nil, encoder: InstructionEncoder? = nil, goodMoves: Bool = false,
                                trace: ((Int, TimestepAction, String) -> Void)? = nil) -> Result {
        let rate = model.architecture.stepRateHz, n = Int(seconds * Double(rate))
        let size = model.architecture.frameWidth, sizeH = model.architecture.frameHeight
        let game = ArenaGame(mode: mode, seed: seed)
        let stepper = PolicyStepper(model: model)
        stepper.temperature = temperature
        stepper.useActionHistory = useHistory
        stepper.quality = goodMoves ? 1 : nil
        let resizer = FrameResizer()!
        let pb = ArenaRecorder.makePixelBuffer(width: pixelSize, height: pixelSize)!
        var textCache: [String: [Float]] = [:]
        let absolute = model.actions.mouseMode == .absolute
        let feed = model.architecture.usesDecoderMemory ? LanguageFeed(architecture: model.architecture, encoder: encoder) : nil
        let ocrEvery = max(1, Int(ScreenTextReader.interval * Double(rate)))
        var elapsed = 0.0
        // Plan models look every `actPerLook` act steps and play their plan in between.
        let plans = model.architecture.usesPlans, actPerLook = model.architecture.actStepsPerLook
        var plan: [TimestepAction] = [], planIndex = 0, executedRows: [[Float]] = []
        var noise = PlanNoise(), lastPlayed = TimestepAction()
        for i in 0 ..< n {
            if plans, i % actPerLook != 0, !plan.isEmpty {
                var a = plan[min(planIndex, plan.count - 1)]
                planIndex += 1
                if !absolute { a.absX = game.pointer.x; a.absY = game.pointer.y }
                game.step(a, dt: 1 / Double(rate))
                executedRows.append(model.actions.planRow(a))
                lastPlayed = a
                continue
            }
            game.render(into: pb)
            if let feed {
                feed.setInstruction(game.instruction)
                if model.architecture.screenText, i % ocrEvery == 0 { feed.setScreenText(ScreenTextReader.read(pb, maxItems: model.architecture.screenTextItems)) }
                if case .some(let l) = feed.update(budget: 32) { stepper.setLanguage(l) }
            }
            let frame: MLXArray = resizer.resize(pb, width: size, height: sizeH, cursor: absolute ? game.pointer : nil) { buf in
                MLXArray(Data(buf), [sizeH, size, 3], dtype: .uint8)
            }!
            var text: [Float]?
            if let ins = game.instruction, let embed {
                if textCache[ins] == nil { textCache[ins] = embed(ins) }
                text = textCache[ins]
            }
            let t0 = Date()
            let r = stepper.step(frame: frame, text: text,
                                 previousPlan: plans && !executedRows.isEmpty ? model.actions.planSummary(executedRows.suffix(actPerLook)) : nil)
            elapsed += Date().timeIntervalSince(t0)
            var a: TimestepAction
            if plans, let p = r.plan {
                plan = p.actions(space: model.actions, random: temperature > 0 ? noise.next(count: p.heldCount, held: PlanNoise.held(lastPlayed, space: model.actions)) : nil)
                a = plan[0]; planIndex = 1
            } else {
                a = model.actions.decode(r.classes)
            }
            if !absolute { a.absX = game.pointer.x; a.absY = game.pointer.y }
            trace?(game.steps, a, game.debugState + " expert \(game.expertAction().keys.sorted())")
            game.step(a, dt: 1 / Double(rate))
            if plans { executedRows.append(model.actions.planRow(a)); lastPlayed = a }
        }
        let expert = ArenaGame(mode: mode, seed: seed)
        for _ in 0 ..< n { expert.step(expert.expertAction(), dt: 1 / Double(rate)) }
        let random = ArenaGame(mode: mode, seed: seed)
        var rng = SplitMix64(seed &+ 99)
        for _ in 0 ..< n {
            var a = TimestepAction()
            a.keys = Set(mode.keys.filter { _ in rng.next() % 3 == 0 })
            a.dx = Double(Int(rng.next() % 61) - 30); a.dy = Double(Int(rng.next() % 41) - 20)
            a.absX = Double(rng.next() % 1000) / 1000; a.absY = Double(rng.next() % 1000) / 1000
            if rng.next() % 6 == 0 { a.pointer = [.left] }
            random.step(a, dt: 1 / Double(rate))
        }
        let looks = plans ? max(1, (n + actPerLook - 1) / actPerLook) : n
        return Result(score: game.score, expertScore: expert.score, randomScore: random.score, steps: n, msPerStep: elapsed / Double(looks) * 1000,
                      failures: game.failures, expertFailures: expert.failures)
    }
}

extension ArenaEvaluator {
    /// Open-loop check on fresh simulator frames while the expert plays: how often the model's
    /// greedy key choice matches the expert, given the true history vs. a blanked history.
    public static func diagnose(model: PolicyModel, mode: ArenaGame.Mode, seconds: Double, seed: UInt64, pixelSize: Int = 480) -> (withHistory: Double, blankHistory: Double, expertKeyRate: Double) {
        guard !model.architecture.usesPlans else { return (0, 0, 0) } // classic slot decoding only
        let rate = model.architecture.stepRateHz, n = Int(seconds * Double(rate)), size = model.architecture.frameWidth, sizeH = model.architecture.frameHeight
        let game = ArenaGame(mode: mode, seed: seed)
        let a = PolicyStepper(model: model), b = PolicyStepper(model: model)
        a.temperature = 0; b.temperature = 0
        let resizer = FrameResizer()!, pb = ArenaRecorder.makePixelBuffer(width: pixelSize, height: pixelSize)!
        let blank = [Int32](repeating: 0, count: model.actions.slotCount).enumerated().map { i, _ in
            i == model.actions.keySlots + model.actions.pointerSlots ? Int32(model.actions.zeroXClass) : i == model.actions.keySlots + model.actions.pointerSlots + 1 ? Int32(model.actions.zeroYClass) : 0
        }
        var prev: [Int32]?
        var okA = 0, okB = 0, pressed = 0
        for _ in 0 ..< n {
            game.render(into: pb)
            let frame: MLXArray = resizer.resize(pb, width: size, height: sizeH) { MLXArray(Data($0), [sizeH, size, 3], dtype: .uint8) }!
            let expert = game.expertAction()
            let ra = a.step(frame: frame, text: nil, previousAction: prev)
            let rb = b.step(frame: frame, text: nil, previousAction: blank)
            let ka = model.actions.decode(ra.classes).keys, kb = model.actions.decode(rb.classes).keys
            if ka == expert.keys { okA += 1 }
            if kb == expert.keys { okB += 1 }
            if !expert.keys.isEmpty { pressed += 1 }
            prev = model.actions.encode(expert)
            game.step(expert, dt: 1 / Double(rate))
        }
        return (Double(okA) / Double(n), Double(okB) / Double(n), Double(pressed) / Double(n))
    }
}


extension ArenaEvaluator {
    /// Writes a correction recording: the model plays; the expert takes over (like a person would)
    /// when the model stops making progress or runs into a wall, then hands control back. The model's
    /// own stretches are kept as history but masked from the loss (Pixel2Play's correction data).
    @discardableResult
    public static func correctionRecording(model: PolicyModel, mode: ArenaGame.Mode, seconds: Double, seed: UInt64,
                                           destination: URL, name: String, encoder: InstructionEncoder? = nil) throws -> (url: URL, expertShare: Double) {
        let rate = model.architecture.stepRateHz, size = model.architecture.frameWidth, sizeH = model.architecture.frameHeight
        let stepper = PolicyStepper(model: model)
        let resizer = FrameResizer()!
        let feed = model.architecture.usesDecoderMemory ? LanguageFeed(architecture: model.architecture, encoder: encoder) : nil
        var textCache: [String: [Float]] = [:]
        var takeover = 0, expertSteps = 0, total = 0
        var best = Double.infinity, sinceProgress = 0
        var lastInstruction: String?
        // Plan models look every `actPerLook` act steps (with what was played since the last look) and
        // play their plan in between, as in Run.
        let plans = model.architecture.usesPlans, actPerLook = model.architecture.actStepsPerLook
        let absolute = model.actions.mouseMode == .absolute
        var plan: [TimestepAction] = [], played: [[Float]] = [], tick = 0
        var noise = PlanNoise(), lastPlayed = TimestepAction()
        let url = try ArenaRecorder.generate(mode: mode, seconds: seconds, rateHz: rate, seed: seed, destination: destination, name: name) { game, pb, _ in
            total += 1
            if game.instruction != lastInstruction { best = .infinity; sinceProgress = 0; lastInstruction = game.instruction }
            let look = !plans || tick % actPerLook == 0
            let k = tick % actPerLook
            tick += 1
            let frame: MLXArray? = look ? resizer.resize(pb, width: size, height: sizeH, cursor: absolute ? game.pointer : nil) { MLXArray(Data($0), [sizeH, size, 3], dtype: .uint8) }! : nil
            var text: [Float]?
            if let ins = game.instruction, let encoder {
                if textCache[ins] == nil { textCache[ins] = try? encoder.embed([ins]).first }
                text = textCache[ins]
            }
            if let feed { feed.setInstruction(game.instruction); if case .some(let l) = feed.update() { stepper.setLanguage(l) } }
            if let d = game.goalDistance {
                if d < best - 0.01 { best = d; sinceProgress = 0 } else { sinceProgress += 1 }
            }
            if takeover == 0, sinceProgress > Int(1.5 * Double(rate)) || game.nearWall { takeover = 2 * rate; sinceProgress = 0; best = .infinity }
            if plans {
                if let frame {
                    // the model keeps looking while the expert drives, so its memory stays continuous
                    let summary = played.isEmpty ? nil : model.actions.planSummary(played[...])
                    // sampled like Run: one draw per key / button for the whole plan
                    plan = stepper.step(frame: frame, text: text, previousPlan: summary).plan
                        .map { p in p.actions(space: model.actions, random: noise.next(count: p.heldCount, held: PlanNoise.held(lastPlayed, space: model.actions))) } ?? []
                    played = []
                }
                var a: TimestepAction
                let byModel = takeover == 0
                if byModel {
                    a = plan.isEmpty ? TimestepAction() : plan[min(k, plan.count - 1)]
                    if !absolute { a.absX = game.pointer.x; a.absY = game.pointer.y }
                } else {
                    takeover -= 1; expertSteps += 1
                    a = game.expertAction()
                }
                played.append(model.actions.planRow(a))
                lastPlayed = a
                return (a, byModel)
            }
            guard let frame else { return (TimestepAction(), true) }
            if takeover > 0 {
                takeover -= 1
                expertSteps += 1
                let a = game.expertAction()
                _ = stepper.step(frame: frame, text: text, previousAction: model.actions.encode(a))
                return (a, false)
            }
            let r = stepper.step(frame: frame, text: text)
            var a = model.actions.decode(r.classes)
            if !absolute { a.absX = game.pointer.x; a.absY = game.pointer.y }
            return (a, true)
        }
        return (url, Double(expertSteps) / Double(max(total, 1)))
    }
}


/// Closed-loop exams in the Test Arena: N fixed-length episodes on fixed seeds (every model meets
/// the same games), each compared with the scripted expert and random input on the same seed.
public enum ArenaExam {
    /// Runs the exam and returns its record (not saved; see `ExamLog.append`).
    /// - progress: (episodes done, episodes in all) after each episode.
    /// - cancelled: checked between episodes.
    public static func run(modelURL: URL, checkpoint: String? = nil, mode: ArenaGame.Mode, settings: ExamSettings,
                           encoder: InstructionEncoder? = nil, progress: ((Int, Int) -> Void)? = nil,
                           cancelled: (() -> Bool)? = nil) throws -> ExamRecord {
        let (model, def, ckpt) = try ModelLoader.load(modelURL, checkpoint: checkpoint)
        var record = ExamRecord(modelID: def.id, modelName: def.name, checkpoint: ckpt,
                                checkpointStep: ModelPackage.checkpointState(modelURL, name: ckpt)?.step,
                                kind: .arena(mode: mode.rawValue, version: mode.rulesVersion), settings: settings)
        var text: [String: [Float]] = [:]
        let embed: (String) -> [Float]? = { t in
            if let e = text[t] { return e }
            let e = try? encoder?.embed([t]).first
            text[t] = e
            return e
        }
        var ms = 0.0
        for i in 0 ..< max(1, settings.episodes) {
            if cancelled?() == true { throw CancellationError() }
            let seed = settings.seed &+ UInt64(i)
            let r = ArenaEvaluator.evaluate(model: model, mode: mode, seconds: settings.seconds, seed: seed, temperature: Float(settings.temperature),
                                            useHistory: settings.useActionHistory, embed: def.usesInstructions ? embed : nil, encoder: encoder,
                                            goodMoves: def.learnsGoodMoves)
            record.episodes.append(ExamEpisode(seed: seed, score: Double(r.score), failures: r.failures, expertScore: Double(r.expertScore),
                                               randomScore: Double(r.randomScore), steps: r.steps, seconds: settings.seconds))
            ms += r.msPerStep
            progress?(i + 1, settings.episodes)
        }
        record.msPerStep = ms / Double(max(1, record.episodes.count))
        return record
    }
}
