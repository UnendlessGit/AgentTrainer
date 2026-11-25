import ATCore
import ATModel
import CoreGraphics
import CoreVideo
import Foundation
import MLX

/// Plays a game environment (an `AgentTrainerEnv` data bar on screen) with the runtime: reads the
/// bar every decision, blacks it out of what the model sees, gives the model the environment's
/// inputs, turns the running reward total into one reward per decision and writes each episode to
/// disk for training. Starts episodes by pressing the environment's go key when allowed.
///
/// Only episodes seen from their first frame and played without interruption are kept: one the
/// person took over, or that went on while the game wasn't in front, would teach the wrong thing.
public final class RLCollector: @unchecked Sendable {
    public struct Status: Sendable, Equatable {
        public enum Phase: String, Sendable {
            /// No data bar on screen.
            case searching
            /// Bar found, still receiving the list of inputs.
            case readingInputs
            /// Between episodes, about to start the next one.
            case waiting
            /// Between episodes, held (the model is being updated).
            case holding
            case playing
        }
        public var phase = Phase.searching
        public var environmentEpisode = 0
        /// Reward so far in the current episode.
        public var reward = 0.0
        public var timeLeft: Double?
        public var timeLimit: Double?
        public var schema: RLSchema?
        /// Current input values, scaled to -1...1, in schema order.
        public var values: [Float] = []
        public var schemaProgress = 0.0
        /// Decisions taken in the current episode (recorded or not).
        public var steps = 0
        public var recording = false
        /// The Judge's newest verdict (when it gives rewards).
        public var judge: JudgeVerdict?
        /// Reward the Judge gave in the current episode.
        public var judgeReward = 0.0
        /// Judge-only episodes: seconds into the episode and its length.
        public var elapsed: Double?
        public var episodeLength: Double?
        public init() {}
    }

    /// What the runtime should do this tick.
    public struct Tick {
        public var act: Bool
        public var observation: ObservationInputs?
        /// Regions to black out (normalised, top-left origin).
        public var masks: [CGRect]
        /// A new episode starts: clear the model's memory.
        public var newEpisode: Bool
    }

    /// Input added automatically when the episode has a time limit: time left, -1 (none) ... 1 (all).
    public static let timeInputName = "time.left"

    public let directory: URL?
    public let frameSize: Int
    public let slotCount: Int
    public let stepRateHz: Int
    public let usesActionHistory: Bool
    public let goKeyCode: UInt16
    /// Gives model slots for input names (adding new names to the model's list).
    private let assignSlots: ([String]) -> [Int?]
    private let pressGo: () -> Void
    public var onStatus: ((Status) -> Void)?
    /// A finished episode and its folder. Called on the runtime's loop thread, right as the episode
    /// ends (before the next one can start), so a caller can `setHold` in time.
    public var onEpisode: ((RLEpisodeMeta, URL) -> Void)?
    /// An episode that was thrown away, and why.
    public var onDiscard: ((String) -> Void)?
    /// Plain Run: with no data bar on screen the model just plays (on vision alone).
    public var playsWithoutBar = false
    /// Extra camera views stored with each episode (token mode: id → size). Set before play starts.
    public var viewSizes: [String: Int] = [:]
    /// Longest episode kept when the environment sets no time limit.
    public var maxEpisodeSeconds = 600.0
    /// Rewards from a Judge (`rewards.source` judge or both). Set before play starts.
    public var judge: JudgeScorer?
    public var rewards = RewardSettings()
    /// Presses a key (the reset key between Judge-only episodes). Loop thread.
    public var pressKey: ((UInt16) -> Void)?

    private let lock = NSLock()
    private var hold = false
    private var policy = 0
    private var autoStart = true

    private var scanner = RLBarScanner()
    private var assembler = RLSchemaAssembler()
    private var schema: RLSchema?
    private var slots: [Int32] = []        // model slot per input (schema order, then time)
    private var usable: [Bool] = []        // false where the model had no free slot
    private var status = Status()
    private var lastMask: CGRect?
    private var misses = 0
    private var lastGo = Date.distantPast
    private var lastStatus = Date.distantPast

    // the episode being played
    private var episode: Int?
    private var writer: RLEpisodeWriter?
    private var skipEpisode: Int?
    /// The game was seen waiting (or ending) since the last episode: the next one is seen from its start.
    private var sawBetween = false
    private var lastCumulative: Float = 0
    private var started = Date()
    private var limit: Double?
    private var pendingValues: [Float] = []
    private var pendingPresent: [Bool] = []
    private var kept = 0

    /// - directory: where episodes are written (nil: play only, e.g. plain Run).
    public init(directory: URL?, frameSize: Int, slotCount: Int, stepRateHz: Int, usesActionHistory: Bool,
                goKeyCode: UInt16 = ElkbornProtocol.goKeyCode, assignSlots: @escaping ([String]) -> [Int?], pressGo: @escaping () -> Void) {
        self.directory = directory; self.frameSize = frameSize; self.slotCount = slotCount; self.stepRateHz = stepRateHz
        self.usesActionHistory = usesActionHistory; self.goKeyCode = goKeyCode; self.assignSlots = assignSlots; self.pressGo = pressGo
    }

    /// While held, no new episode is started (the model is being updated).
    public func setHold(_ on: Bool) { lock.lock(); hold = on; lock.unlock() }
    public func setPolicyVersion(_ v: Int) { lock.lock(); policy = v; lock.unlock() }
    /// Start episodes by pressing the go key (off: the person or the game starts them).
    public func setAutoStart(_ on: Bool) { lock.lock(); autoStart = on; lock.unlock() }
    public var episodesKept: Int { lock.lock(); defer { lock.unlock() }; return kept }
    public var currentStatus: Status { lock.lock(); defer { lock.unlock() }; return snapshot }
    private var snapshot = Status()

    // MARK: Tick

    /// Called every decision with the newest captured frame (BGRA). `controllable`: the model may act
    /// now (not paused, the game is in front).
    public func tick(frame: CVPixelBuffer, controllable: Bool) -> Tick {
        CVPixelBufferLockBaseAddress(frame, .readOnly)
        let bar: RLBar.Frame? = CVPixelBufferGetBaseAddress(frame).flatMap { base in
            scanner.read(LumaFrame(base: base, width: CVPixelBufferGetWidth(frame), height: CVPixelBufferGetHeight(frame),
                                   bytesPerRow: CVPixelBufferGetBytesPerRow(frame)))
        }
        let size = CGSize(width: CVPixelBufferGetWidth(frame), height: CVPixelBufferGetHeight(frame))
        CVPixelBufferUnlockBaseAddress(frame, .readOnly)
        return handle(bar, frameSize: size, controllable: controllable)
    }

    /// The bar as read from a frame (separate from `tick` for tests).
    func handle(_ bar: RLBar.Frame?, frameSize size: CGSize, controllable: Bool) -> Tick {
        lock.lock(); let holding = hold, auto = autoStart; lock.unlock()
        defer { publish() }
        if judge != nil, rewards.source == .judge {
            // a data bar on screen is still kept out of the model's view; its contents aren't used
            if let f = bar, size.width > 0, size.height > 0 {
                lastMask = CGRect(x: f.rect.minX / size.width, y: f.rect.minY / size.height, width: f.rect.width / size.width, height: f.rect.height / size.height)
            }
            return timed(controllable: controllable, holding: holding)
        }
        guard let f = bar else {
            misses += 1
            // A frame or two without the bar (a hitch): keep playing with what we knew.
            if writer != nil || status.phase == .playing {
                if Double(misses) > Double(stepRateHz) * 2 {
                    discard("The data bar disappeared during the episode")
                    status.phase = .searching
                    return Tick(act: false, observation: nil, masks: maskList, newEpisode: false)
                }
                status.steps += 1
                return Tick(act: controllable, observation: observation(), masks: maskList, newEpisode: false)
            }
            if Double(misses) > Double(stepRateHz) { status.phase = .searching; lastMask = nil }
            let free = playsWithoutBar && status.phase == .searching
            return Tick(act: free && controllable, observation: nil, masks: maskList, newEpisode: false)
        }
        misses = 0
        if size.width > 0, size.height > 0 {
            lastMask = CGRect(x: f.rect.minX / size.width, y: f.rect.minY / size.height,
                              width: f.rect.width / size.width, height: f.rect.height / size.height)
        }
        if let s = assembler.add(f), s != schema { adopt(s) }
        status.schemaProgress = assembler.progress
        status.environmentEpisode = Int(f.episode)
        status.timeLeft = f.timeLeft
        status.timeLimit = f.timeLimit
        status.values = f.values
        let ready = schema != nil && slots.count >= f.values.count

        switch f.state {
        case .playing:
            if episode != Int(f.episode) {
                // a new episode: finish one we somehow missed the end of, then start recording
                if writer != nil { finish(reason: .none, terminal: false, finalReward: lastCumulative) }
                episode = Int(f.episode)
                status.steps = 0
                status.reward = 0
                lastCumulative = f.reward
                started = Date()
                limit = f.timeLimit
                status.judgeReward = 0
                judge?.reset()
                // Seen from its start: right after waiting or ending (not joined half-way). Games may
                // add small rewards from their very first frame, so the reward isn't a reliable sign.
                let fresh = sawBetween && (f.timeLimit == nil || (f.timeLeft ?? 0) >= (f.timeLimit ?? 0) - 2)
                sawBetween = false
                if let dir = directory, ready, controllable, fresh, skipEpisode != Int(f.episode) {
                    let name = String(format: "ep-%06d-%@", kept + 1, UUID().uuidString.prefix(6) as CVarArg)
                    writer = try? RLEpisodeWriter(directory: dir.appendingPathComponent(name), frameSize: frameSize, slots: slotCount, inputCount: slots.count, viewSizes: viewSizes)
                }
                status.phase = .playing
                status.recording = writer != nil
                return Tick(act: controllable, observation: ready ? observation(f) : nil, masks: maskList, newEpisode: true)
            }
            // reward since the last decision
            let delta = f.reward - lastCumulative
            lastCumulative = f.reward
            status.reward = Double(f.reward)
            writer?.reward(delta)
            if !controllable, writer != nil {
                skipEpisode = Int(f.episode)
                discard("You took over (or the game wasn't in front), so this episode isn't used for training")
            }
            if Date().timeIntervalSince(started) > maxEpisodeSeconds, f.timeLimit == nil, writer != nil {
                finish(reason: .timeout, terminal: false, finalReward: f.reward)
            }
            status.phase = .playing
            status.steps += 1
            return Tick(act: controllable, observation: ready ? observation(f) : nil, masks: maskList, newEpisode: false)

        case .ended, .waiting:
            sawBetween = true
            if writer != nil, episode == Int(f.episode) {
                finish(reason: f.state == .ended || f.endReason != .none ? f.endReason : .timeout,
                       terminal: f.endReason == .success || f.endReason == .failure, finalReward: f.reward)
            } else if writer != nil {
                finish(reason: .none, terminal: false, finalReward: lastCumulative)
            }
            if f.state == .waiting {
                episode = nil
                status.phase = !ready ? .readingInputs : holding ? .holding : .waiting
                if ready, !holding, auto, controllable, Date().timeIntervalSince(lastGo) > 0.8 {
                    lastGo = Date()
                    pressGo()
                }
            } else {
                status.phase = .waiting
            }
            return Tick(act: false, observation: nil, masks: maskList, newEpisode: false)
        }
    }

    /// Call after the model acted on a tick: what it saw and chose.
    public func record(frame rgb: Data, classes: [Int32], views: [String: Data] = [:]) {
        if let j = judge, rewards.source.usesJudge {
            // what this frame shows is the outcome of the decision before it
            if let v = j.push(rgb, size: frameSize, classes: classes) {
                status.judge = v
                let r = Float(rewards.judgeStrength) * v.score / Float(max(1, stepRateHz))
                if let w = writer, w.steps > 0 { w.reward(r); status.judgeReward += Double(r) }
                badStreak = v.bad >= Float(rewards.badThreshold) ? badStreak + 1 : 0
            }
        }
        guard let w = writer else { return }
        w.append(frame: rgb, classes: classes, values: pendingValues, present: pendingPresent, views: views)
    }

    // MARK: Judge-only episodes

    /// Decisions in a row the Judge has been sure something bad is happening.
    private var badStreak = 0
    /// Between Judge-only episodes: the next one starts at this time (after the reset key).
    private var resumeAt = Date.distantPast

    /// Episodes on a timer: there's no game to say when one starts or ends. Each lasts
    /// `rewards.episodeSeconds` (or ends early when the Judge is sure something bad happened and a
    /// reset key is set); between episodes the reset key is pressed and the game given time to reset.
    private func timed(controllable: Bool, holding: Bool) -> Tick {
        let now = Date()
        status.episodeLength = rewards.episodeSeconds
        if episode == nil {
            status.elapsed = nil
            if holding { status.phase = .holding; return Tick(act: false, observation: nil, masks: maskList, newEpisode: false) }
            guard now >= resumeAt, controllable else { status.phase = .waiting; return Tick(act: false, observation: nil, masks: maskList, newEpisode: false) }
            // start one
            status.environmentEpisode += 1
            episode = status.environmentEpisode
            status.steps = 0; status.reward = 0; status.judgeReward = 0
            started = now
            limit = rewards.episodeSeconds
            badStreak = 0
            judge?.reset()
            lastCumulative = 0
            if let dir = directory {
                let name = String(format: "ep-%06d-%@", kept + 1, UUID().uuidString.prefix(6) as CVarArg)
                writer = try? RLEpisodeWriter(directory: dir.appendingPathComponent(name), frameSize: frameSize, slots: slotCount, inputCount: 0, viewSizes: viewSizes)
            }
            status.phase = .playing
            status.recording = writer != nil
            return Tick(act: true, observation: nil, masks: maskList, newEpisode: true)
        }
        let elapsed = now.timeIntervalSince(started)
        status.elapsed = elapsed
        status.reward = status.judgeReward
        if !controllable {
            if writer != nil { discard("You took over (or the game wasn't in front), so this episode isn't used for training") }
            episode = nil
            resumeAt = now
            status.phase = .waiting
            return Tick(act: false, observation: nil, masks: maskList, newEpisode: false)
        }
        let badFor = Double(badStreak) / Double(max(1, stepRateHz))
        let clearlyBad = rewards.endOnBad && rewards.resetKey != nil && badFor >= rewards.badHoldSeconds
        if elapsed >= rewards.episodeSeconds || clearlyBad {
            finishTimed(reason: clearlyBad ? .failure : .timeout, terminal: clearlyBad)
            episode = nil
            if let key = rewards.resetKey.flatMap({ KeyCatalog.info($0)?.keyCode }) { pressKey?(key) }
            resumeAt = now.addingTimeInterval(rewards.resetKey == nil ? 0.3 : rewards.resetWaitSeconds)
            status.phase = holding ? .holding : .waiting
            return Tick(act: false, observation: nil, masks: maskList, newEpisode: false)
        }
        status.phase = .playing
        status.steps += 1
        return Tick(act: true, observation: nil, masks: maskList, newEpisode: false)
    }

    private func finishTimed(reason: RLBar.EndReason, terminal: Bool) {
        guard let w = writer else { return }
        writer = nil
        guard w.steps >= 2 else { w.discard(); return }
        lock.lock(); kept += 1; let index = kept, version = policy; lock.unlock()
        let meta = RLEpisodeMeta(index: index, environmentEpisode: status.environmentEpisode, steps: w.steps, reward: status.judgeReward, endReason: reason,
                                 terminal: terminal, seconds: Date().timeIntervalSince(started), timeLimit: rewards.episodeSeconds, frameSize: frameSize,
                                 slots: slotCount, inputSlots: [], stepRateHz: stepRateHz, usedActionHistory: usesActionHistory, policyVersion: version)
        do {
            try w.finish(meta)
            onEpisode?(meta, w.directory)
        } catch {
            w.discard()
            onDiscard?("Couldn't save the episode: \(error.localizedDescription)")
        }
        status.recording = false
    }

    /// Ends play: an episode in progress is thrown away (it didn't finish).
    public func stop() {
        if writer != nil { discard("Stopped during an episode") }
    }

    // MARK: Pieces

    private var maskList: [CGRect] { lastMask.map { [$0] } ?? [] }

    private func adopt(_ s: RLSchema) {
        schema = s
        status.schema = s
        let assigned = assignSlots(s.inputs.map(\.name) + [Self.timeInputName])
        slots = assigned.map { Int32($0 ?? 0) }
        usable = assigned.map { $0 != nil }
        // the episode in progress was recorded with the old list: drop it
        if writer != nil { discard("The game changed its inputs during the episode") }
    }

    /// The inputs for this decision, in model slots. Remembered for `record`.
    private func observation(_ f: RLBar.Frame? = nil) -> ObservationInputs? {
        guard !slots.isEmpty else { return nil }
        if let f {
            var v = f.values, p = Array(repeating: true, count: f.values.count)
            if let lim = f.timeLimit, lim > 0, let left = f.timeLeft {
                v.append(Float(max(0, min(1, left / lim)) * 2 - 1)); p.append(true)
            } else {
                v.append(0); p.append(false)
            }
            for i in p.indices where i >= usable.count || !usable[i] { p[i] = false }
            pendingValues = Array(v.prefix(slots.count)); pendingPresent = Array(p.prefix(slots.count))
        }
        guard pendingValues.count == slots.count else { return nil }
        return ObservationInputs(values: MLXArray(pendingValues), slots: MLXArray(slots), present: MLXArray(pendingPresent))
    }

    private func finish(reason: RLBar.EndReason, terminal: Bool, finalReward: Float) {
        guard let w = writer else { return }
        writer = nil
        w.reward(finalReward - lastCumulative)
        lastCumulative = finalReward
        guard w.steps >= 2 else { w.discard(); return }
        lock.lock(); kept += 1; let index = kept, version = policy; lock.unlock()
        let meta = RLEpisodeMeta(index: index, environmentEpisode: episode ?? 0, steps: w.steps, reward: Double(finalReward) + status.judgeReward, endReason: reason,
                                 terminal: terminal, seconds: Date().timeIntervalSince(started), timeLimit: limit, frameSize: frameSize,
                                 slots: slotCount, inputSlots: slots, stepRateHz: stepRateHz, usedActionHistory: usesActionHistory, policyVersion: version)
        do {
            try w.finish(meta)
            onEpisode?(meta, w.directory)
        } catch {
            w.discard()
            onDiscard?("Couldn't save the episode: \(error.localizedDescription)")
        }
        status.recording = false
    }

    private func discard(_ why: String) {
        writer?.discard()
        writer = nil
        status.recording = false
        onDiscard?(why)
    }

    private func publish() {
        lock.lock(); snapshot = status; let s = status; lock.unlock()
        guard Date().timeIntervalSince(lastStatus) > 0.1 else { return }
        lastStatus = Date()
        onStatus?(s)
    }
}
