import Foundation

/// One episode played while training in a game, as written to disk for the update:
///
///     meta.json      RLEpisodeMeta
///     frames.u8      steps × size × size × 3 (what the model saw, bar blacked out)
///     actions.i32    steps × slots (the classes the policy sampled)
///     rewards.f32    steps (reward that followed each decision)
///     inputs.f32     steps × inputCount (values scaled to -1...1)
///     present.u8     steps × inputCount (1 = the value was there)
///     logp.f32       steps (log-probability of the sampled action under the policy that played)
///     values.f32     steps (that policy's value estimate for each decision)
///     view-<id>.u8   steps × s × s × 3 per extra camera view (token mode; black when missing)
///     view-<id>.present.u8  steps (1 = the view had a fresh picture)
///     plan.f32       plan models: steps × actPerLook × planWidth, the plan rows played after each look
///                    (each step is one look; its reward adds up over those act steps)
///
/// The input slots (where each input goes in the model) are in the meta and the same for every step.
public struct RLEpisodeMeta: Codable, Sendable, Hashable {
    /// Episode number in this training session (1, 2, ...).
    public var index: Int
    /// The environment's own episode number.
    public var environmentEpisode: Int
    public var steps: Int
    public var reward: Double
    public var endReason: RLBar.EndReason
    /// True when the episode really ended (success or failure): nothing comes after its last step.
    /// False when it was cut off (time up, or stopped): the future after it still counts.
    public var terminal: Bool
    public var seconds: Double
    public var timeLimit: Double?
    public var frameSize: Int
    /// Frame height when not square (nil: `frameSize` × `frameSize`).
    public var frameHeight: Int?
    public var resolvedFrameHeight: Int { frameHeight ?? frameSize }
    public var slots: Int
    /// Model slot of each stored input.
    public var inputSlots: [Int32]
    public var stepRateHz: Int
    /// Whether past actions were fed to the model while playing (as training must do too).
    public var usedActionHistory: Bool
    /// Update number of the weights that played it.
    public var policyVersion: Int
    public var endedAt = Date()
    /// Extra camera views stored with the episode (id → square size); nil = none.
    public var viewSizes: [String: Int]?
    /// What the policy was allowed to sample (training scores the actions under the same limits).
    /// nil = recorded before constraints were stored.
    public var constraints: ActionConstraints?
    /// Value estimate of the state after the last decision, for an episode cut off (not ended):
    /// the future it still had. nil = unknown (training falls back to the last decision's value).
    public var bootstrapValue: Float?
    /// Plan models: act steps per look and the plan row width (`plan.f32`); nil = a Classic episode.
    public var actPerLook: Int?
    public var planWidth: Int?

    public init(index: Int, environmentEpisode: Int, steps: Int, reward: Double, endReason: RLBar.EndReason, terminal: Bool, seconds: Double,
                timeLimit: Double?, frameSize: Int, slots: Int, inputSlots: [Int32], stepRateHz: Int, usedActionHistory: Bool, policyVersion: Int) {
        self.index = index; self.environmentEpisode = environmentEpisode; self.steps = steps; self.reward = reward; self.endReason = endReason
        self.terminal = terminal; self.seconds = seconds; self.timeLimit = timeLimit; self.frameSize = frameSize; self.slots = slots
        self.inputSlots = inputSlots; self.stepRateHz = stepRateHz; self.usedActionHistory = usedActionHistory; self.policyVersion = policyVersion
    }
}

/// Writes an episode step by step (frames go straight to disk).
public final class RLEpisodeWriter {
    public let directory: URL
    private let frames: FileHandle, actions: FileHandle, rewards: FileHandle, inputs: FileHandle, present: FileHandle
    private let logps: FileHandle, values: FileHandle
    private var planFile: FileHandle?
    private let slots: Int, inputCount: Int, frameBytes: Int
    public let viewSizes: [String: Int]
    private var viewFiles: [String: (frames: FileHandle, present: FileHandle)] = [:]
    public private(set) var steps = 0
    private var pendingReward: Float?

    public init(directory: URL, frameSize: Int, frameHeight: Int? = nil, slots: Int, inputCount: Int, viewSizes: [String: Int] = [:]) throws {
        self.directory = directory
        self.viewSizes = viewSizes
        self.slots = slots; self.inputCount = inputCount; frameBytes = frameSize * (frameHeight ?? frameSize) * 3
        let fm = FileManager.default
        try fm.createDirectory(at: directory, withIntermediateDirectories: true)
        func open(_ name: String) throws -> FileHandle {
            let u = directory.appendingPathComponent(name)
            fm.createFile(atPath: u.path, contents: nil)
            return try FileHandle(forWritingTo: u)
        }
        frames = try open("frames.u8"); actions = try open("actions.i32"); rewards = try open("rewards.f32")
        inputs = try open("inputs.f32"); present = try open("present.u8")
        logps = try open("logp.f32"); values = try open("values.f32")
        for id in viewSizes.keys { viewFiles[id] = (try open("view-\(id).u8"), try open("view-\(id).present.u8")) }
    }

    /// One decision: what the model saw, what it chose and the inputs it had, and (when known) the
    /// log-probability of that choice and the value estimate the policy had while playing. Its
    /// reward comes later (`reward(_:)`), once the next frame shows what the decision led to.
    /// Plan models: the plan rows played after the most recent decision (a look), `actPerLook × planWidth`.
    public func appendPlanRows(_ rows: [Float]) {
        if planFile == nil {
            let url = directory.appendingPathComponent("plan.f32")
            FileManager.default.createFile(atPath: url.path, contents: nil)
            planFile = try? FileHandle(forWritingTo: url)
        }
        guard let h = planFile else { return }
        write(h, rows)
    }

    public func append(frame: Data, classes: [Int32], values: [Float], present p: [Bool], views: [String: Data] = [:],
                       logProb: Float? = nil, value: Float? = nil) {
        precondition(frame.count == frameBytes && classes.count == slots)
        for (id, f) in viewFiles {
            let s = viewSizes[id]!, n = s * s * 3
            if let d = views[id], d.count == n { f.frames.write(d); f.present.write(Data([1])) } else { f.frames.write(Data(count: n)); f.present.write(Data([0])) }
        }
        if let r = pendingReward { write(rewards, [r]) } else if steps > 0 { write(rewards, [Float(0)]) }
        pendingReward = nil
        frames.write(frame)
        write(actions, classes)
        var v = values, q = p
        if v.count < inputCount { v += Array(repeating: 0, count: inputCount - v.count); q += Array(repeating: false, count: inputCount - q.count) }
        write(inputs, Array(v.prefix(inputCount)))
        present.write(Data(q.prefix(inputCount).map { $0 ? 1 : 0 }))
        write(logps, [logProb ?? .nan]); write(self.values, [value ?? .nan])
        steps += 1
    }

    /// Reward for the most recent decision (adds up if called more than once).
    public func reward(_ r: Float) {
        guard steps > 0 else { return }
        pendingReward = (pendingReward ?? 0) + r
    }

    public func finish(_ meta: RLEpisodeMeta) throws {
        if steps > 0 { write(rewards, [pendingReward ?? 0]) }
        pendingReward = nil
        for h in [frames, actions, rewards, inputs, present, logps, values] + viewFiles.values.flatMap({ [$0.frames, $0.present] }) { try h.close() }
        try planFile?.close()
        var m = meta
        if !viewSizes.isEmpty { m.viewSizes = viewSizes }
        try JSONEncoder().encode(m).write(to: directory.appendingPathComponent("meta.json"))
    }

    /// Stops without keeping anything.
    public func discard() {
        for h in [frames, actions, rewards, inputs, present, logps, values] + viewFiles.values.flatMap({ [$0.frames, $0.present] }) { try? h.close() }
        try? planFile?.close()
        try? FileManager.default.removeItem(at: directory)
    }

    private func write<T>(_ h: FileHandle, _ values: [T]) {
        values.withUnsafeBufferPointer { h.write(Data(buffer: $0)) }
    }
}

/// An episode read back for training.
public struct RLEpisode: Sendable {
    public var meta: RLEpisodeMeta
    public var directory: URL
    /// Memory-mapped frames.
    public var frames: Data
    public var actions: [Int32]
    public var rewards: [Float]
    public var inputs: [Float]
    public var present: [Bool]
    /// Extra views' frames (memory-mapped, `steps × s × s × 3`) and presence, by view id.
    public var viewFrames: [String: Data] = [:]
    public var viewPresent: [String: [Bool]] = [:]
    /// The playing policy's log-probability of each sampled action and its value estimates, when
    /// every step has them (nil for episodes recorded without them: training recomputes).
    public var behaviorLogProbs: [Float]?
    public var behaviorValues: [Float]?
    /// Plan models: the rows played after each look, `steps × actPerLook × planWidth` (nil for Classic).
    public var planRows: [Float]?

    public var inputCount: Int { meta.inputSlots.count }

    public init(directory: URL) throws {
        self.directory = directory
        meta = try JSONDecoder().decode(RLEpisodeMeta.self, from: Data(contentsOf: directory.appendingPathComponent("meta.json")))
        frames = try Data(contentsOf: directory.appendingPathComponent("frames.u8"), options: .alwaysMapped)
        func read<T>(_ name: String, _: T.Type) throws -> [T] {
            let d = try Data(contentsOf: directory.appendingPathComponent(name))
            return d.withUnsafeBytes { Array($0.bindMemory(to: T.self)) }
        }
        actions = try read("actions.i32", Int32.self)
        rewards = try read("rewards.f32", Float.self)
        inputs = try read("inputs.f32", Float.self)
        present = try Data(contentsOf: directory.appendingPathComponent("present.u8")).map { $0 != 0 }
        let n = meta.steps, k = meta.inputSlots.count
        guard frames.count == n * meta.frameSize * meta.resolvedFrameHeight * 3, actions.count == n * meta.slots, rewards.count == n,
              inputs.count == n * k, present.count == n * k else {
            throw CocoaError(.fileReadCorruptFile, userInfo: [NSLocalizedDescriptionKey: "Episode \(directory.lastPathComponent) is incomplete"])
        }
        func stats(_ name: String) -> [Float]? {
            guard let v = try? read(name, Float.self), v.count == n, v.allSatisfy(\.isFinite) else { return nil }
            return v
        }
        behaviorLogProbs = stats("logp.f32")
        behaviorValues = stats("values.f32")
        if behaviorLogProbs == nil || behaviorValues == nil { behaviorLogProbs = nil; behaviorValues = nil }
        if let r = meta.actPerLook, let w = meta.planWidth, let p = try? read("plan.f32", Float.self), p.count == n * r * w { planRows = p }
        for (id, s) in meta.viewSizes ?? [:] {
            let f = try Data(contentsOf: directory.appendingPathComponent("view-\(id).u8"), options: .alwaysMapped)
            let p = try Data(contentsOf: directory.appendingPathComponent("view-\(id).present.u8")).map { $0 != 0 }
            guard f.count == n * s * s * 3, p.count == n else { continue }
            viewFrames[id] = f; viewPresent[id] = p
        }
    }
}
