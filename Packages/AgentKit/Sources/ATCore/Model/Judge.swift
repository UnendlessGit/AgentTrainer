import Foundation

/// How a model's Judge learns: which recordings it studies. The Judge is a small second AI that
/// watches the game and scores each moment good, bad or neutral, learned from the good and bad
/// marks in recordings. RL Training can use its scores as rewards in any game.
public struct JudgeSettings: Codable, Hashable, Sendable {
    /// Library folders whose marked recordings it learns from; nil = the model's training folders.
    public var folders: [String]?
    /// Also see what the AI pressed (keys, buttons, mouse) over the moments it judges, not just the
    /// picture. Learned from the input in the recordings; used live with the AI's own actions.
    public var seesActions = false
    public init() {}

    enum CodingKeys: String, CodingKey { case folders, seesActions }
    public init(from d: Decoder) throws {
        let c = try d.container(keyedBy: CodingKeys.self)
        folders = try? c.decodeIfPresent([String].self, forKey: .folders)
        seesActions = (try? c.decodeIfPresent(Bool.self, forKey: .seesActions)) ?? false
    }
}

extension ActionSpaceConfig {
    /// Size of the Judge's action vector: each key and pointer event (held or not) plus the mouse.
    public var judgeFeatureCount: Int { keys.count + pointerEvents.count + 2 }

    /// One decision as the Judge sees it: 1 for each key and pointer event in it, the mouse
    /// movement (relative: signed log scale, ±1 ≈ the biggest bin) or position (absolute: -1…1).
    public func judgeFeatures(_ classes: [Int32]) -> [Float] {
        guard classes.count == slotCount else { return Array(repeating: 0, count: judgeFeatureCount) }
        let a = decode(classes) { lo, hi, _ in ((lo + hi) / 2).rounded() }
        var f = keys.map { a.keys.contains($0) ? Float(1) : 0 } + pointerEvents.map { a.pointer.contains($0) ? Float(1) : 0 }
        if !movesMouse {
            f += [0, 0]
        } else if mouseMode == .absolute {
            f += [Float(a.absX * 2 - 1), Float(a.absY * 2 - 1)]
        } else {
            func s(_ v: Double) -> Float { let u = v * mouseUnitScale; return Float((u < 0 ? -1 : 1) * log1p(abs(u)) / log1p(500)) }
            f += [s(a.dx), s(a.dy)]
        }
        return f
    }

    /// Several decisions folded into one Judge moment: anything pressed in any of them, the mouse averaged.
    public static func foldJudgeFeatures(_ list: [[Float]]) -> [Float]? {
        guard let first = list.first else { return nil }
        var out = first
        let n = first.count
        for f in list.dropFirst() where f.count == n {
            for i in 0 ..< n - 2 { out[i] = max(out[i], f[i]) }
            out[n - 2] += f[n - 2]; out[n - 1] += f[n - 1]
        }
        out[n - 2] /= Float(list.count); out[n - 1] /= Float(list.count)
        return out
    }
}

/// Where RL Training's rewards come from.
public struct RewardSettings: Codable, Hashable, Sendable {
    public enum Source: String, Codable, Sendable, CaseIterable {
        /// The game's data bar (AgentTrainerEnv): exact rewards and episodes.
        case game
        /// The Judge: works in any game, no game changes needed.
        case judge
        /// Both: the game's rewards and episodes, plus the Judge's.
        case both
        public var label: String {
            switch self {
            case .game: "Game"
            case .judge: "Judge"
            case .both: "Both"
            }
        }
        public var usesJudge: Bool { self != .game }
        public var usesBar: Bool { self != .judge }
    }

    public var source = Source.game
    /// Reward per second when the Judge is sure something good (or, negative, bad) is happening.
    public var judgeStrength = 1.0
    /// Judge only: length of each episode (there's no game to say when one ends).
    public var episodeSeconds = 30.0
    /// Judge only: key pressed between episodes to reset the game (KeyCatalog id, e.g. "r"); nil = none.
    public var resetKey: String?
    /// Seconds to wait after the reset key before the next episode starts.
    public var resetWaitSeconds = 2.0
    /// Judge only, with a reset key: end the episode early when the Judge sees something clearly bad.
    public var endOnBad = false
    /// How sure the Judge must be (bad probability) …
    public var badThreshold = 0.8
    /// … for this long.
    public var badHoldSeconds = 0.6
    public init() {}

    enum CodingKeys: String, CodingKey { case source, judgeStrength, episodeSeconds, resetKey, resetWaitSeconds, endOnBad, badThreshold, badHoldSeconds }

    public init(from d: Decoder) throws {
        let c = try d.container(keyedBy: CodingKeys.self)
        let x = RewardSettings()
        func v<T: Decodable>(_ k: CodingKeys, _ def: T) -> T { (try? c.decodeIfPresent(T.self, forKey: k)) ?? def }
        source = v(.source, x.source); judgeStrength = v(.judgeStrength, x.judgeStrength); episodeSeconds = v(.episodeSeconds, x.episodeSeconds)
        resetKey = try? c.decodeIfPresent(String.self, forKey: .resetKey)
        resetWaitSeconds = v(.resetWaitSeconds, x.resetWaitSeconds); endOnBad = v(.endOnBad, x.endOnBad)
        badThreshold = v(.badThreshold, x.badThreshold); badHoldSeconds = v(.badHoldSeconds, x.badHoldSeconds)
    }
}

/// A trained Judge, as saved in the model package (`judge/judge.json` next to `judge/weights.safetensors`).
public struct JudgeInfo: Codable, Hashable, Sendable {
    public static let folder = "judge"
    public static let file = "judge.json"
    public static let weights = "weights.safetensors"

    public var trainedAt = Date()
    /// The model checkpoint its eye (vision stem) was copied from.
    public var checkpoint: String
    public var frameSize: Int
    public var grayscale: Bool
    /// It looks at a frame every `every` decisions (of the model's rate), the last `context` of them.
    public var every: Int
    public var context: Int
    public var rateHz: Double
    /// Seen actions: the length of the action vector per moment (nil = the picture only).
    public var actionFeatures: Int?
    /// What it learned from.
    public var recordings: Int
    public var goodSeconds: Double
    public var badSeconds: Double
    public var neutralSeconds: Double
    /// Held-out check: how often it caught good and bad moments, and how often it called a neutral
    /// moment good or bad (false alarms). Nil without enough held-out moments.
    public var goodRecall: Double?
    public var badRecall: Double?
    public var falseAlarms: Double?
    public var steps: Int
    public var seconds: Double

    public init(checkpoint: String, frameSize: Int, grayscale: Bool, every: Int, context: Int, rateHz: Double, recordings: Int,
                goodSeconds: Double, badSeconds: Double, neutralSeconds: Double, steps: Int, seconds: Double) {
        self.checkpoint = checkpoint; self.frameSize = frameSize; self.grayscale = grayscale; self.every = every; self.context = context
        self.rateHz = rateHz; self.recordings = recordings; self.goodSeconds = goodSeconds; self.badSeconds = badSeconds
        self.neutralSeconds = neutralSeconds; self.steps = steps; self.seconds = seconds
    }

    public static func url(model: URL) -> URL { model.appendingPathComponent(folder, isDirectory: true) }

    public static func load(model: URL) -> JudgeInfo? {
        guard let d = try? Data(contentsOf: url(model: model).appendingPathComponent(file)) else { return nil }
        let dec = JSONDecoder(); dec.dateDecodingStrategy = .iso8601
        return try? dec.decode(JudgeInfo.self, from: d)
    }

    public func save(model: URL) throws {
        let enc = JSONEncoder(); enc.dateEncodingStrategy = .iso8601; enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        try FileManager.default.createDirectory(at: Self.url(model: model), withIntermediateDirectories: true)
        try enc.encode(self).write(to: Self.url(model: model).appendingPathComponent(Self.file), options: .atomic)
    }

    /// One number for how well it judges held-out moments (0…1), nil when it couldn't be checked.
    public var score: Double? {
        guard let g = goodRecall ?? badRecall, let b = badRecall ?? goodRecall else { return nil }
        return max(0, (g + b) / 2 - (falseAlarms ?? 0) / 2)
    }
}

/// The Judge's verdict on a moment.
public struct JudgeVerdict: Sendable, Equatable {
    public var bad: Float
    public var neutral: Float
    public var good: Float
    public init(bad: Float, neutral: Float, good: Float) { self.bad = bad; self.neutral = neutral; self.good = good }
    /// -1 (surely bad) … 1 (surely good).
    public var score: Float { good - bad }
}
