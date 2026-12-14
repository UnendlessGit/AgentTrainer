import Foundation

/// What a model is examined on.
public enum ExamKind: Codable, Hashable, Sendable {
    /// Closed-loop in a built-in Test Arena game (`ArenaGame.Mode` raw value) under a version of its
    /// rules (`ArenaGame.Mode.rulesVersion`; nil = 1). Different rules never share a leaderboard.
    case arena(mode: String, version: Int? = nil)
    /// Closed-loop in a real game with an AgentTrainer data bar (episodes, reward, end reasons).
    case game(name: String)
    /// Offline: held-out recordings from Library folders (relative folder keys), never modified.
    case recordings(folders: [String])

    public var isClosedLoop: Bool { if case .recordings = self { false } else { true } }

    /// Groups results that can be compared on one leaderboard.
    public var key: String {
        switch self {
        case .arena(let m, let v): "arena/\(m)/v\(v ?? 1)"
        case .game(let n): "game/\(n.lowercased())"
        case .recordings(let f): "recordings/\(f.sorted().joined(separator: "+"))"
        }
    }
}

/// How an exam is run. Everything is a setting; these are only defaults.
public struct ExamSettings: Codable, Hashable, Sendable {
    /// Episodes played (closed-loop exams).
    public var episodes = 10
    /// Length of each episode in seconds (arena: fixed length; games: the game decides, this is a cap).
    public var seconds = 60.0
    /// Sampling temperature while playing.
    public var temperature = 1.0
    /// First episode seed (arena); episode i uses `seed + i`, so every model meets the same games.
    public var seed: UInt64 = 50_000
    /// Feed the model its own past actions (off by default, like Run).
    public var useActionHistory = false
    /// Offline exams: most clips scored (spread evenly over the held-out recordings).
    public var maxClips = 64
    public init() {}

    enum CodingKeys: String, CodingKey { case episodes, seconds, temperature, seed, useActionHistory, maxClips }

    public init(from d: Decoder) throws {
        let c = try d.container(keyedBy: CodingKeys.self)
        let x = ExamSettings()
        func v<T: Decodable>(_ k: CodingKeys, _ def: T) -> T { (try? c.decodeIfPresent(T.self, forKey: k)) ?? def }
        episodes = v(.episodes, x.episodes); seconds = v(.seconds, x.seconds); temperature = v(.temperature, x.temperature)
        seed = v(.seed, x.seed); useActionHistory = v(.useActionHistory, x.useActionHistory); maxClips = v(.maxClips, x.maxClips)
    }
}

/// One closed-loop episode.
public struct ExamEpisode: Codable, Hashable, Sendable {
    public var seed: UInt64?
    /// Arena: goals reached. Game: total reward.
    public var score: Double
    /// Arena: crashes, falls, wrong targets. Game: 1 when the episode ended in failure.
    public var failures: Int
    /// Arena only: what the scripted expert and random input scored on the same seed.
    public var expertScore: Double?
    public var randomScore: Double?
    public var steps: Int
    public var seconds: Double
    /// Game exams: how the episode ended ("success", "failure", "time up").
    public var endReason: String?
    public init(seed: UInt64? = nil, score: Double, failures: Int, expertScore: Double? = nil, randomScore: Double? = nil,
                steps: Int, seconds: Double, endReason: String? = nil) {
        self.seed = seed; self.score = score; self.failures = failures; self.expertScore = expertScore; self.randomScore = randomScore
        self.steps = steps; self.seconds = seconds; self.endReason = endReason
    }

    /// 0 = random input, 1 = the expert (arena only).
    public var relativeToExpert: Double? {
        guard let e = expertScore, let r = randomScore, e > r else { return nil }
        return (score - r) / (e - r)
    }
}

/// One exam of one checkpoint, as stored in the model's `exams.jsonl`.
public struct ExamRecord: Codable, Hashable, Sendable, Identifiable {
    public var id = UUID()
    public var date = Date()
    public var modelID: UUID
    public var modelName: String
    public var checkpoint: String
    /// The model's overall training step at that checkpoint, when known.
    public var checkpointStep: Int?
    public var kind: ExamKind
    public var settings: ExamSettings
    public var episodes: [ExamEpisode] = []
    /// Offline exams: the held-out metrics.
    public var offline: ValidationMetrics?
    /// Offline exams: the recordings scored (file names), so results can be compared fairly.
    public var heldOut: [String]?
    /// Mean model step time while playing (ms).
    public var msPerStep: Double?
    public var note: String?

    public init(modelID: UUID, modelName: String, checkpoint: String, checkpointStep: Int?, kind: ExamKind, settings: ExamSettings) {
        self.modelID = modelID; self.modelName = modelName; self.checkpoint = checkpoint; self.checkpointStep = checkpointStep
        self.kind = kind; self.settings = settings
    }

    public var meanScore: Double { Self.mean(episodes.map(\.score)) }
    public var scoreStandardError: Double { Self.standardError(episodes.map(\.score)) }
    public var meanFailures: Double { Self.mean(episodes.map { Double($0.failures) }) }
    public var successRate: Double? {
        let ends = episodes.compactMap(\.endReason)
        return ends.isEmpty ? nil : Double(ends.filter { $0 == "success" }.count) / Double(ends.count)
    }
    /// Mean of the per-episode "share of the expert" (arena only).
    public var relativeToExpert: Double? {
        let r = episodes.compactMap(\.relativeToExpert)
        return r.isEmpty ? nil : Self.mean(r)
    }
    public var relativeStandardError: Double? {
        let r = episodes.compactMap(\.relativeToExpert)
        return r.isEmpty ? nil : Self.standardError(r)
    }

    /// The number the leaderboard sorts by (higher is better): share of the expert (arena), mean
    /// reward (game), or the held-out loss averaged with and without past actions, negated (offline).
    public var headline: Double? {
        switch kind {
        case .arena: return relativeToExpert ?? meanScore
        case .game: return episodes.isEmpty ? nil : meanScore
        case .recordings:
            guard let o = offline, let loss = o.loss else { return nil }
            // (loss + loss with past actions hidden) / 2, as "best" in training compares it
            return -(loss + (o.historyReliance ?? 0) / 2)
        }
    }

    static func mean(_ x: [Double]) -> Double { x.isEmpty ? 0 : x.reduce(0, +) / Double(x.count) }
    static func standardError(_ x: [Double]) -> Double {
        guard x.count > 1 else { return 0 }
        let m = mean(x)
        let v = x.map { ($0 - m) * ($0 - m) }.reduce(0, +) / Double(x.count - 1)
        return (v / Double(x.count)).squareRoot()
    }
}

/// The exam history of a model: `<model>.atmodel/exams.jsonl`, one JSON record per line (append-only).
public enum ExamLog {
    public static let file = "exams.jsonl"

    public static func append(_ r: ExamRecord, model url: URL) throws {
        let f = url.appendingPathComponent(file)
        var line = try RecordingIO.encoder.withoutPrettyPrinting().encode(r)
        line.append(0x0A)
        if let h = try? FileHandle(forWritingTo: f) {
            defer { try? h.close() }
            try h.seekToEnd()
            try h.write(contentsOf: line)
        } else {
            try line.write(to: f, options: .atomic)
        }
    }

    public static func read(model url: URL) -> [ExamRecord] {
        guard let d = try? Data(contentsOf: url.appendingPathComponent(file)) else { return [] }
        return d.split(separator: 0x0A).compactMap { try? RecordingIO.decoder.decode(ExamRecord.self, from: Data($0)) }
    }

    /// Removes one record (the file is rewritten without it).
    public static func remove(_ id: UUID, model url: URL) throws {
        let kept = read(model: url).filter { $0.id != id }
        var out = Data()
        for r in kept { out.append(try RecordingIO.encoder.withoutPrettyPrinting().encode(r)); out.append(0x0A) }
        try out.write(to: url.appendingPathComponent(file), options: .atomic)
    }
}

extension JSONEncoder {
    /// A copy of this encoder that writes one line (for JSON Lines files).
    func withoutPrettyPrinting() -> JSONEncoder {
        let e = JSONEncoder()
        e.dateEncodingStrategy = dateEncodingStrategy
        e.keyEncodingStrategy = keyEncodingStrategy
        e.outputFormatting = outputFormatting.subtracting(.prettyPrinted)
        return e
    }
}

/// Which recordings training learns from and which it holds out. Shared by the app, the training
/// engine's callers and the exams, so an offline exam scores exactly the recordings a model never
/// trained on. By recording, never by frame; stable when recordings are added (ranked by a hash of
/// the file name).
public enum TrainingSplit {
    public static func split(_ urls: [URL], fraction: Double, seed: Int) -> (train: [URL], validation: [URL]) {
        guard fraction > 0, urls.count >= 2 else { return (urls, []) }
        let sorted = urls.sorted { $0.lastPathComponent < $1.lastPathComponent }
        let n = max(1, Int((Double(urls.count) * fraction).rounded()))
        let ranked = sorted.sorted { stableHash($0.lastPathComponent, seed) < stableHash($1.lastPathComponent, seed) }
        let val = Set(ranked.prefix(n))
        return (sorted.filter { !val.contains($0) }, sorted.filter { val.contains($0) })
    }

    public static func stableHash(_ s: String, _ seed: Int) -> UInt64 {
        var h: UInt64 = 1_469_598_103_934_665_603 &+ UInt64(bitPattern: Int64(seed))
        for b in s.utf8 { h = (h ^ UInt64(b)) &* 1_099_511_628_211 }
        return h
    }

    /// Recordings of `folder` an offline exam scores for a model:
    /// - trained on that folder: the ones its training held out (the split is redone over all of
    ///   the model's folders exactly as training did it), so none of them were learned from;
    /// - not trained on it: the folder's default held-out share (10%, seed 0), so models that never
    ///   saw the folder are compared on the same recordings as a fresh model would hold out.
    public static func examRecordings(folder: [URL], modelFolders: [URL]?, fraction: Double, seed: Int) -> [URL] {
        if let all = modelFolders, !all.isEmpty, Set(folder).isSubset(of: Set(all)) {
            let held = Set(split(all, fraction: fraction, seed: seed).validation)
            return folder.filter { held.contains($0) }.sorted { $0.lastPathComponent < $1.lastPathComponent }
        }
        return split(folder, fraction: 0.1, seed: 0).validation
    }
}
