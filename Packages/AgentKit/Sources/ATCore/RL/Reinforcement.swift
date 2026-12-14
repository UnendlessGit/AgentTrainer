import Foundation

/// How RL Training turns rewards into a better policy.
public enum RLMethod: String, Codable, CaseIterable, Hashable, Sendable {
    /// Proximal Policy Optimization: learns from the newest episodes only (on-policy).
    case ppo
    /// Advantage-conditioned (RECAP / CFGRL style): learns from every episode played so far. The
    /// value head scores each decision; decisions that did better than expected are labelled "good",
    /// the rest "bad", and the model imitates all of them given their label. Run asks for "good".
    case goodMoves
    public var label: String { self == .ppo ? "PPO" : "Good moves" }
}

/// How a model learns from rewards (PPO). Defaults suit a model already trained on recordings;
/// `forNewModel` is bolder.
public struct RLHyperparameters: Codable, Hashable, Sendable {
    /// Decisions collected before each update (whole episodes; the last one may run over).
    public var stepsPerUpdate = 2048
    /// Passes over the collected decisions per update.
    public var epochs = 4
    public var learningRate = 1e-5
    /// PPO's step-size limit: how far one update may move the probability of any action.
    public var clip = 0.2
    /// Reward this many seconds ahead counts half as much (sets the discount per decision).
    public var rewardHalfLifeSeconds = 6.0
    /// GAE λ as a half-life in seconds: how far ahead a decision is credited with what really
    /// happened before the value estimate takes over (λ per decision follows from the rate, like
    /// the discount). nil = use `gaeLambda` per decision as it is (a custom value from before).
    public var creditHalfLifeSeconds: Double? = 1.0
    /// GAE λ per decision, used only when `creditHalfLifeSeconds` is nil.
    public var gaeLambda = 0.95
    /// Exploration bonus: keeps the policy from becoming certain too early.
    public var entropyCoefficient = 0.003
    public var valueCoefficient = 0.5
    /// How strongly the policy is kept close to the model it started from (0 = free).
    public var stayCloseCoefficient = 0.05
    /// First updates train only the value head (it starts out random and would mislead the policy).
    public var valueWarmupUpdates = 2
    /// Safety net: an update stops its passes early once the policy has moved this much (KL over
    /// the whole action, all slots together). PPO's clipping does the everyday limiting.
    public var targetKL = 0.15
    public var gradientClip = 1.0
    /// Clips of this many decisions per gradient step (0 = the model's memory length).
    public var clipLength = 0
    public var minibatchClips = 4
    /// Save a checkpoint every this many updates.
    public var saveEveryUpdates = 5
    /// PPO or "good moves" (nil = PPO, as before it was a choice).
    public var method: RLMethod? = nil
    /// Good moves: share of decisions labelled good (the best-advantage ones).
    public var goodShare = 0.3
    /// Good moves: share of clips trained without their label (the value head learns on these, and
    /// the model also learns to play without being asked).
    public var labelDropout = 0.3
    /// Good moves: how much of the newest play each update learns from, in minutes (all this model's
    /// RL sessions; older episodes are left out).
    public var episodeMemoryMinutes = 30.0
    public var resolvedMethod: RLMethod { method ?? .ppo }
    public init() {}

    /// Settings for a model that hasn't learned anything yet: faster learning, no anchor.
    public static var forNewModel: RLHyperparameters {
        var h = RLHyperparameters()
        h.learningRate = 1e-4
        h.stayCloseCoefficient = 0
        h.valueWarmupUpdates = 0
        h.entropyCoefficient = 0.01
        return h
    }

    /// Discount per decision at `rate` decisions per second.
    public func gamma(rate: Int) -> Double {
        pow(0.5, 1 / max(0.1, rewardHalfLifeSeconds * Double(rate)))
    }

    /// GAE λ per decision at `rate` decisions per second. A fixed λ = 0.95 at 30 Hz only looked
    /// ~0.6 s ahead before trusting the value estimate.
    public func lambda(rate: Int) -> Double {
        guard let s = creditHalfLifeSeconds else { return gaeLambda }
        return pow(0.5, 1 / max(0.1, s * Double(rate)))
    }

    enum CodingKeys: String, CodingKey {
        case stepsPerUpdate, epochs, learningRate, clip, rewardHalfLifeSeconds, gaeLambda, creditHalfLifeSeconds, entropyCoefficient, valueCoefficient
        case stayCloseCoefficient, valueWarmupUpdates, targetKL, gradientClip, clipLength, minibatchClips, saveEveryUpdates
        case method, goodShare, labelDropout, episodeMemoryMinutes
    }

    public init(from d: Decoder) throws {
        let c = try d.container(keyedBy: CodingKeys.self)
        let x = RLHyperparameters()
        func v<T: Decodable>(_ k: CodingKeys, _ def: T) -> T { (try? c.decodeIfPresent(T.self, forKey: k)) ?? def }
        stepsPerUpdate = v(.stepsPerUpdate, x.stepsPerUpdate); epochs = v(.epochs, x.epochs); learningRate = v(.learningRate, x.learningRate)
        clip = v(.clip, x.clip); rewardHalfLifeSeconds = v(.rewardHalfLifeSeconds, x.rewardHalfLifeSeconds); gaeLambda = v(.gaeLambda, x.gaeLambda)
        // Settings from before the half-life: the old default λ (0.95) becomes the new default
        // half-life; a λ someone chose stays as it is.
        if c.contains(.creditHalfLifeSeconds) {
            creditHalfLifeSeconds = try? c.decodeIfPresent(Double.self, forKey: .creditHalfLifeSeconds)
        } else {
            creditHalfLifeSeconds = abs(gaeLambda - 0.95) < 1e-9 ? x.creditHalfLifeSeconds : nil
        }
        entropyCoefficient = v(.entropyCoefficient, x.entropyCoefficient); valueCoefficient = v(.valueCoefficient, x.valueCoefficient)
        stayCloseCoefficient = v(.stayCloseCoefficient, x.stayCloseCoefficient); valueWarmupUpdates = v(.valueWarmupUpdates, x.valueWarmupUpdates)
        targetKL = v(.targetKL, x.targetKL); gradientClip = v(.gradientClip, x.gradientClip); clipLength = v(.clipLength, x.clipLength)
        minibatchClips = v(.minibatchClips, x.minibatchClips); saveEveryUpdates = v(.saveEveryUpdates, x.saveEveryUpdates)
        method = try? c.decodeIfPresent(RLMethod.self, forKey: .method)
        goodShare = v(.goodShare, x.goodShare); labelDropout = v(.labelDropout, x.labelDropout)
        episodeMemoryMinutes = v(.episodeMemoryMinutes, x.episodeMemoryMinutes)
    }
}

/// A model's reinforcement-learning state: the inputs it knows and how it learns.
public struct ReinforcementSettings: Codable, Hashable, Sendable {
    /// Input slots the model has. Inputs are matched by name, so environments can add, drop or
    /// reorder them; each name keeps its slot for good.
    public static let inputSlots = 256

    /// Every input name the model has seen, in slot order (append-only).
    public var inputNames: [String] = []
    public var hyperparameters = RLHyperparameters()
    /// Updates and episodes so far, over all sessions.
    public var updates = 0
    public var episodes = 0
    /// Average episode reward of the best batch so far, and the update whose weights played it
    /// (saved as checkpoint "rl-best"; 0 = the starting weights).
    public var bestReward: Double?
    public var bestUpdate: Int?
    /// What "best" compares: the batch's mean reward minus its standard error, so a few lucky
    /// episodes don't win. nil = nothing comparable yet (older models compared raw means).
    public var bestScore: Double?
    /// How much of the returns the playing value head explained at the last update (extends the
    /// value warm-up while it's still poor).
    public var lastExplainedVariance: Double?
    /// Rewards are divided by this before learning (running spread of discounted returns), so the
    /// value head sees similar numbers whatever scale the game's rewards use.
    public var rewardScale: Double?
    public var rewardScaleSamples = 0
    public init() {}

    /// Slot for each name, adding new names (nil once all slots are taken).
    public mutating func slots(for names: [String]) -> [Int?] {
        names.map { name in
            if let i = inputNames.firstIndex(of: name) { return i }
            guard inputNames.count < Self.inputSlots else { return nil }
            inputNames.append(name)
            return inputNames.count - 1
        }
    }

    enum CodingKeys: String, CodingKey { case inputNames, hyperparameters, updates, episodes, bestReward, bestUpdate, bestScore, lastExplainedVariance, rewardScale, rewardScaleSamples }

    public init(from d: Decoder) throws {
        let c = try d.container(keyedBy: CodingKeys.self)
        inputNames = (try? c.decodeIfPresent([String].self, forKey: .inputNames)) ?? []
        hyperparameters = (try? c.decodeIfPresent(RLHyperparameters.self, forKey: .hyperparameters)) ?? RLHyperparameters()
        updates = (try? c.decodeIfPresent(Int.self, forKey: .updates)) ?? 0
        episodes = (try? c.decodeIfPresent(Int.self, forKey: .episodes)) ?? 0
        bestReward = try? c.decodeIfPresent(Double.self, forKey: .bestReward)
        bestUpdate = try? c.decodeIfPresent(Int.self, forKey: .bestUpdate)
        bestScore = try? c.decodeIfPresent(Double.self, forKey: .bestScore)
        lastExplainedVariance = try? c.decodeIfPresent(Double.self, forKey: .lastExplainedVariance)
        rewardScale = try? c.decodeIfPresent(Double.self, forKey: .rewardScale)
        rewardScaleSamples = (try? c.decodeIfPresent(Int.self, forKey: .rewardScaleSamples)) ?? 0
    }
}

/// Checkpoint names used by reinforcement learning.
public enum RLCheckpoints {
    /// The checkpoint with the best average episode reward.
    public static let best = "rl-best"
}

/// Starts reinforcement learning for a model in the engine. The engine keeps the model loaded and
/// updates it whenever the app sends a batch of episodes (`EngineService.control`, command
/// `rl-update` followed by a JSON `RLUpdateRequest`), until it's told to stop.
public struct RLSessionRequest: Codable, Sendable {
    public var jobID = UUID()
    public var modelURL: URL
    public var sessionDirectory: URL
    public var pretrainedRoot: URL
    public var memoryLimitGB: Double
    /// Weights to start from (nil: the model's active checkpoint, else its newest, else its starting point).
    public var startCheckpoint: String?
    public init(modelURL: URL, sessionDirectory: URL, pretrainedRoot: URL, memoryLimitGB: Double, startCheckpoint: String? = nil) {
        self.modelURL = modelURL; self.sessionDirectory = sessionDirectory; self.pretrainedRoot = pretrainedRoot
        self.memoryLimitGB = memoryLimitGB; self.startCheckpoint = startCheckpoint
    }
}

/// One update: the episodes collected since the last one.
public struct RLUpdateRequest: Codable, Sendable {
    public var episodes: [URL]
    public init(episodes: [URL]) { self.episodes = episodes }
}

/// What one update did.
public struct RLUpdateStats: Codable, Sendable, Equatable {
    /// Update number over the model's whole life.
    public var update: Int
    public var episodes: Int
    public var steps: Int
    /// Average reward and length of the episodes it learned from.
    public var meanReward: Double
    public var meanSeconds: Double
    public var bestReward: Double?
    public var bestUpdate: Int?
    public var isBest: Bool
    public var policyLoss: Double
    public var valueLoss: Double
    public var entropy: Double
    /// How far the policy moved in this update (KL), and the share of decisions PPO had to clip.
    public var kl: Double
    public var clipFraction: Double
    /// How much of the returns the value head explains (1 = all, 0 = no better than the average).
    public var explainedVariance: Double
    /// How far the policy is from the model it started from (KL).
    public var klFromStart: Double?
    public var epochs: Int
    public var seconds: Double
    public var valueWarmup: Bool
    /// Weights to load for the next episodes.
    public var weights: URL
    /// Checkpoint written by this update, if any.
    public var checkpoint: String?
    public init(update: Int, episodes: Int, steps: Int, meanReward: Double, meanSeconds: Double, bestReward: Double?, bestUpdate: Int?, isBest: Bool,
                policyLoss: Double, valueLoss: Double, entropy: Double, kl: Double, clipFraction: Double, explainedVariance: Double,
                klFromStart: Double?, epochs: Int, seconds: Double, valueWarmup: Bool, weights: URL, checkpoint: String?) {
        self.update = update; self.episodes = episodes; self.steps = steps; self.meanReward = meanReward; self.meanSeconds = meanSeconds
        self.bestReward = bestReward; self.bestUpdate = bestUpdate; self.isBest = isBest; self.policyLoss = policyLoss; self.valueLoss = valueLoss
        self.entropy = entropy; self.kl = kl; self.clipFraction = clipFraction; self.explainedVariance = explainedVariance; self.klFromStart = klFromStart
        self.epochs = epochs; self.seconds = seconds; self.valueWarmup = valueWarmup; self.weights = weights; self.checkpoint = checkpoint
    }
}
