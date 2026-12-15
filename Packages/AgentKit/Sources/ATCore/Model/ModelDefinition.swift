import Foundation

public enum ModelInitialization: String, Codable, CaseIterable, Hashable, Sendable {
    case p2p150M, p2p300M, blank
    public var label: String {
        switch self {
        case .p2p150M: "Pixel2Play 150M (pretrained)"
        case .p2p300M: "Pixel2Play 300M (pretrained)"
        case .blank: "Blank (train from scratch)"
        }
    }
    public var checkpointFolder: String? {
        switch self {
        case .p2p150M: "150M"
        case .p2p300M: "300M"
        case .blank: nil
        }
    }
    public var downloadBytes: Int64 {
        switch self {
        case .p2p150M: 2_198_488_343
        case .p2p300M: 3_711_005_207
        case .blank: 0
        }
    }
}

public enum LRSchedule: String, Codable, CaseIterable, Hashable, Sendable { case constant, cosine }

public enum Augmentation: String, Codable, CaseIterable, Hashable, Sendable, Identifiable {
    case spatial, color, planckian, isoNoise, translation, blur, sharpness
    public var id: String { rawValue }
    public var label: String {
        switch self {
        case .spatial: "Perspective"
        case .color: "Color jitter"
        case .planckian: "Color temperature"
        case .isoNoise: "Sensor noise"
        case .translation: "Shift"
        case .blur: "Blur"
        case .sharpness: "Sharpness"
        }
    }
}

public struct TrainingHyperparameters: Codable, Hashable, Sendable {
    public var learningRate = 1e-4
    public var weightDecay = 1e-4
    public var beta1 = 0.9
    public var beta2 = 0.999
    public var warmupSteps = 200
    public var schedule = LRSchedule.cosine
    public var minLRFactor = 0.1
    public var gradientClip = 1.0
    public var zLossWeight = 1e-4
    /// Clips per optimizer step (0 = choose automatically from memory).
    public var batchSize = 0
    public var gradientAccumulation = 1
    public var totalSteps = 4000
    public var validationFraction = 0.1
    public var validateEverySteps = 250
    public var checkpointEveryMinutes = 10.0
    public var augmentations: [Augmentation] = Augmentation.allCases
    public var augmentationStrength = 1.0
    public var instructionDropout = 0.25
    /// Fraction of past-action tokens hidden during training (in random spans). Forces the model to
    /// decide from what it sees instead of copying its previous actions (anti-copycat).
    public var historyDropout = 0.5
    public var bf16 = true
    public var seed = 0
    /// Keep a copy of the model from the validation check with the lowest held-out loss
    /// (checkpoint "best"), whether or not early stopping is on.
    public var saveBest = true
    /// Stop when the held-out loss hasn't improved for `earlyStoppingPatience` validation checks.
    public var earlyStopping = false
    public var earlyStoppingPatience = 5
    /// Learning focus: steps where a key or button goes down or up count this many times as much
    /// (1 = off). Changes are rare next to holds, so a model can score well by only copying holds.
    public var changeWeight = 1.0
    /// Each repeat of exactly the same action as the step before counts this share of the one before
    /// it (1 = off; Game-TARS used 0.5), down to 5%.
    public var repeatDecay = 1.0
    /// Extra goal: also predict the action just taken from what the frames show, on steps where the
    /// past actions are hidden (0 = off). Teaches the model to see what its inputs do.
    public var inverseDynamicsWeight = 0.0
    /// Leave out of the loss what follows the first half second of a stretch with no input at all
    /// that lasts longer than this (seconds; 0 = off).
    public var idleSeconds = 0.0
    /// Correction recordings (your fixes while the model ran, Run's correction shortcut, Test Arena
    /// corrections) are trained this many times per pass over the data (1 = like any recording).
    /// They're short and aimed exactly at the model's mistakes (RaC).
    public var correctionRepeats = 1
    /// Plans: how much the plan's later steps (after the ones Run plays before the next look) count
    /// next to the played ones (1 = all the same). Lower puts the learning where the actions are:
    /// 0.25 took Jump plans from 10% to 47% of the expert (a look every act step), Drive unchanged.
    public var planLaterWeight = 0.25
    public init() {}

    enum CodingKeys: String, CodingKey {
        case learningRate, weightDecay, beta1, beta2, warmupSteps, schedule, minLRFactor, gradientClip, zLossWeight, batchSize
        case gradientAccumulation, totalSteps, validationFraction, validateEverySteps, checkpointEveryMinutes, augmentations
        case augmentationStrength, instructionDropout, historyDropout, bf16, seed
        case saveBest, earlyStopping, earlyStoppingPatience
        case changeWeight, repeatDecay, inverseDynamicsWeight, idleSeconds, correctionRepeats, planLaterWeight
    }

    public init(from d: Decoder) throws {
        let c = try d.container(keyedBy: CodingKeys.self)
        let def = TrainingHyperparameters()
        func v<T: Decodable>(_ k: CodingKeys, _ x: T) -> T { (try? c.decodeIfPresent(T.self, forKey: k)) ?? x }
        learningRate = v(.learningRate, def.learningRate); weightDecay = v(.weightDecay, def.weightDecay)
        beta1 = v(.beta1, def.beta1); beta2 = v(.beta2, def.beta2); warmupSteps = v(.warmupSteps, def.warmupSteps)
        schedule = v(.schedule, def.schedule); minLRFactor = v(.minLRFactor, def.minLRFactor); gradientClip = v(.gradientClip, def.gradientClip)
        zLossWeight = v(.zLossWeight, def.zLossWeight); batchSize = v(.batchSize, def.batchSize)
        gradientAccumulation = v(.gradientAccumulation, def.gradientAccumulation); totalSteps = v(.totalSteps, def.totalSteps)
        validationFraction = v(.validationFraction, def.validationFraction); validateEverySteps = v(.validateEverySteps, def.validateEverySteps)
        checkpointEveryMinutes = v(.checkpointEveryMinutes, def.checkpointEveryMinutes); augmentations = v(.augmentations, def.augmentations)
        augmentationStrength = v(.augmentationStrength, def.augmentationStrength); instructionDropout = v(.instructionDropout, def.instructionDropout)
        historyDropout = v(.historyDropout, def.historyDropout); bf16 = v(.bf16, def.bf16); seed = v(.seed, def.seed)
        saveBest = v(.saveBest, def.saveBest); earlyStopping = v(.earlyStopping, def.earlyStopping)
        earlyStoppingPatience = v(.earlyStoppingPatience, def.earlyStoppingPatience)
        changeWeight = v(.changeWeight, def.changeWeight); repeatDecay = v(.repeatDecay, def.repeatDecay)
        inverseDynamicsWeight = v(.inverseDynamicsWeight, def.inverseDynamicsWeight); idleSeconds = v(.idleSeconds, def.idleSeconds)
        correctionRepeats = v(.correctionRepeats, def.correctionRepeats)
        planLaterWeight = v(.planLaterWeight, def.planLaterWeight)
    }

    /// Whether training weighs steps differently (otherwise every human step counts once).
    public var weightsSteps: Bool { changeWeight != 1 || repeatDecay != 1 }

    public static var fineTune: TrainingHyperparameters {
        var h = TrainingHyperparameters(); h.learningRate = 3e-5; h.warmupSteps = 100; return h
    }
}

/// Another model a new model starts from: its weights are copied in when training first starts
/// (whatever matches; keys matched by name), then training goes on with this model's recordings.
public struct StartingModel: Codable, Hashable, Sendable {
    public var modelID: UUID
    /// Its name when chosen (shown if the model is later deleted or renamed).
    public var name: String
    /// Its checkpoint to start from (nil = the one Run uses, else the newest).
    public var checkpoint: String?
    public init(modelID: UUID, name: String, checkpoint: String? = nil) { self.modelID = modelID; self.name = name; self.checkpoint = checkpoint }
}

/// A model the user created: its architecture, action vocabulary and training settings.
public struct ModelDefinition: Codable, Hashable, Sendable, Identifiable {
    public var id = UUID()
    public var name: String
    public var createdAt = Date()
    public var notes = ""
    public var initialization: ModelInitialization
    /// Start from another model's brain instead (blank initialization; nil = no).
    public var startFrom: StartingModel?
    public var architecture: PolicyArchitecture
    public var actions: ActionSpaceConfig
    public var training: TrainingHyperparameters
    /// Whether instructions are fed to the model (the text token); off = always "no instruction".
    public var usesInstructions = true
    /// Locked once training has started (changing it would invalidate the weights).
    public var architectureLocked = false
    public var trainedSteps = 0
    public var lastTrainedAt: Date?
    /// Checkpoint used by Run (nil = latest).
    public var activeCheckpoint: String?
    /// Library folders to train on, relative to the library root ("" = recordings directly in it).
    /// Each folder means the recordings directly inside it, so new recordings there are included
    /// automatically. nil for models saved before folders were chosen per model.
    public var dataFolders: [String]?
    /// Reinforcement learning (nil until the model is first trained in a game). Models with it have
    /// an input encoder and a value head.
    public var reinforcement: ReinforcementSettings?
    /// Whether the recordings it learned from showed the mouse pointer (most of them), so Run
    /// captures the same way. nil = not known yet (Run shows it unless the model aims an absolute
    /// pointer, which it sees as a drawn marker).
    public var recordedWithCursor: Bool?
    /// The pointer as Run should capture it.
    public var capturesCursor: Bool { recordedWithCursor ?? (actions.mouseMode != .absolute) }

    public init(name: String, initialization: ModelInitialization, architecture: PolicyArchitecture,
                actions: ActionSpaceConfig, training: TrainingHyperparameters) {
        self.name = name; self.initialization = initialization; self.architecture = architecture
        self.actions = actions; self.training = training
    }

    public var parameterCount: Int { architecture.parameterCount(actions: actions) }
    /// How RL Training learns: plan models always use good moves (PPO needs Classic hands' log-probabilities).
    public var rlMethod: RLMethod { architecture.usesPlans ? .goodMoves : (reinforcement?.hyperparameters.resolvedMethod ?? .ppo) }
    /// RL Training with "good moves": Run (and RL Training's own play) asks for good moves. The label
    /// starts at zero, so asking changes nothing until training has taught it.
    public var learnsGoodMoves: Bool { reinforcement != nil && rlMethod == .goodMoves }
    public var isTrained: Bool { trainedSteps > 0 }

    public enum Preset: String, CaseIterable, Identifiable, Sendable {
        case gameP2P150, gameP2P300, appControl, compact, medium, small, tiny
        public var id: String { rawValue }
        public var title: String {
            switch self {
            case .gameP2P150: "Game agent · P2P 150M"
            case .gameP2P300: "Game agent · P2P 300M"
            case .appControl: "App control"
            case .compact: "Compact (from scratch)"
            case .medium: "Medium · 22M (from scratch)"
            case .small: "Small · 10M (from scratch)"
            case .tiny: "Tiny · 5M (from scratch)"
            }
        }
        public var subtitle: String {
            switch self {
            case .gameP2P150: "Recommended. 183M parameters, pretrained on 8,300 h of gameplay. ~75 FPS on M3 Max."
            case .gameP2P300: "309M parameters, pretrained. More capacity, ~48 FPS, trains ~2× slower."
            case .appControl: "Full keyboard, absolute pointer, screen-text reading and typing. Starts from P2P 150M."
            case .compact: "60M parameters, blank. Fast to train; needs more recordings to play well."
            case .medium: "Same architecture, 384 wide × 6 layers. Trains quickly; a good size for a few hours of recordings."
            case .small: "Same architecture, 256 wide × 4 layers. Very fast to train and run; for simple games and small datasets."
            case .tiny: "Same architecture, 128 wide × 8 layers. The fastest; for very simple tasks."
            }
        }
    }

    /// New blank models start from what played best in the revamp's exams (docs/model-revamp-plan.md,
    /// Phase 1, 2026-12-14): no past-action tokens (best average over Jump and Drive, the most
    /// consistent between training runs, 4 tokens per step instead of 12) and 4 patch image tokens.
    /// Every setting stays editable; pretrained Pixel2Play presets keep their classic layout.
    static func revampDefaults(_ a: PolicyArchitecture) -> PolicyArchitecture {
        var a = a
        a.pastActions = .off
        a.imageTokens = 4
        a.imageTokenizer = .patches
        return a
    }

    public static func make(_ preset: Preset, name: String) -> ModelDefinition {
        switch preset {
        case .gameP2P150:
            return ModelDefinition(name: name, initialization: .p2p150M, architecture: .p2p150M, actions: .gameDefault, training: .fineTune)
        case .gameP2P300:
            return ModelDefinition(name: name, initialization: .p2p300M, architecture: .p2p300M, actions: .gameDefault, training: .fineTune)
        case .appControl:
            var a = PolicyArchitecture.p2p150M
            a.screenText = true; a.literalTyping = true
            return ModelDefinition(name: name, initialization: .p2p150M, architecture: a, actions: .appDefault, training: .fineTune)
        case .compact:
            var t = TrainingHyperparameters(); t.totalSteps = 8000
            return ModelDefinition(name: name, initialization: .blank, architecture: Self.revampDefaults(.compact60M), actions: .gameDefault, training: t)
        case .medium, .small, .tiny:
            var t = TrainingHyperparameters(); t.totalSteps = 8000
            let a: PolicyArchitecture = preset == .medium ? .medium22M : preset == .small ? .small10M : .tiny5M
            return ModelDefinition(name: name, initialization: .blank, architecture: Self.revampDefaults(a), actions: .gameDefault, training: t)
        }
    }
}

/// `<name>.atmodel/` layout.
public enum ModelPackage {
    public static let fileExtension = "atmodel"
    public static let definition = "model.json"
    public static let checkpoints = "checkpoints"
    public static let log = "training-log.jsonl"
    public static let metrics = "metrics.json"
    public static let weights = "weights.safetensors"
    public static let optimizer = "optimizer.safetensors"
    public static let state = "state.json"

    public static func read(_ url: URL) throws -> ModelDefinition {
        try RecordingIO.decoder.decode(ModelDefinition.self, from: Data(contentsOf: url.appendingPathComponent(definition)))
    }
    public static func write(_ m: ModelDefinition, to url: URL) throws {
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        try RecordingIO.encoder.encode(m).write(to: url.appendingPathComponent(definition), options: .atomic)
    }
    public static func checkpointNames(_ url: URL) -> [String] {
        let dir = url.appendingPathComponent(checkpoints)
        return ((try? FileManager.default.contentsOfDirectory(atPath: dir.path)) ?? [])
            .filter { !$0.hasPrefix(".") && FileManager.default.fileExists(atPath: dir.appendingPathComponent($0).appendingPathComponent(weights).path) }
            .sorted()
    }

    /// The saved state of a checkpoint (step, losses), if readable.
    public static func checkpointState(_ url: URL, name: String) -> CheckpointState? {
        let f = url.appendingPathComponent(checkpoints).appendingPathComponent(name).appendingPathComponent(state)
        return (try? Data(contentsOf: f)).flatMap { try? JSONDecoder().decode(CheckpointState.self, from: $0) }
    }
}

/// Saved alongside each checkpoint.
public struct CheckpointState: Codable, Hashable, Sendable {
    public var step: Int
    public var epoch: Double
    public var trainLoss: Double?
    public var validationLoss: Double?
    public var savedAt = Date()
    public var rngSeed: UInt64
    public var dataCursor: Int
    /// Behaviour training: this checkpoint's step within its run and the run's length (a run that
    /// hasn't reached its length can be resumed with its schedule and optimizer). nil for
    /// reinforcement learning and older checkpoints.
    public var runStep: Int?
    public var runSteps: Int?
    public init(step: Int, epoch: Double, trainLoss: Double?, validationLoss: Double?, rngSeed: UInt64, dataCursor: Int,
                runStep: Int? = nil, runSteps: Int? = nil) {
        self.step = step; self.epoch = epoch; self.trainLoss = trainLoss; self.validationLoss = validationLoss
        self.rngSeed = rngSeed; self.dataCursor = dataCursor; self.runStep = runStep; self.runSteps = runSteps
    }
    public static func name(step: Int) -> String { String(format: "step-%07d", step) }
}
