import Foundation

/// The model's eyes: the vision encoder that turns a frame into features.
public enum VisionEncoderKind: String, Codable, CaseIterable, Hashable, Sendable {
    /// Pixel2Play's EfficientNet stem, trained with the model.
    case p2pStem
    /// DINOv2 ViT-S/14 (facebook/dinov2-small, Apache 2.0), frozen.
    case dinov2Small
    /// DINOv2 ViT-B/14 (facebook/dinov2-base, Apache 2.0), frozen.
    case dinov2Base
    /// DINOv3 ViT-S/16 (timm/vit_small_patch16_dinov3.lvd1689m, DINOv3 License), frozen.
    case dinov3Small

    public var label: String {
        switch self { case .p2pStem: "Pixel2Play stem" case .dinov2Small: "DINOv2 small" case .dinov2Base: "DINOv2 base" case .dinov3Small: "DINOv3 small" }
    }
    public var isViT: Bool { self != .p2pStem }
    /// Hugging Face repository and the folder it is kept in under Pretrained/hub.
    public var repository: String? {
        switch self { case .p2pStem: nil case .dinov2Small: "facebook/dinov2-small" case .dinov2Base: "facebook/dinov2-base"
        case .dinov3Small: "timm/vit_small_patch16_dinov3.lvd1689m" }
    }
    public var hubFolder: String? { repository.map { $0.replacingOccurrences(of: "/", with: "--") } }
    public var patchSize: Int { self == .dinov2Small || self == .dinov2Base ? 14 : 16 }
    public var width: Int { switch self { case .p2pStem: 112 case .dinov2Small, .dinov3Small: 384 case .dinov2Base: 768 } }
    public var layers: Int { switch self { case .p2pStem: 0 case .dinov2Small, .dinov2Base, .dinov3Small: 12 } }
    public var heads: Int { switch self { case .p2pStem: 0 case .dinov2Small, .dinov3Small: 6 case .dinov2Base: 12 } }
    /// DINOv3: rotary positions, register tokens, no query/key/value bias.
    public var isDINOv3: Bool { self == .dinov3Small }
    public var registers: Int { isDINOv3 ? 4 : 0 }
    /// Frame sizes this encoder takes (squares; multiples of the patch size).
    public var frameSizes: [Int] { switch self { case .p2pStem: [192, 256] case .dinov3Small: [192, 224, 256] default: [168, 224, 280] } }
    public var downloadBytes: Int64 { switch self { case .p2pStem: 0 case .dinov2Small: 88_249_960 case .dinov2Base: 346_345_912 case .dinov3Small: 86_362_376 } }
    public var license: String { switch self { case .p2pStem: "MIT" case .dinov3Small: "DINOv3 License" default: "Apache 2.0" } }
}

/// The shape of the frames a model sees.
/// How pretrained eyes train.
public enum EyesTraining: String, Codable, CaseIterable, Hashable, Sendable {
    /// Never change: each recording is encoded once into the cache (fast; Pixel2Play-sized models
    /// train in minutes).
    case frozen
    /// Learn with the rest at a lower rate, from the frames themselves (no cache; slower, more memory).
    case fineTune
    public var label: String { self == .frozen ? "Frozen" : "Fine-tuned" }
}

public enum FrameAspect: String, Codable, CaseIterable, Hashable, Sendable {
    /// Squashed to a square (Pixel2Play).
    case square
    /// Widescreen 16:9, like most games: nothing squashed, more pixels across.
    case wide
    public var label: String { self == .square ? "Square" : "16:9" }
}

/// How a model turns what it sees into input.
/// Plans: how the mouse path is predicted.
public enum MouseHead: String, Codable, CaseIterable, Hashable, Sendable {
    /// One smooth guess (regression): fast and steady; where you might go left or right it averages.
    case smooth
    /// Flow matching: draws a path from everything it learned you might do (8 small steps from
    /// noise). Keeps distinct options apart; a little slower.
    case flow
    public var label: String { self == .smooth ? "Smooth" : "Flow" }
}

public enum Hands: String, Codable, CaseIterable, Hashable, Sendable {
    /// Pixel2Play: one action per step, decoded slot by slot (keys, buttons, mouse bins).
    case classic
    /// Plans: each time the model looks it plans the next fraction of a second at the act rate,
    /// held or not for every key and button, and continuous mouse movement.
    case plans
    public var label: String { self == .classic ? "Classic" : "Plans" }
}

/// How a model with several image tokens makes them from the vision features.
public enum ImageTokenizerKind: String, Codable, CaseIterable, Hashable, Sendable {
    /// The feature grid cut into g × g regions, each flattened through one shared layer.
    case patches
    /// Learned queries attend over the grid's cells (Perceiver / Q-Former style).
    case attention
    public var label: String { self == .patches ? "Patches" : "Attention" }
}

/// How a model sees what it did in earlier steps (its past actions).
public enum PastActions: String, Codable, CaseIterable, Hashable, Sendable {
    /// Pixel2Play: every action slot of every earlier step is a token (8 per step).
    case classic
    /// One token per step: the step's action slots added together.
    case summary
    /// None: the model decides from what it sees (and its own memory of what it saw) only.
    case off

    public var label: String {
        switch self { case .classic: "Classic" case .summary: "Summary" case .off: "Off" }
    }
}

/// The Pixel2Play-style policy network shape. All sizes default to P2P "150M" (183M actual).
public struct PolicyArchitecture: Codable, Hashable, Sendable {
    public var width = 1024
    public var layers = 10
    public var heads = 16
    public var kvHeads = 16
    public var decoderLayers = 3
    public var decoderHeads = 8
    public var decoderSinks = 1
    public var thinkingTokens = 1
    public var dropout = 0.1
    /// Vision input (square, P2P supports 192 and 256 with the EfficientNet stem).
    public var frameSize = 192
    public var grayscale = false
    /// Control rate: one model step per 1/stepRateHz seconds.
    public var stepRateHz = 30
    /// Temporal memory in seconds; context = seconds × rate timesteps.
    public var memorySeconds = 10.0
    /// Optional per-layer attention history in timesteps (nil = full memory everywhere).
    public var historySteps: [Int]? = nil
    public var textEmbeddingDim = 768
    public var stochasticDepth = 0.2
    /// Optional language extensions (gated, zero-initialised so pretrained behaviour is unchanged).
    public var screenText = false
    public var screenTextItems = 8
    public var literalTyping = false
    public var typingBytes = 64
    /// Extra camera views (see ViewsConfig). Optional so older model files still decode.
    public var views: ViewsConfig? = nil
    /// How past actions reach the backbone (nil = classic, as in every model before this setting).
    public var pastActions: PastActions? = nil
    /// Image tokens per frame. nil or 1: Pixel2Play's single token (the stem's grid flattened
    /// through one linear layer). More: a small learned resampler turns the grid into that many
    /// tokens, so the backbone sees where things are.
    public var imageTokens: Int? = nil
    /// How several image tokens are made (nil = patches).
    public var imageTokenizer: ImageTokenizerKind? = nil
    /// Classic one-action-per-step decoding or plans (nil = classic).
    public var hands: Hands? = nil
    /// The vision encoder (nil = Pixel2Play's EfficientNet stem). Pretrained ViTs run frozen (their
    /// features cached once per recording for training) or are fine-tuned (`eyesTraining`).
    public var encoder: VisionEncoderKind? = nil
    /// Pretrained eyes: frozen and cached (nil, fast) or fine-tuned with the rest (slower, may see more).
    public var eyesTraining: EyesTraining? = nil
    /// Fine-tuned eyes learn at this share of the learning rate (nil = 0.1).
    public var eyesLearningRateScale: Double? = nil
    /// Square (nil, Pixel2Play) or 16:9 frames. `frameSize` is the width; 16:9 frames are
    /// `frameHeight` tall (rounded to whole patches).
    public var frameAspect: FrameAspect? = nil
    /// Plans: how often the model looks at a new frame (frames per second). A whole fraction of the
    /// act rate (`stepRateHz`); nil = the act rate.
    public var lookRateHz: Int? = nil
    /// Plans: how far ahead each plan reaches, in seconds (nil = 0.25).
    public var planSeconds: Double? = nil
    /// Plans: how the mouse path is made (nil = one smooth guess).
    public var mouseHead: MouseHead? = nil
    /// A labeller (nil = a normal model): it learns what was pressed this many seconds ago from the
    /// frames since, so it can guess the inputs of videos that have none (pseudo-labels). Seeing a
    /// moment of what followed is what makes the guess reliable (an inverse-dynamics model).
    public var labelDelaySeconds: Double? = nil
    public var isLabeller: Bool { usesPlans && (labelDelaySeconds ?? 0) > 0 }
    /// The labeller's delay in act steps.
    public var labelDelaySteps: Int { isLabeller ? max(1, Int(((labelDelaySeconds ?? 0) * Double(stepRateHz)).rounded())) : 0 }
    public var usesFlowMouse: Bool { usesPlans && mouseHead == .flow }

    public init() {}

    /// Model steps in memory: memory seconds at the look rate (the act rate for classic hands).
    public var contextSteps: Int { max(2, Int((memorySeconds * Double(lookRate)).rounded())) }
    public var resolvedHands: Hands { hands ?? .classic }
    public var usesPlans: Bool { resolvedHands == .plans }
    /// How often the model runs: the look rate for plans (a whole fraction of the act rate), else the act rate.
    public var lookRate: Int {
        guard usesPlans else { return stepRateHz }
        let want = max(1, min(stepRateHz, lookRateHz ?? stepRateHz))
        return Self.lookRates(act: stepRateHz).last { $0 <= want } ?? stepRateHz
    }
    /// Act steps between two looks.
    public var actStepsPerLook: Int { max(1, stepRateHz / lookRate) }
    /// Act steps each plan covers (at least until the next look).
    public var planSteps: Int { max(actStepsPerLook, Int(((planSeconds ?? 0.25) * Double(stepRateHz)).rounded())) }
    /// Look rates that divide an act rate evenly, slowest first.
    public static func lookRates(act: Int) -> [Int] { (1 ... max(1, act)).filter { act % $0 == 0 } }
    /// Labellers never see past actions: the recent inputs would give their answer away.
    public var resolvedPastActions: PastActions { isLabeller ? .off : (pastActions ?? .classic) }
    public var imageTokenCount: Int {
        let k = max(1, imageTokens ?? 1)
        // pretrained eyes pool into 1, 4 or 16 regions (a stored 9 means 4, as their eyes build it)
        guard resolvedEncoder.isViT else { return k }
        return k <= 1 ? 1 : (k < 16 ? 4 : 16)
    }
    public var usesResampler: Bool { imageTokenCount > 1 }
    public var resolvedImageTokenizer: ImageTokenizerKind { imageTokenizer ?? .patches }
    public var resolvedEncoder: VisionEncoderKind { encoder ?? .p2pStem }
    public var resolvedAspect: FrameAspect { frameAspect ?? .square }
    /// Frame width and height in pixels (16:9 heights are whole patches of the eyes' patch size).
    public var frameWidth: Int { frameSize }
    public var frameHeight: Int { frameHeight(width: frameSize) }
    /// The height this model's picture shape gives a picture `width` pixels wide.
    public func frameHeight(width: Int) -> Int {
        guard resolvedAspect == .wide else { return width }
        let p = resolvedEncoder.patchSize
        return max(p, Int((Double(width) * 9 / 16 / Double(p)).rounded()) * p)
    }
    /// The vision grid (stride-16 stem cells or ViT patches): rows × columns.
    public var gridRows: Int { frameHeight / resolvedEncoder.patchSize }
    public var gridColumns: Int { frameWidth / resolvedEncoder.patchSize }
    public var usesViT: Bool { resolvedEncoder.isViT }
    /// Pretrained eyes that learn (their weights live in checkpoints).
    public var finetunesEyes: Bool { usesViT && (eyesTraining ?? .frozen) == .fineTune }
    /// Past-action tokens per step for a model with `slots` action slots.
    public func historyTokens(slots: Int) -> Int {
        // Plans see past actions as one summary of what happened since the last look (or nothing).
        if usesPlans { return resolvedPastActions == .off ? 0 : 1 }
        switch resolvedPastActions { case .classic: return slots; case .summary: return 1; case .off: return 0 }
    }
    /// Image-type tokens per step after the text token and the first image token (the layout's
    /// "thinking" count): more image tokens, thinking tokens and camera-view tokens.
    public var imageTypeExtras: Int { imageTokenCount - 1 + perStepThinkingAndViews }
    public var headDim: Int { width / heads }
    /// Key/value heads actually used: `kvHeads` when it divides `heads`, otherwise one per query head.
    public var resolvedKVHeads: Int { kvHeads >= 1 && kvHeads <= heads && heads % kvHeads == 0 ? kvHeads : heads }
    public var decoderHeadDim: Int { width / decoderHeads }
    public var ffnHidden: Int { Self.swigluHidden(width) }
    public static func swigluHidden(_ d: Int) -> Int { 8 * ((Int(2 * (4 * d) / 3) + 7) / 8) }
    public func tokensPerStep(slots: Int) -> Int { 1 + imageTokenCount + perStepThinkingAndViews + 1 + historyTokens(slots: slots) }
    public var usesDecoderMemory: Bool { screenText || literalTyping }

    /// Approximate parameter count for display.
    public func parameterCount(actions: ActionSpaceConfig) -> Int {
        let d = width, h = ffnHidden
        let block = 3 * d * d + d * d + 2 * d * h + h * d + 4 * d
        let decBlock = block + 2 * decoderSinks * d
        let cells = (frameHeight / 16) * (frameWidth / 16)
        let g = max(1, Int(Double(imageTokenCount).squareRoot().rounded())), r = (frameWidth / 16 + g - 1) / g, rh = (frameHeight / 16 + g - 1) / g
        let several = resolvedImageTokenizer == .attention
            ? 112 * d + cells * d + imageTokenCount * d + 4 * d * d + 4 * d * d
            : 112 * r * rh * d + imageTokenCount * d
        let stem = usesViT ? 2 * resolvedEncoder.width * d + imageTokenCount * d + 2 * d
            : 850_000 + 2 * d + (usesResampler ? several : 112 * cells * d)
        let tables = (actions.keyClasses + actions.pointerClasses + actions.xClasses + actions.yClasses) * d * 2
        let tokens = d * (4 + thinkingTokens + actions.slotCount) + 768 * d + d * d + (actions.slotCount + 1) * d
        let viewTokens = (views?.mode == .tokens ? extraViews : []).reduce(0) { $0 + 112 * ($1.size / 16) * ($1.size / 16) * d + 4 * d }
        // plans: the plan head's projection, step positions and outputs (its layers take the place of
        // the classic decoder's, counted above), and a flow mouse head (~256 wide)
        let H = planSteps, A = actions.planWidth
        let planHead = usesPlans ? d * d + d + (H + 1) * d + d * A + A : 0
        let flowHead = usesFlowMouse ? (d + 1) * 256 + (2 * H + 17) * 256 + 257 * 256 + 257 * 2 * H : 0
        return layers * block + decoderLayers * decBlock + stem + tables + tokens + viewTokens + planHead + flowHead
    }

    public static var p2p150M: PolicyArchitecture { PolicyArchitecture() }
    public static var p2p300M: PolicyArchitecture { var a = PolicyArchitecture(); a.layers = 20; return a }
    /// Smaller blank models: the same Pixel2Play architecture with 64-wide attention heads.
    public static var medium22M: PolicyArchitecture { small(width: 384, layers: 6) }
    public static var small10M: PolicyArchitecture { small(width: 256, layers: 4) }
    public static var tiny5M: PolicyArchitecture { small(width: 128, layers: 8) }
    static func small(width: Int, layers: Int) -> PolicyArchitecture {
        var a = PolicyArchitecture()
        a.width = width; a.layers = layers; a.heads = width / 64; a.kvHeads = width / 64
        a.decoderLayers = 2; a.decoderHeads = max(1, width / 128)
        return a
    }

    public static var compact60M: PolicyArchitecture {
        var a = PolicyArchitecture(); a.width = 768; a.layers = 6; a.heads = 12; a.kvHeads = 12; a.decoderHeads = 6; a.decoderLayers = 2; return a
    }
}
