import ATCore
import ATLanguage
import Carbon.HIToolbox
import CoreGraphics
import Foundation
import Observation

/// A global shortcut: any key or mouse button, with any modifiers (or none).
struct Hotkey: Codable, Hashable {
    var keyCode: UInt16
    var command = false, shift = false, option = false, control = false
    /// A mouse button instead of a key (0 left, 1 right, 2 middle, 3+ side buttons); nil = the key.
    var mouseButton: Int?

    init(keyCode: UInt16, command: Bool = false, shift: Bool = false, option: Bool = false, control: Bool = false, mouseButton: Int? = nil) {
        self.keyCode = keyCode; self.command = command; self.shift = shift; self.option = option; self.control = control; self.mouseButton = mouseButton
    }

    var hasModifiers: Bool { command || shift || option || control }

    var display: String {
        var s = ""
        if control { s += "⌃" }
        if option { s += "⌥" }
        if shift { s += "⇧" }
        if command { s += "⌘" }
        if let b = mouseButton { return (s.isEmpty ? "" : s + " ") + Self.buttonName(b) }
        return s + (KeyCatalog.byKeyCode[keyCode]?.label.uppercased() ?? "#\(keyCode)")
    }

    static func buttonName(_ b: Int) -> String {
        switch b {
        case 0: "Left Click"
        case 1: "Right Click"
        case 2: "Middle Click"
        default: "Mouse \(b + 1)"
        }
    }

    /// How recordings and the AI's takeover detection recognise it (mouse buttons: 0x1000 + button).
    var ignoreCode: UInt16 { mouseButton.map { 0x1000 + UInt16($0) } ?? keyCode }

    var carbonModifiers: UInt32 {
        (command ? UInt32(cmdKey) : 0) | (shift ? UInt32(shiftKey) : 0) | (option ? UInt32(optionKey) : 0) | (control ? UInt32(controlKey) : 0)
    }

    var cgFlags: CGEventFlags {
        var f = CGEventFlags()
        if command { f.insert(.maskCommand) }
        if shift { f.insert(.maskShift) }
        if option { f.insert(.maskAlternate) }
        if control { f.insert(.maskControl) }
        return f
    }
}

enum HUDCorner: String, Codable, CaseIterable, Identifiable {
    case bottomRight, bottomLeft, topRight, topLeft
    var id: String { rawValue }
    var label: String {
        switch self {
        case .bottomRight: "Bottom right"
        case .bottomLeft: "Bottom left"
        case .topRight: "Top right"
        case .topLeft: "Top left"
        }
    }
}

struct HUDOptions: Codable, Hashable {
    var enabled = true
    var keyboard = true
    var mouse = true
    var vision = true
    var stats = true
    var scale = 1.0
    var opacity = 0.92
    var corner = HUDCorner.bottomRight
    /// Size of "What the model sees" in the HUD.
    var visionSize = VisionSize.medium
    /// The model's inside view (Run).
    var inside = InsideOptions()
    /// Plan models: the piano roll of what the model plans next (Run).
    var plan = true

    enum VisionSize: String, Codable, CaseIterable {
        case small, medium, large
        var points: CGFloat { switch self { case .small: 96; case .medium: 160; case .large: 228 } }
        var label: String { rawValue.capitalized }
    }

    init() {}
    init(from d: Decoder) throws {
        let c = try d.container(keyedBy: CodingKeys.self)
        let x = HUDOptions()
        enabled = (try? c.decode(Bool.self, forKey: .enabled)) ?? x.enabled
        keyboard = (try? c.decode(Bool.self, forKey: .keyboard)) ?? x.keyboard
        mouse = (try? c.decode(Bool.self, forKey: .mouse)) ?? x.mouse
        vision = (try? c.decode(Bool.self, forKey: .vision)) ?? x.vision
        stats = (try? c.decode(Bool.self, forKey: .stats)) ?? x.stats
        scale = (try? c.decode(Double.self, forKey: .scale)) ?? x.scale
        opacity = (try? c.decode(Double.self, forKey: .opacity)) ?? x.opacity
        corner = (try? c.decode(HUDCorner.self, forKey: .corner)) ?? x.corner
        visionSize = (try? c.decode(VisionSize.self, forKey: .visionSize)) ?? x.visionSize
        inside = (try? c.decode(InsideOptions.self, forKey: .inside)) ?? x.inside
        plan = (try? c.decode(Bool.self, forKey: .plan)) ?? x.plan
    }
}

/// The model's inside view in the Run HUD.
struct InsideOptions: Codable, Hashable {
    var enabled = false
    var heatmap = InsightHeatmapMode.decision
    var intents = true
    var memory = true
    var mindMap = true
    /// How strongly heatmaps are drawn over the AI's view.
    var heatOpacity = 0.7
    /// Updates per second (each costs a few ms of GPU time).
    var rate = Rate.normal

    enum Rate: String, Codable, CaseIterable {
        case calm, normal, fast
        var perSecond: Double { switch self { case .calm: 5; case .normal: 10; case .fast: 15 } }
        var label: String { switch self { case .calm: "Calm"; case .normal: "Normal"; case .fast: "Fast" } }
    }

    init() {}
    init(from d: Decoder) throws {
        let c = try d.container(keyedBy: CodingKeys.self)
        let x = InsideOptions()
        enabled = (try? c.decode(Bool.self, forKey: .enabled)) ?? x.enabled
        heatmap = (try? c.decode(InsightHeatmapMode.self, forKey: .heatmap)) ?? x.heatmap
        intents = (try? c.decode(Bool.self, forKey: .intents)) ?? x.intents
        memory = (try? c.decode(Bool.self, forKey: .memory)) ?? x.memory
        mindMap = (try? c.decode(Bool.self, forKey: .mindMap)) ?? x.mindMap
        heatOpacity = (try? c.decode(Double.self, forKey: .heatOpacity)) ?? x.heatOpacity
        rate = (try? c.decode(Rate.self, forKey: .rate)) ?? x.rate
    }
}

/// Auto Label's quality presets: each sets the advanced options below.
enum LabelQuality: String, Codable, CaseIterable, Identifiable {
    case fast, balanced, thorough
    var id: String { rawValue }
    var title: String { rawValue.capitalized }
    var note: String {
        switch self {
        case .fast: "3 wordings per instruction, one look at each clip."
        case .balanced: "5 wordings per instruction, one look at each clip."
        case .thorough: "Sharper frames and a second look that checks each instruction. About twice as slow."
        }
    }
}

/// How Auto Label works, remembered between runs.
struct LabelOptions: Codable, Hashable {
    var detail = LabelDetail.normal
    var variations = 5
    var doubleCheck = false
    var video = LabelVideoDetail.standard
    var replaceAutomatic = true
    /// Skip recordings that already have instructions.
    var onlyUnlabelled = false
    /// Recordings labelled at the same time (the server answers them side by side).
    var parallel = 2

    init() {}

    /// The preset these options match, if any.
    var quality: LabelQuality? {
        LabelQuality.allCases.first { var o = self; o.apply($0); return o == self }
    }

    mutating func apply(_ q: LabelQuality) {
        switch q {
        case .fast: variations = 3; doubleCheck = false; video = .standard
        case .balanced: variations = 5; doubleCheck = false; video = .standard
        case .thorough: variations = 5; doubleCheck = true; video = .high
        }
    }

    init(from d: Decoder) throws {
        let c = try d.container(keyedBy: CodingKeys.self)
        let x = LabelOptions()
        detail = (try? c.decode(LabelDetail.self, forKey: .detail)) ?? x.detail
        variations = (try? c.decode(Int.self, forKey: .variations)) ?? x.variations
        doubleCheck = (try? c.decode(Bool.self, forKey: .doubleCheck)) ?? x.doubleCheck
        video = (try? c.decode(LabelVideoDetail.self, forKey: .video)) ?? x.video
        replaceAutomatic = (try? c.decode(Bool.self, forKey: .replaceAutomatic)) ?? x.replaceAutomatic
        onlyUnlabelled = (try? c.decode(Bool.self, forKey: .onlyUnlabelled)) ?? x.onlyUnlabelled
        parallel = (try? c.decode(Int.self, forKey: .parallel)) ?? x.parallel
    }
}

struct StoredSettings: Codable {
    var libraryRoot: String?
    var modelsRoot: String?
    var cacheRoot: String?
    var recordHotkey = Hotkey(keyCode: 0x0F, command: true, shift: true, option: true) // ⌥⇧⌘R
    var cancelRecordingHotkey = Hotkey(keyCode: 0x07, command: true, shift: true, option: true) // ⌥⇧⌘X
    var runHotkey = Hotkey(keyCode: 0x31, command: true, shift: true, option: true) // ⌥⇧⌘Space
    var pauseHotkey = Hotkey(keyCode: 0x23, command: true, shift: true, option: true) // ⌥⇧⌘P
    var emergencyHotkey = Hotkey(keyCode: 0x35, command: true, shift: true) // ⇧⌘Esc
    /// Starts / stops replaying the recording armed in the Library.
    var replayHotkey = Hotkey(keyCode: 0x16, command: true) // ⌘6
    /// While the AI runs: take over (the AI freezes) / hand back (the AI carries on).
    var correctionHotkey = Hotkey(keyCode: 0x1A, command: true) // ⌘7
    /// Start / stop (and save) RL Training.
    var rlHotkey = Hotkey(keyCode: 0x1C, command: true) // ⌘8
    /// While recording (yourself, or the AI in Run): trim the seconds around now (left out of training).
    var trimHotkey = Hotkey(keyCode: 0x19, command: true) // ⌘9
    /// While the AI runs: start / stop recording it (saved as an ordinary recording).
    var recordAIHotkey = Hotkey(keyCode: 0x17, command: true) // ⌘5
    /// Which seconds a Trim press covers.
    var trimWindow = TrimWindow()
    /// Long recordings (yours and the AI's) are cut into parts of about this length.
    var split = SplitOptions()
    var recordHUD = HUDOptions()
    var runHUD = HUDOptions()
    var captureFPS = 60
    var captureMaxHeight = 720
    var videoQuality = 0.7
    var showsCursor = true
    var input = InputCaptureOptions()
    var countdownSeconds = 3
    /// Seconds at the start and end of each new recording left out of training (not deleted).
    var trimStartSeconds = 0.0
    var trimEndSeconds = 0.0
    var mlxMemoryLimitGB = 24.0
    var inferenceQuantized = false
    var pauseOnHumanInput = true
    var keepGPUWarm = true
    var reduceRecordingWhileTraining = true
    /// Injected mouse units per Roblox mouse pixel, measured by Elkborn's CALIBRATE MOUSE (1 = not calibrated).
    var elkbornUnitsPerPixel = 1.0
    var elkbornCalibrated = false
    /// The model server Auto Label uses (Splash, LM Studio, Ollama or another one).
    var labelServer = LabelServerConfig()
    var labelOptions = LabelOptions()
    /// Seconds a clip took in the last Auto Label run (for time estimates); nil until measured.
    var labelSecondsPerClip: Double?

    /// Every AgentTrainer shortcut: never recorded as input, never replayed, never a takeover.
    var appHotkeys: [Hotkey] { [recordHotkey, cancelRecordingHotkey, runHotkey, pauseHotkey, emergencyHotkey, replayHotkey, correctionHotkey, rlHotkey, trimHotkey, recordAIHotkey] }

    /// Whether another shortcut uses the same key or button.
    func isDuplicate(_ path: KeyPath<StoredSettings, Hotkey>) -> Bool {
        appHotkeys.filter { $0 == self[keyPath: path] }.count > 1
    }

    /// New shortcuts (absent from the saved settings) move to a free combination when their default
    /// is already used by another shortcut.
    mutating func resolveNewHotkeys(saved: Set<String>) {
        let fresh: [(String, WritableKeyPath<StoredSettings, Hotkey>)] = [("recordAIHotkey", \.recordAIHotkey), ("trimHotkey", \.trimHotkey)]
        let candidates: [Hotkey] = [0x17, 0x19, 0x1D, 0x14, 0x13, 0x12].flatMap { code in
            [Hotkey(keyCode: UInt16(code), command: true), Hotkey(keyCode: UInt16(code), command: true, option: true), Hotkey(keyCode: UInt16(code), command: true, shift: true)]
        }
        for (name, path) in fresh where !saved.contains(name) {
            // used twice: by this new shortcut and by another one
            guard appHotkeys.filter({ $0 == self[keyPath: path] }).count > 1,
                  let free = candidates.first(where: { !appHotkeys.contains($0) }) else { continue }
            self[keyPath: path] = free
        }
    }

    /// Decodes saved settings on top of the defaults, so settings added in later versions (and any
    /// that fail to decode) fall back to their defaults instead of resetting everything.
    static func decodeMerging(_ data: Data) -> StoredSettings? {
        guard let saved = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let defaultsData = try? JSONEncoder().encode(StoredSettings()),
              var merged = try? JSONSerialization.jsonObject(with: defaultsData) as? [String: Any] else { return nil }
        for (k, v) in saved { merged[k] = v }
        if let d = try? JSONSerialization.data(withJSONObject: merged), let s = try? JSONDecoder().decode(StoredSettings.self, from: d) { return s }
        // A single bad value: keep the defaults for the keys that don't decode.
        var result = merged
        for (k, v) in saved {
            var trial = merged
            trial[k] = v
            if let d = try? JSONSerialization.data(withJSONObject: trial), (try? JSONDecoder().decode(StoredSettings.self, from: d)) != nil { result[k] = v } else { result[k] = merged[k] }
        }
        guard let d = try? JSONSerialization.data(withJSONObject: result) else { return nil }
        return try? JSONDecoder().decode(StoredSettings.self, from: d)
    }
}

/// App-wide preferences, persisted in UserDefaults.
@MainActor @Observable
final class AppSettings {
    var stored: StoredSettings { didSet { save() } }

    init() {
        if let d = UserDefaults.standard.data(forKey: "settings"), var s = StoredSettings.decodeMerging(d) {
            // Shortcuts added in this version must not take a combination already in use.
            let saved = Set(((try? JSONSerialization.jsonObject(with: d)) as? [String: Any])?.keys.map { $0 } ?? [])
            s.resolveNewHotkeys(saved: saved)
            stored = s
        } else {
            stored = StoredSettings()
        }
    }

    private func save() {
        if let d = try? JSONEncoder().encode(stored) { UserDefaults.standard.set(d, forKey: "settings") }
    }

    var paths: AppPaths {
        let std = AppPaths.standard
        return AppPaths(libraryRoot: stored.libraryRoot.map { URL(fileURLWithPath: $0, isDirectory: true) } ?? std.libraryRoot,
                        modelsRoot: stored.modelsRoot.map { URL(fileURLWithPath: $0, isDirectory: true) } ?? std.modelsRoot,
                        cacheRoot: stored.cacheRoot.map { URL(fileURLWithPath: $0, isDirectory: true) } ?? std.cacheRoot,
                        pretrainedRoot: std.pretrainedRoot)
    }
}
