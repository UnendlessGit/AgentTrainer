import ATCapture
import ATCore
import ATTraining
import SwiftUI

enum SettingsSection: String, CaseIterable {
    case shortcuts = "Shortcuts", recording = "Recording", performance = "Performance", storage = "Storage", downloads = "Downloads", autoLabel = "Auto Label", permissions = "Permissions", skill = "AI Skill", about = "About"
    var symbol: String {
        switch self {
        case .shortcuts: "command"
        case .recording: "record.circle"
        case .performance: "gauge.with.dots.needle.67percent"
        case .storage: "externaldrive"
        case .downloads: "arrow.down.circle"
        case .autoLabel: "text.viewfinder"
        case .permissions: "lock.shield"
        case .skill: "sparkles"
        case .about: "info.circle"
        }
    }
}

struct SettingsView: View {
    @Bindable var app: AppModel
    @State private var permissions: [PrivacyPermission: Bool] = [:]
    @Namespace private var ns

    var body: some View {
        HStack(spacing: 0) {
            VStack(alignment: .leading, spacing: 2) {
                ForEach(SettingsSection.allCases, id: \.self) { s in
                    let on = app.settingsSection == s
                    Button { withAnimation(Theme.spring) { app.settingsSection = s } } label: {
                        HStack(spacing: 10) {
                            Image(systemName: s.symbol).font(.system(size: 13)).frame(width: 18)
                            Text(s.rawValue).font(Theme.font(14, on ? .semibold : .medium))
                            Spacer()
                        }
                        .foregroundStyle(on ? Theme.text : Theme.muted)
                        .padding(.horizontal, 12).frame(height: 38)
                        .background {
                            if on { RoundedRectangle(cornerRadius: 10, style: .continuous).fill(Theme.raised).matchedGeometryEffect(id: "sel", in: ns) }
                        }
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                }
                Spacer()
            }
            .padding(.horizontal, 14).padding(.top, 28)
            .frame(width: 240)
            .riseIn()
            Rectangle().fill(Theme.hairline).frame(width: 1)
            ScrollView {
                VStack(alignment: .leading, spacing: 22) {
                    Text(app.settingsSection.rawValue).displayStyle(42)
                    content.frame(maxWidth: 720, alignment: .leading)
                }
                .id(app.settingsSection)
                .transition(.opacity.combined(with: .offset(y: 8)))
                .padding(.horizontal, 52).padding(.vertical, 32)
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .scrollIndicators(.never)
            .animation(Theme.spring, value: app.settingsSection)
        }
        .onAppear { refreshPermissions() }
        .onReceive(Timer.publish(every: 2, on: .main, in: .common).autoconnect()) { _ in refreshPermissions() }
    }

    @ViewBuilder
    private var content: some View {
        @Bindable var settings = app.settings
        switch app.settingsSection {
        case .shortcuts:
            Rows(footer: "Shortcuts work everywhere, even in full-screen games. Click one, then press any key or mouse button, alone or with ⌘ ⌥ ⌃ ⇧.") {
                HotkeyRow(title: "Start / stop recording (saves it)", hotkey: $settings.stored.recordHotkey, conflict: settings.stored.isDuplicate(\.recordHotkey)) { app.registerHotkeys() }
                HotkeyRow(title: "Discard recording", hotkey: $settings.stored.cancelRecordingHotkey, conflict: settings.stored.isDuplicate(\.cancelRecordingHotkey)) { app.registerHotkeys() }
                HotkeyRow(title: "Start / stop the AI", hotkey: $settings.stored.runHotkey, conflict: settings.stored.isDuplicate(\.runHotkey)) { app.registerHotkeys() }
                HotkeyRow(title: "Pause / resume the AI", hotkey: $settings.stored.pauseHotkey, conflict: settings.stored.isDuplicate(\.pauseHotkey)) { app.registerHotkeys() }
                HotkeyRow(title: "Correct the AI (take over / hand back)", hotkey: $settings.stored.correctionHotkey, conflict: settings.stored.isDuplicate(\.correctionHotkey)) { app.registerHotkeys() }
                HotkeyRow(title: "Record the AI while it runs (start / stop)", hotkey: $settings.stored.recordAIHotkey, conflict: settings.stored.isDuplicate(\.recordAIHotkey)) { app.registerHotkeys() }
                HotkeyRow(title: "Trim: leave these seconds out of training (while recording)", hotkey: $settings.stored.trimHotkey, conflict: settings.stored.isDuplicate(\.trimHotkey)) { app.registerHotkeys() }
                HotkeyRow(title: "Start / stop RL Training (saves)", hotkey: $settings.stored.rlHotkey, conflict: settings.stored.isDuplicate(\.rlHotkey)) { app.registerHotkeys() }
                HotkeyRow(title: "Replay the armed recording (Library)", hotkey: $settings.stored.replayHotkey, conflict: settings.stored.isDuplicate(\.replayHotkey)) { app.registerHotkeys() }
                HotkeyRow(title: "Emergency stop", hotkey: $settings.stored.emergencyHotkey, conflict: settings.stored.isDuplicate(\.emergencyHotkey)) { app.registerHotkeys() }
            }
        case .recording:
            Rows {
                Row(title: "Countdown before recording") { NumberStepper(value: $settings.stored.countdownSeconds, range: 0 ... 10) }
            }
        case .performance:
            Rows(footer: "\(SystemInfo.chipName) · \(ProcessInfo.processInfo.physicalMemory / 1_073_741_824) GB unified memory · \(ProcessInfo.processInfo.activeProcessorCount) CPU cores") {
                LabeledSlider(title: "GPU memory limit", value: $settings.stored.mlxMemoryLimitGB, range: 8 ... 32, step: 1, format: { "\(Int($0)) GB" })
                Toggle(isOn: $settings.stored.keepGPUWarm) { Row(title: "Keep the GPU clocked up while a model runs", detail: "Without it steps can take 2–3× longer after a few seconds. Uses a little more power.") }
                Toggle(isOn: $settings.stored.inferenceQuantized) { Row(title: "8-bit weights when running", detail: "Slightly faster, tiny accuracy cost.") }
                Toggle("Pause the AI when I touch the keyboard or mouse", isOn: $settings.stored.pauseOnHumanInput)
            }
            .toggleStyle(.oled)
        case .storage:
            Rows(footer: "Changing a location doesn't move existing files; move them in Finder to keep them.") {
                PathRow(title: "Recordings library", url: app.settings.paths.libraryRoot) { u in settings.stored.libraryRoot = u.path; app.applyStorageRoots() }
                PathRow(title: "Models and checkpoints", url: app.settings.paths.modelsRoot) { u in settings.stored.modelsRoot = u.path; app.applyStorageRoots() }
                PathRow(title: "Training cache", url: app.settings.paths.cacheRoot) { u in settings.stored.cacheRoot = u.path; app.applyStorageRoots() }
                CacheRow(cacheRoot: app.settings.paths.cacheRoot, inUse: app.training.isActive || app.reinforce.isActive || app.exams.isRunning)
                Row(title: "Default locations") {
                    Button("Reset") {
                        settings.stored.libraryRoot = nil; settings.stored.modelsRoot = nil; settings.stored.cacheRoot = nil
                        app.applyStorageRoots()
                    }
                    .buttonStyle(.atSmall)
                }
            }
        case .downloads:
            Rows(title: "Pixel2Play weights") {
                ForEach(Array(app.downloads.items.values).sorted { $0.id < $1.id }) { item in
                    Row(title: item.title, detail: "\(item.expectedBytes.bytesText) · MIT") {
                        switch item.state {
                        case .done:
                            HStack(spacing: 10) {
                                Text("Downloaded").font(Theme.font(13)).foregroundStyle(Theme.live)
                                Button("Delete") { app.downloads.delete(item.id) }.buttonStyle(.atSmallDestructive)
                            }
                        case .downloading:
                            HStack(spacing: 10) {
                                ProgressView(value: item.fraction).tint(Theme.text).frame(width: 120)
                                Button("Pause") { app.downloads.pause(item.id) }.buttonStyle(.atSmall)
                            }
                        default:
                            Button("Download") { app.downloads.start(item.id) }.buttonStyle(.atSmallPrimary)
                        }
                    }
                }
            }
            Rows(title: "Language models") { LanguageDownloadsRows(app: app) }
            Rows(title: "Vision encoders", footer: "Pretrained eyes a model can use instead of Pixel2Play's stem. They run frozen: each recording is encoded once into the training cache.") { EncoderDownloadsRows(app: app) }
        case .autoLabel:
            Text("Auto Label sends frames of your recordings to a vision-language model running in a model server: Splash, LM Studio, Ollama or any server with an OpenAI-style API. Training keeps the GPU; the server does the labelling.")
                .font(Theme.font(13)).foregroundStyle(Theme.muted).fixedSize(horizontal: false, vertical: true)
            LabelServerPanel(app: app)
        case .permissions:
            HStack(spacing: 14) {
                ForEach(PrivacyPermission.allCases) { p in
                    let ok = permissions[p] == true
                    Panel {
                        VStack(alignment: .leading, spacing: 12) {
                            Image(systemName: p.symbol).font(.system(size: 20)).foregroundStyle(ok ? Theme.live : Theme.warning)
                            Text(p.title).font(Theme.font(14, .semibold))
                            if ok {
                                Text("Granted").font(Theme.font(13)).foregroundStyle(Theme.live)
                            } else {
                                Button("Grant…") { p.request(); p.openSettings() }.buttonStyle(.atSmallPrimary)
                            }
                        }
                    }
                }
            }
            Text("Permissions belong to AgentTrainer's signing identity, so they stay granted when the app is rebuilt or updated.").font(Theme.font(12)).foregroundStyle(Theme.muted)
        case .skill:
            SkillSettings()
        case .about:
            Rows {
                Row(title: "Version") { value(Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "–") }
                Row(title: "Bundle ID") { value(Bundle.main.bundleIdentifier ?? "–") }
                Row(title: "Model architecture") { value("Pixel2Play · elefant-ai/open-p2p · MIT") }
            }
        }
    }

    func value(_ s: String) -> some View { Text(s).font(Theme.font(13)).foregroundStyle(Theme.text2) }

    func refreshPermissions() { for p in PrivacyPermission.allCases { permissions[p] = p.isGranted } }
}

struct PathRow: View {
    let title: String
    let url: URL
    let choose: (URL) -> Void
    var body: some View {
        Row(title: title, detail: url.path.replacingOccurrences(of: NSHomeDirectory(), with: "~")) {
            HStack(spacing: 8) {
                Button("Choose…") {
                    let panel = NSOpenPanel()
                    panel.canChooseDirectories = true; panel.canChooseFiles = false; panel.canCreateDirectories = true
                    panel.directoryURL = url
                    if panel.runModal() == .OK, let u = panel.url { choose(u) }
                }
                .buttonStyle(.atSmall)
                Button { NSWorkspace.shared.activateFileViewerSelecting([url]) } label: { Image(systemName: "folder") }.buttonStyle(.atSmall).help("Show in Finder")
            }
        }
    }
}

/// Click, then press the new shortcut: any key or mouse button, with or without ⌘ ⌥ ⌃ ⇧.
/// A plain left click cancels (left click needs a modifier: on its own it would take every click).
struct HotkeyRow: View {
    let title: String
    @Binding var hotkey: Hotkey
    var conflict = false
    let changed: () -> Void
    @State private var recording = false
    @State private var monitor: Any?

    var body: some View {
        Row(title: title, detail: detail) {
            Button { recording ? stop() : start() } label: {
                Text(recording ? "Press a key or button…" : hotkey.display).font(Theme.font(13, .semibold)).tracking(recording ? 0 : 1).frame(minWidth: 110)
                    .foregroundStyle(conflict && !recording ? Theme.warning : Color.primary)
            }
            .buttonStyle(ATButtonStyle(kind: recording ? .primary : .secondary, height: 32))
            .animation(Theme.snappy, value: recording)
        }
        .onDisappear { stop() }
    }

    private var detail: String? {
        if recording { return "Any key or mouse button, with or without modifiers. Click without a modifier to cancel." }
        if conflict { return "Another shortcut uses this too." }
        if hotkey.mouseButton != nil { return "The click still reaches the app under the pointer." }
        if !hotkey.hasModifiers, KeyCatalog.byKeyCode[hotkey.keyCode]?.character != nil || hotkey.keyCode == 0x31 {
            return "On its own, this key does nothing else in any app while AgentTrainer is open."
        }
        return nil
    }

    func start() {
        recording = true
        HotkeyCenter.shared.paused = true
        monitor = NSEvent.addLocalMonitorForEvents(matching: [.keyDown, .leftMouseDown, .rightMouseDown, .otherMouseDown]) { e in
            let f = e.modifierFlags
            let mods = (command: f.contains(.command), shift: f.contains(.shift), option: f.contains(.option), control: f.contains(.control))
            switch e.type {
            case .keyDown:
                hotkey = Hotkey(keyCode: e.keyCode, command: mods.command, shift: mods.shift, option: mods.option, control: mods.control)
            case .leftMouseDown where !(mods.command || mods.shift || mods.option || mods.control):
                // a plain left click: cancel (and let the click through)
                stop()
                return e
            default:
                hotkey = Hotkey(keyCode: 0, command: mods.command, shift: mods.shift, option: mods.option, control: mods.control, mouseButton: e.buttonNumber)
            }
            stop()
            changed()
            return nil
        }
    }

    func stop() {
        recording = false
        HotkeyCenter.shared.paused = false
        if let m = monitor { NSEvent.removeMonitor(m) }
        monitor = nil
    }
}

enum SystemInfo {
    static var chipName: String {
        var size = 0
        sysctlbyname("machdep.cpu.brand_string", nil, &size, nil, 0)
        var buf = [CChar](repeating: 0, count: max(size, 1))
        sysctlbyname("machdep.cpu.brand_string", &buf, &size, nil, 0)
        return String(cString: buf)
    }
}

/// Settings › Storage: how big the training cache is (encoded features, frames at other sizes) and a
/// button to empty it. Recordings are never touched; whatever is needed is rebuilt the next time.
struct CacheRow: View {
    let cacheRoot: URL
    /// Training, RL Training or an exam is reading the cache: clearing waits until they finish.
    var inUse = false
    @State private var bytes: Int64?
    @State private var clearing = false
    var body: some View {
        Row(title: "Cache", detail: "Encoded features and resized frames made for training\(bytes.map { ": \($0.bytesText)" } ?? ""). Rebuilt when needed; your recordings are never touched.") {
            Button(clearing ? "Clearing…" : "Clear Cache") {
                clearing = true
                let root = cacheRoot
                Task.detached {
                    try? FeatureCache.clear(cacheRoot: root)
                    let b = FeatureCache.size(cacheRoot: root)
                    await MainActor.run { bytes = b; clearing = false }
                }
            }
            .buttonStyle(.atSmallDestructive)
            .disabled(clearing || bytes == 0 || inUse)
            .help(inUse ? "Training or an exam is using the cache: clear it when it finishes" : "Delete the cache; it is rebuilt the next time a model needs it")
        }
        .task(id: cacheRoot) {
            let root = cacheRoot
            bytes = await Task.detached { FeatureCache.size(cacheRoot: root) }.value
        }
    }
}
