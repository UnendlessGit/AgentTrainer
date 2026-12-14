import ATCapture
import ATCore
import SwiftUI

struct RecordingsView: View {
    static func trimText(_ v: Double) -> String { v == 0 ? "off" : v == v.rounded() ? "\(Int(v)) s" : String(format: "%.1f s", v) }
    @Bindable var app: AppModel

    var body: some View {
        @Bindable var settings = app.settings
        @Bindable var rec = app.recorder
        HStack(alignment: .top, spacing: 32) {
            stage(rec).riseIn()
            ScrollView {
                VStack(alignment: .leading, spacing: 22) {
                    targets(rec)
                    Rows(title: "Capture") {
                        Row(title: "Save to") {
                            Picker("", selection: $rec.destination) {
                                ForEach(app.library.flatFolders, id: \.url) { f in Text(String(repeating: "   ", count: f.depth) + f.name).tag(f.url) }
                            }
                            .labelsHidden().fixedSize()
                        }
                        Row(title: "Resolution") {
                            Picker("", selection: $settings.stored.captureMaxHeight) {
                                Text("480p").tag(480); Text("720p").tag(720); Text("1080p").tag(1080); Text("1440p").tag(1440)
                            }
                            .labelsHidden().fixedSize()
                        }
                        Row(title: "Frame rate") { Segmented(options: [(30, "30"), (60, "60 fps")], selection: $settings.stored.captureFPS, compact: true) }
                        Row(title: "Task") {
                            TextField("e.g. Drive to the gas station", text: $rec.task)
                                .textFieldStyle(.plain).multilineTextAlignment(.trailing).font(Theme.font(14)).frame(maxWidth: 220)
                        }
                        Row(title: "Name") {
                            TextField("Automatic", text: $rec.name)
                                .textFieldStyle(.plain).multilineTextAlignment(.trailing).font(Theme.font(14)).frame(maxWidth: 220)
                        }
                    }
                    .disabled(rec.isBusy)
                    Rows(title: "Trim", footer: "Leaves the first and last seconds of each new recording out of training, e.g. switching to the game and pressing the stop shortcut. Nothing is cut: the video stays whole, and you can change or remove the trim later in the Library under Left out of training.") {
                        LabeledSlider(title: "Trim start", value: $settings.stored.trimStartSeconds, range: 0 ... 10, step: 0.5, format: Self.trimText)
                        LabeledSlider(title: "Trim end", value: $settings.stored.trimEndSeconds, range: 0 ... 10, step: 0.5, format: Self.trimText)
                    }
                    .disabled(rec.isBusy)
                    TrimRows(settings: settings)
                    SplitRows(settings: settings)
                    Rows(title: "Input", footer: "Only events while the recorded window is in front are kept when that option is on.") {
                        Toggle("Keyboard", isOn: $settings.stored.input.keyboard)
                        Toggle("Mouse movement", isOn: $settings.stored.input.mouseMovement)
                        Toggle("Mouse buttons", isOn: $settings.stored.input.mouseButtons)
                        Toggle("Scrolling", isOn: $settings.stored.input.scroll)
                        Toggle("Only while the window is in front", isOn: $settings.stored.input.onlyWhenTargetFocused)
                    }
                    .toggleStyle(.oled)
                    .disabled(rec.isBusy)
                    Rows(title: "Video") {
                        Toggle("Show the mouse pointer", isOn: $settings.stored.showsCursor).toggleStyle(.oled)
                        LabeledSlider(title: "Quality", value: $settings.stored.videoQuality, range: 0.1 ... 1, format: { "\(Int($0 * 100))%" })
                    }
                    .disabled(rec.isBusy)
                    elkborn(rec)
                    HUDRows(title: "Recording HUD", options: $settings.stored.recordHUD, showsVision: false)
                }
                .padding(.bottom, 32)
            }
            .scrollIndicators(.never)
            .frame(width: 380)
            .riseIn(0.08)
        }
        .padding([.horizontal, .top], 32)
        .task { if rec.targets.isEmpty { await rec.refreshTargets() } }
        .task(id: rec.selectedTargetID) {
            rec.preview = nil
            await rec.runPreview { [weak rec] in rec?.phase == .idle }
        }
        .onAppear { if !app.library.flatFolders.contains(where: { $0.url == rec.destination }) { rec.destination = app.library.fs.root } }
    }

    // MARK: Stage: preview, record controls, live numbers

    func stage(_ rec: RecorderController) -> some View {
        VStack(alignment: .leading, spacing: 22) {
            HStack(alignment: .firstTextBaseline) {
                Text(title(rec)).displayStyle(48).contentTransition(.opacity)
                Spacer()
                if let s = rec.plannedSettings {
                    Text(verbatim: "\(rec.selectedTarget?.name ?? "") · \(s.width) × \(s.height) · \(s.fps) fps").font(Theme.font(13)).foregroundStyle(Theme.muted).lineLimit(1)
                }
            }
            if let e = rec.errorMessage { InlineError(message: e) }
            preview(rec)
            HStack(alignment: .center, spacing: 20) {
                recordButton(rec)
                Text("Save \(app.settings.stored.recordHotkey.display) · Discard \(app.settings.stored.cancelRecordingHotkey.display)")
                    .font(Theme.font(12.5)).foregroundStyle(Theme.muted)
                Spacer()
                HStack(spacing: 36) {
                    stat(rec.stats.elapsed.durationText, "time")
                    stat("\(rec.stats.frames)", "frames")
                    stat("\(rec.stats.droppedFrames)", "dropped", color: rec.stats.droppedFrames > 0 ? Theme.warning : Theme.text)
                    stat("\(rec.stats.events)", "input events")
                    stat(rec.stats.frames > 0 ? String(format: "%.0f", rec.stats.averageFPS) : "–", "fps")
                }
            }
            HStack(spacing: 16) {
                TrimStrip(count: rec.trimCount, settings: app.settings.stored, active: rec.phase == .recording)
                Spacer(minLength: 12)
                splitStatus
            }
            .padding(.bottom, 32)
        }
        .frame(maxWidth: .infinity)
        .animation(Theme.spring, value: rec.phase)
    }

    func preview(_ rec: RecorderController) -> some View {
        ZStack(alignment: .topLeading) {
            RoundedRectangle(cornerRadius: 20, style: .continuous).fill(Theme.surface)
            if let id = rec.selectedTargetID, let img = rec.preview ?? rec.thumbnails[id] {
                Image(nsImage: img).resizable().aspectRatio(contentMode: .fit)
                    .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                    .padding(18)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                VStack(spacing: 10) {
                    Image(systemName: "macwindow").font(.system(size: 34, weight: .light)).foregroundStyle(Theme.faint)
                    Text(rec.targets.isEmpty ? "Open the game or app, then refresh the list" : "Choose what to record").font(Theme.font(13)).foregroundStyle(Theme.muted)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
            if rec.phase == .recording {
                HStack(spacing: 8) { LiveDot(color: Theme.danger); Text("REC").font(Theme.font(12, .bold)).tracking(0.8) }
                    .foregroundStyle(Theme.dangerText)
                    .padding(.horizontal, 12).padding(.vertical, 6)
                    .background(Theme.danger.opacity(0.18), in: RoundedRectangle(cornerRadius: 8, style: .continuous))
                    .padding(18)
                    .transition(.opacity.combined(with: .scale(scale: 0.9, anchor: .topLeading)))
            }
            if case .countdown(let n) = rec.phase {
                Text("\(n)").displayStyle(120).frame(maxWidth: .infinity, maxHeight: .infinity)
                    .background(.black.opacity(0.55), in: RoundedRectangle(cornerRadius: 20, style: .continuous))
                    .contentTransition(.numericText(countsDown: true))
                    .transition(.opacity)
            }
        }
        .overlay(RoundedRectangle(cornerRadius: 20, style: .continuous).strokeBorder(rec.phase == .recording ? Theme.danger.opacity(0.5) : Theme.hairline, lineWidth: rec.phase == .recording ? 1.5 : 1))
    }

    /// Splitting a just-saved recording into parts (or how the next one will be split).
    @ViewBuilder private var splitStatus: some View {
        let lib = app.library
        if let (url, p) = lib.splitting.first {
            HStack(spacing: 8) {
                ProgressView(value: p).tint(Theme.accent).frame(width: 90)
                Text("Splitting \((try? RecordingIO.readMeta(url).name) ?? "the recording")…").font(Theme.font(12)).foregroundStyle(Theme.text2).lineLimit(1)
            }
            .transition(.opacity)
        } else if let m = lib.splitMessage {
            Label(m, systemImage: "scissors").font(Theme.font(12)).foregroundStyle(Theme.text2).lineLimit(1).transition(.opacity)
        } else if app.settings.stored.split.enabled {
            Label("Splits into parts of about \(String(format: "%g", app.settings.stored.split.minutes)) min", systemImage: "scissors")
                .font(Theme.font(12)).foregroundStyle(Theme.muted).lineLimit(1)
        }
    }

    func recordButton(_ rec: RecorderController) -> some View {
        Button { Task { await rec.toggle() } } label: {
            switch rec.phase {
            case .idle: Label("Record", systemImage: "record.circle")
            case .countdown: Label("Cancel", systemImage: "xmark")
            case .recording: Label("Stop and save", systemImage: "stop.fill")
            case .saving: Label("Saving…", systemImage: "arrow.down.circle")
            }
        }
        .buttonStyle(rec.phase == .recording ? ATButtonStyle.atDestructive : ATButtonStyle.atPrimary)
        .help("Start or stop and save (\(app.settings.stored.recordHotkey.display))")
        .disabled(rec.phase == .saving || (rec.phase == .idle && rec.selectedTarget == nil) || rec.elkbornMode != .off)
    }

    // MARK: Elkborn replays

    /// Training data from Elkborn: stored time trial runs replayed in the game and recorded here.
    func elkborn(_ rec: RecorderController) -> some View {
        let s = app.settings.stored
        return Rows(title: "Elkborn replays", footer: "Record stored Elkborn time trial runs as training data. Select the Roblox window, press Listen, then RECORD or PLAYLIST in Elkborn's Extras › Training Data. Each replay is saved to the folder chosen under Save to, with the run's own inputs, on your keybinds, and the timecode corner blacked out.") {
            Row(title: rec.elkbornMode == .listening ? "Listening" : "Listen for replays", detail: rec.elkbornMode == .listening ? "\(rec.elkbornSaved) saved this session" : nil) {
                Button(rec.elkbornMode == .listening ? "Stop" : "Listen") {
                    Task { if rec.elkbornMode == .listening { await rec.stopElkborn() } else { await rec.startElkborn(calibrate: false) } }
                }
                .buttonStyle(rec.elkbornMode == .listening ? ATButtonStyle.atSmall : ATButtonStyle.atSmallPrimary)
                .disabled(rec.phase != .idle || rec.elkbornMode == .calibrating || rec.selectedTarget == nil)
            }
            Row(title: "Mouse calibration", detail: s.elkbornCalibrated ? String(format: "%.3f units per Roblox pixel", s.elkbornUnitsPerPixel) : "Not calibrated yet") {
                Button(rec.elkbornMode == .calibrating ? "Cancel" : "Calibrate") {
                    Task { if rec.elkbornMode == .calibrating { await rec.stopElkborn() } else { await rec.startElkborn(calibrate: true) } }
                }
                .buttonStyle(.atSmall)
                .disabled(rec.phase != .idle || rec.elkbornMode == .listening || rec.selectedTarget == nil)
                .help("Press Calibrate here, then CALIBRATE MOUSE in Elkborn's Training Data. AgentTrainer moves the mouse and measures how far the camera turns.")
            }
            if rec.elkbornMode != .off || !rec.elkbornStatus.isEmpty {
                HStack(spacing: 8) {
                    if rec.elkbornMode != .off { LiveDot(color: rec.elkbornPhase == .waiting ? Theme.muted : Theme.live) }
                    Text(rec.elkbornStatus).font(Theme.font(12.5)).foregroundStyle(Theme.text2).lineLimit(2)
                }
            }
        }
    }

    func stat(_ v: String, _ caption: String, color: Color = Theme.text) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(v).font(Theme.font(22, .semibold)).monospacedDigit().foregroundStyle(color).contentTransition(.numericText())
            Text(caption).font(Theme.font(12)).foregroundStyle(Theme.muted)
        }
    }

    func title(_ r: RecorderController) -> String {
        if r.elkbornMode == .calibrating { return "Calibrating" }
        if r.elkbornMode == .listening {
            switch r.elkbornPhase {
            case .recording: return "Recording replay"
            case .receiving: return "Reading replay"
            case .saving: return "Saving replay"
            default: return "Waiting for replays"
            }
        }
        return switch r.phase {
        case .idle: "Ready to record"
        case .countdown: "Get ready"
        case .recording: "Recording"
        case .saving: "Saving…"
        }
    }

    // MARK: Targets

    func targets(_ rec: RecorderController) -> some View {
        @Bindable var rec = rec
        return VStack(alignment: .leading, spacing: 10) {
            SectionLabel("What to record")
            VStack(spacing: 4) {
                ForEach(rec.targets) { t in
                    let on = rec.selectedTargetID == t.id
                    Button { withAnimation(Theme.snappy) { rec.selectedTargetID = t.id } } label: {
                        HStack(spacing: 12) {
                            Group {
                                if let img = rec.thumbnails[t.id] {
                                    Image(nsImage: img).resizable().aspectRatio(contentMode: .fill).frame(width: 56, height: 34).clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                                } else {
                                    Placeholder(symbol: t.isDisplay ? "display" : "macwindow", radius: 6).frame(width: 56, height: 34)
                                }
                            }
                            VStack(alignment: .leading, spacing: 2) {
                                Text(t.name).font(Theme.font(14, .semibold)).lineLimit(1)
                                Text(t.isDisplay ? "Display" : "Window · \(t.info.appName ?? "")").font(Theme.font(12)).foregroundStyle(Theme.muted).lineLimit(1)
                            }
                            Spacer(minLength: 0)
                            if on {
                                WindowNumberBadge(label: "MAIN", isMain: true, size: 22).transition(.scale.combined(with: .opacity))
                            } else if let n = rec.windows.number(of: t) {
                                WindowNumberBadge(label: "\(n)", size: 24).transition(.scale.combined(with: .opacity))
                            }
                        }
                        .padding(.horizontal, 10).padding(.vertical, 8)
                    }
                    .buttonStyle(RowButtonStyle(selected: on, radius: 12))
                    .windowNumberMenu(rec.windows, t, disabled: rec.isBusy)
                }
                if !rec.targets.isEmpty {
                    Text("Right-click a window to record it too, as extra window 1–\(ViewsConfig.maxExtras).")
                        .font(Theme.font(12)).foregroundStyle(Theme.muted).frame(maxWidth: .infinity, alignment: .leading).padding(.horizontal, 10).padding(.top, 4)
                }
                if rec.targets.isEmpty && !rec.loadingTargets {
                    Text("No windows yet. Open the game or app: it shows up here by itself.").font(Theme.font(13)).foregroundStyle(Theme.muted).padding(10)
                }
            }
            .disabled(rec.isBusy)
        }
        .onAppear { rec.windows.startWatching() }
        .onDisappear { rec.windows.stopWatching() }
    }
}

/// HUD options as rows inside a grouped panel.
struct HUDRows: View {
    let title: String
    @Binding var options: HUDOptions
    var showsVision: Bool
    var body: some View {
        Rows(title: title, footer: "The HUD is hidden from recordings and from the model's view.") {
            Toggle("Show HUD", isOn: $options.enabled.animation(Theme.spring)).toggleStyle(.oled)
            if options.enabled {
                Toggle("Keyboard", isOn: $options.keyboard).toggleStyle(.oled)
                Toggle("Mouse", isOn: $options.mouse).toggleStyle(.oled)
                Toggle("Stats", isOn: $options.stats).toggleStyle(.oled)
                if showsVision {
                    Toggle("Plan (piano roll, plan models)", isOn: $options.plan).toggleStyle(.oled)
                    Toggle("What the model sees", isOn: $options.vision.animation(Theme.spring)).toggleStyle(.oled)
                    if options.vision {
                        Row(title: "Its size") {
                            Segmented(options: HUDOptions.VisionSize.allCases.map { ($0, $0.label) }, selection: $options.visionSize, compact: true).fixedSize()
                        }
                    }
                }
                Row(title: "Corner") {
                    Picker("", selection: $options.corner) { ForEach(HUDCorner.allCases) { Text($0.label).tag($0) } }.labelsHidden().fixedSize()
                }
                LabeledSlider(title: "Size", value: $options.scale, range: 0.6 ... 1.8, format: { "\(Int($0 * 100))%" })
                LabeledSlider(title: "Opacity", value: $options.opacity, range: 0.3 ... 1, format: { "\(Int($0 * 100))%" })
            }
        }
    }
}

/// Kept for other screens: HUD options as plain controls.
struct HUDOptionsEditor: View {
    @Binding var options: HUDOptions
    var showsVision: Bool
    var body: some View { HUDRows(title: "HUD", options: $options, showsVision: showsVision) }
}

struct TargetGrid: View {
    /// The windows shared by Record, Run and RL Training.
    let windows: WindowSelection
    /// The extra window numbers the current model watches (nil: no model, e.g. Record). Numbers it
    /// doesn't use are dimmed; numbers it needs but no open window has are listed as missing.
    var modelNumbers: Set<Int>? = nil
    var disabled = false

    var body: some View {
        let targets = windows.targets
        VStack(alignment: .leading, spacing: 10) {
            if targets.isEmpty {
                Text("No windows yet. Open the game or app: it shows up here by itself.").font(Theme.font(13)).foregroundStyle(Theme.muted)
            } else {
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 180, maximum: 260), spacing: 14)], spacing: 14) {
                    ForEach(targets) { t in tile(t) }
                }
                footer
            }
        }
        .onAppear { windows.startWatching() }
        .onDisappear { windows.stopWatching() }
    }

    private func tile(_ t: CaptureTarget) -> some View {
        let on = windows.mainID == t.id
        let number = windows.number(of: t)
        return Button { withAnimation(Theme.snappy) { windows.mainID = t.id } } label: {
            VStack(alignment: .leading, spacing: 8) {
                Color.clear
                    .frame(height: 104).frame(maxWidth: .infinity)
                    .overlay {
                        if let img = windows.thumbnails[t.id] {
                            Image(nsImage: img).resizable().scaledToFill()
                        } else {
                            Placeholder(symbol: t.isDisplay ? "display" : "macwindow", radius: 9)
                        }
                    }
                    .overlay {
                        if on {
                            WindowNumberBadge(label: "MAIN", isMain: true, size: 34)
                        } else if let n = number {
                            WindowNumberBadge(label: "\(n)", size: 46, dimmed: modelNumbers.map { !$0.contains(n) } ?? false)
                        }
                    }
                    .clipShape(RoundedRectangle(cornerRadius: 9, style: .continuous))
                VStack(alignment: .leading, spacing: 2) {
                    Text(t.name).font(Theme.font(13, .semibold)).lineLimit(1)
                    Text(subtitle(t, on: on, number: number)).font(Theme.font(12)).foregroundStyle(Theme.muted).lineLimit(1)
                }
            }
            .padding(10)
            .background(on ? Theme.raised : Theme.surface, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: 14, style: .continuous).strokeBorder(on ? Theme.text : number != nil ? Theme.ai.opacity(0.7) : Theme.hairline, lineWidth: on || number != nil ? 1.5 : 1))
            .scaleEffect(on ? 1 : 0.985)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .disabled(disabled)
        .windowNumberMenu(windows, t, modelNumbers: modelNumbers, disabled: disabled)
    }

    private func subtitle(_ t: CaptureTarget, on: Bool, number: Int?) -> String {
        if on { return "Main · gets the AI's controls" }
        if let n = number { return modelNumbers.map { $0.contains(n) ? "Extra window \(n)" : "Extra window \(n) · not used by this model" } ?? "Extra window \(n)" }
        return t.isDisplay ? "Display" : "Window"
    }

    /// The hint, plus numbers the model needs that have no open window.
    private var footer: some View {
        let missing = (modelNumbers ?? []).filter { windows.target(number: $0) == nil }.sorted()
        return VStack(alignment: .leading, spacing: 4) {
            if !missing.isEmpty {
                Label("This model also watches extra window\(missing.count == 1 ? "" : "s") \(missing.map(String.init).joined(separator: ", ")): right-click a window to give it \(missing.count == 1 ? "that number" : "those numbers"). Missing ones count as no picture.",
                      systemImage: "exclamationmark.triangle.fill")
                    .font(Theme.font(12)).foregroundStyle(Theme.warning).fixedSize(horizontal: false, vertical: true)
            }
            Text("Click a window to control it. Right-click a window to make it an extra window (1–\(ViewsConfig.maxExtras)) the AI also watches; numbers are shared by Record, Run and RL Training.")
                .font(Theme.font(12)).foregroundStyle(Theme.muted).fixedSize(horizontal: false, vertical: true)
        }
    }
}
