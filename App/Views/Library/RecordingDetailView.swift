import ATCore
import ATRuntime
import AVKit
import SwiftUI

struct RecordingDetailView: View {
    let app: AppModel
    let recording: LibraryRecording
    var onRename: () -> Void = {}
    var onTrash: () -> Void = {}
    /// The player and playhead. Made cheaply in `init` (which SwiftUI runs on every redraw of the
    /// Library tab); the player itself is only created once the view is really on screen.
    @State private var session: DetailSession
    /// Read from disk when the view appears (nil until then), not in `init`.
    @State private var annotations: RecordingAnnotations?
    @State private var activity: [ActivityRow] = []
    @State private var timeObserver: Any?
    @State private var comparison: ReplayInspector.Result?
    @State private var comparing = false
    @State private var compareError: String?
    @State private var compareProgress = 0.0
    @State private var labelling: Double?
    @State private var labelMessage: String?
    @State private var comparedModel: URL?
    /// Recordings with extra windows play all of them together (nil without).
    @State private var multi: MultiViewPlayback?

    init(app: AppModel, recording: LibraryRecording, onRename: @escaping () -> Void = {}, onTrash: @escaping () -> Void = {}) {
        self.app = app
        self.recording = recording
        self.onRename = onRename
        self.onTrash = onTrash
        _session = State(initialValue: DetailSession(video: recording.url.appendingPathComponent(RecordingPackage.video)))
    }

    private var player: AVPlayer { session.player }
    /// Where playback is. Only the views that show it read it, so playing doesn't redraw the page.
    private var playhead: Playhead { session.playhead }
    private var ann: RecordingAnnotations { annotations ?? RecordingAnnotations() }
    private var annBinding: Binding<RecordingAnnotations> { Binding(get: { annotations ?? RecordingAnnotations() }, set: { annotations = $0 }) }

    @ViewBuilder private var video: some View {
        if let m = multi {
            PlayheadReader(playhead: playhead) { t in MultiViewPlayer(playback: m, currentTime: t, duration: recording.meta.duration) }
        } else {
            PlayerView(player: player)
                .aspectRatio(CGFloat(recording.meta.captureWidth) / CGFloat(max(recording.meta.captureHeight, 1)), contentMode: .fit)
                .background(Theme.surface)
                .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
                .overlay(RoundedRectangle(cornerRadius: 16, style: .continuous).strokeBorder(Theme.hairline))
        }
    }

    /// Imported videos: guess their inputs with a labeller model (a plan model trained with a label delay).
    @ViewBuilder private var labelMenu: some View {
        let labellers = app.models.models.filter { $0.definition.architecture.isLabeller && !$0.checkpoints.isEmpty }
        if let p = labelling {
            ProgressView(value: p).tint(Theme.ai).frame(width: 90)
        } else {
            Menu {
                if labellers.isEmpty { Text("No labeller yet: Models › Actions › Hands › Labeller") }
                ForEach(labellers) { m in Button(m.definition.name) { guessInputs(with: m) } }
            } label: { Text(recording.meta.pseudoLabels == nil ? "Guess Inputs…" : "Guess Again…") }
            .menuStyle(.button).buttonStyle(.atSmall).fixedSize()
            .help(labelMessage ?? "A labeller model watches the video and guesses what was pressed, so it can be trained on like a recording.")
        }
    }

    private func guessInputs(with m: ModelEntry) {
        let url = recording.url, model = m.url, cache = app.settings.paths.cacheRoot
        labelling = 0
        Task {
            let r = await Task.detached {
                Result { try PseudoLabeller.label(recording: url, modelURL: model, cacheRoot: cache) { f in Task { @MainActor in labelling = f } } }
            }.value
            labelling = nil
            switch r {
            case .success(let res): labelMessage = String(format: "Guessed %d steps (%.0f%% clear calls).", res.steps, res.info.confidentShare * 100)
            case .failure(let e): labelMessage = e.localizedDescription
            }
            app.library.refresh()
        }
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 22) {
                HStack(alignment: .bottom, spacing: 16) {
                    VStack(alignment: .leading, spacing: 8) {
                        HStack(spacing: 8) {
                            SectionLabel(app.library.relativeName(recording.folder))
                            if recording.meta.isCorrectionRun { CorrectionTag(model: recording.meta.modelName) }
                            if recording.meta.isVideoOnly {
                                Pill(text: recording.meta.pseudoLabels.map { "Video · inputs guessed by \($0.modelName)" } ?? "Video · no inputs", color: Theme.ai)
                                    .help(recording.meta.pseudoLabels.map { String(format: "Imported video. Its inputs were guessed by %@ (%.0f%% of steps clear calls); training uses them.", $0.modelName, $0.confidentShare * 100) }
                                          ?? "Imported video without input: training skips it until a labeller model guesses its inputs.")
                            }
                        }
                        Text(recording.meta.name).displayStyle(38).lineLimit(1).truncationMode(.middle)
                    }
                    Spacer(minLength: 12)
                    HStack(spacing: 8) {
                        if recording.meta.isVideoOnly { labelMenu } else { replayButton }
                        Button("Rename", action: onRename).buttonStyle(.atSmall)
                        splitMenu
                        Menu {
                            ForEach(app.library.flatFolders, id: \.url) { f in
                                Button(String(repeating: "  ", count: f.depth) + f.name) { app.library.move([recording.url], into: f.url) }
                                    .disabled(f.url.standardizedFileURL == recording.folder.standardizedFileURL)
                            }
                        } label: { Text("Move to…") }
                        .menuStyle(.button).buttonStyle(.atSmall).fixedSize()
                        Button { NSWorkspace.shared.activateFileViewerSelecting([recording.url]) } label: { Image(systemName: "folder") }
                            .buttonStyle(.atSmall).help("Show in Finder")
                        Button("Move to Trash", action: onTrash).buttonStyle(.atSmallDestructive)
                    }
                }

                HStack(alignment: .top, spacing: 22) {
                    VStack(alignment: .leading, spacing: 14) {
                        video
                        Panel(padding: 14) {
                            VStack(alignment: .leading, spacing: 10) {
                                HStack {
                                    Text("Input activity").font(Theme.font(13, .semibold))
                                    if !ann.modelControlled.isEmpty {
                                        HStack(spacing: 12) {
                                            LegendDot(color: Theme.ai, text: "AI")
                                            LegendDot(color: Theme.accent, text: "You")
                                        }
                                        .padding(.leading, 10)
                                        .help("The AI's part is kept as context when training; the model learns from your part.")
                                    }
                                    Spacer()
                                    PlayheadReader(playhead: playhead) { t in
                                        Text("\(t.durationText) / \(recording.meta.duration.durationText)").font(Theme.font(12)).monospacedDigit().foregroundStyle(Theme.muted)
                                    }
                                }
                                PlayheadReader(playhead: playhead) { t in
                                    ActivityTimeline(rows: activity, duration: recording.meta.duration, current: t, annotations: ann, seek: seek)
                                }
                                .frame(height: CGFloat(max(activity.count, 1)) * 16 + 30)
                            }
                        }
                        replayInspector
                    }
                    VStack(alignment: .leading, spacing: 14) {
                        // an imported video has no keys or mouse of its own to play back
                        if !recording.meta.isVideoOnly { ReplayPanel(app: app, recording: recording) }
                        infoRows
                        PlayheadReader(playhead: playhead) { t in
                            AnnotationEditor(annotations: annBinding, currentTime: t, duration: recording.meta.duration, app: app, recording: recording)
                        }
                    }
                    .frame(width: 340)
                }
            }
            .padding(.horizontal, 36).padding(.vertical, 28)
        }
        .scrollIndicators(.never)
        // Saves edits; the first load (nil → read from disk) isn't an edit.
        .onChange(of: annotations) { old, new in if old != nil, let new { try? RecordingIO.writeAnnotations(new, to: recording.url) } }
        // Auto Label writes instructions into the recording as it goes; show them as they arrive.
        .onChange(of: app.labels.revision(recording.url)) { _, _ in
            withAnimation(Theme.spring) { annotations = RecordingIO.readAnnotations(recording.url) }
        }
        .task {
            let url = recording.url, meta = recording.meta
            let rows = await Task.detached { ActivityRow.load(url: url, meta: meta) }.value
            withAnimation(Theme.spring) { activity = rows }
        }
        .onAppear {
            if annotations == nil { annotations = RecordingIO.readAnnotations(recording.url) }
            if !(recording.meta.views ?? []).isEmpty, multi == nil { multi = MultiViewPlayback(main: player, recording: recording) }
            let head = playhead
            timeObserver = player.addPeriodicTimeObserver(forInterval: CMTime(value: 1, timescale: 20), queue: .main) { t in
                MainActor.assumeIsolated { head.time = t.seconds }
            }
            takeSeek()
        }
        .onChange(of: app.libraryUI.seek) { _, _ in takeSeek() }
        .onDisappear {
            player.pause()
            if let o = timeObserver { player.removeTimeObserver(o) }
        }
    }

    /// Jumps to a moment asked for elsewhere (Auto Label's review list).
    private func takeSeek() {
        guard let r = app.libraryUI.seek, r.url == recording.url else { return }
        app.libraryUI.seek = nil
        seek(r.time)
        playhead.time = r.time
    }

    private func seek(_ t: Double) {
        if let m = multi { m.seek(t) } else {
            player.seek(to: CMTime(seconds: t, preferredTimescale: 600), toleranceBefore: .zero, toleranceAfter: .zero)
        }
    }

    /// Split into parts of about N minutes (cut on keyframes; the original goes to the Trash).
    @ViewBuilder private var splitMenu: some View {
        let d = recording.meta.duration
        let options = [1.0, 2, 3, 5, 10].filter { SplitPlan.partCount(duration: d, target: $0 * 60) > 1 }
        if let p = app.library.splitting[recording.url] {
            HStack(spacing: 6) {
                ProgressView(value: p).frame(width: 60)
                Text("Splitting…").font(Theme.font(12)).foregroundStyle(Theme.muted)
            }
        } else if !options.isEmpty {
            Menu {
                ForEach(options, id: \.self) { m in
                    let n = SplitPlan.partCount(duration: d, target: m * 60)
                    Button("\(n) parts of about \(String(format: "%g", m)) min") {
                        var o = app.settings.stored.split
                        o.minutes = m
                        app.library.split(recording.url, options: o)
                    }
                }
            } label: { Label("Split", systemImage: "scissors") }
            .menuStyle(.button).buttonStyle(.atSmall).fixedSize()
            .help("Cut this recording into shorter ones. Cuts land on quiet moments and video keyframes (nothing is re-encoded); the original goes to the Trash.")
        }
    }

    /// Arms this recording for replay (the shortcut then plays it into the Run tab's window).
    @ViewBuilder private var replayButton: some View {
        let r = app.replay
        if r.isArmed(recording.url) {
            if r.isActive {
                Button("Stop Replay") { r.stop() }.buttonStyle(.atSmallDestructive)
            } else {
                Pill(text: "Armed · \(app.settings.stored.replayHotkey.display)").help("Press \(app.settings.stored.replayHotkey.display) in the game to replay it")
            }
        } else {
            Button { withAnimation(Theme.spring) { r.arm(recording) } } label: { Label("Replay", systemImage: "play.fill") }
                .buttonStyle(.atSmallPrimary).disabled(r.isActive)
                .help("Arm this recording, then press \(app.settings.stored.replayHotkey.display) in the game to play its keys and mouse back")
        }
    }

    /// Replay Inspector: what a trained model would have pressed at each moment, under yours.
    private var replayInspector: some View {
        let trained = app.models.models.filter { !$0.checkpoints.isEmpty }
        return Panel {
            VStack(alignment: .leading, spacing: 12) {
                HStack(spacing: 12) {
                    VStack(alignment: .leading, spacing: 3) {
                        Text("Compare with a model").font(Theme.font(14, .semibold))
                        Text(trained.isEmpty ? "Train a model first." : "Runs a model on the next 60 s from the playhead with your real action history, and shows what it was thinking.")
                            .font(Theme.font(12)).foregroundStyle(Theme.muted)
                    }
                    Spacer()
                    Menu {
                        ForEach(trained) { m in Button(m.definition.name) { Task { await compare(m) } } }
                    } label: { Text(comparing ? "Running…" : "Choose model") }
                    .menuStyle(.button).buttonStyle(.atSmall).fixedSize()
                    .disabled(comparing || trained.isEmpty)
                }
                if comparing {
                    VStack(alignment: .leading, spacing: 4) {
                        ProgressView(value: compareProgress).tint(Theme.ai)
                        Text("Running the model and looking inside it…").font(Theme.font(12)).foregroundStyle(Theme.muted)
                    }
                }
                if let e = compareError { Text(e).font(Theme.font(12)).foregroundStyle(Theme.warning) }
                if let c = comparison {
                    Text(String(format: "From %@ the model chose exactly your keys %.0f%% of the time", c.start.durationText, c.keyAgreement * 100)).font(Theme.font(13)).foregroundStyle(Theme.text2)
                    KeyComparisonStrip(result: c).frame(height: 120).transition(.opacity)
                    if !c.insights.isEmpty, let m = comparedModel {
                        Divider().overlay(Theme.hairline)
                        PlayheadReader(playhead: playhead) { t in InsideInspector(result: c, currentTime: t, modelURL: m, recording: recording.url) }
                    }
                }
            }
        }
        .animation(Theme.spring, value: comparison?.start)
    }

    private func compare(_ m: ModelEntry) async {
        comparing = true; compareError = nil
        defer { comparing = false }
        let url = m.url, rec = recording.url, start = playhead.time
        compareProgress = 0
        do {
            comparison = try await Task.detached(priority: .userInitiated) {
                try ReplayInspector.compare(modelURL: url, recording: rec, from: start, seconds: 60, insight: true) { p in
                    Task { @MainActor in compareProgress = p }
                }
            }.value
            comparedModel = url
        } catch { compareError = error.localizedDescription }
    }

    private var infoRows: some View {
        let m = recording.meta
        return Rows {
            Row(title: "Target") { value(m.target.displayName) }
            Row(title: "Video") { value("\(m.captureWidth) × \(m.captureHeight) · \(m.captureFPS) fps") }
            if let vs = m.views, !vs.isEmpty {
                Row(title: "Extra windows") { value(vs.map { v in v.number.map { "\($0) · \(v.target.title ?? v.name)" } ?? v.name }.joined(separator: ", ")) }
            }
            Row(title: "Frames") { value("\(m.frameCount) · \(m.droppedFrames) dropped") }
            Row(title: "Input") { value("\(m.eventCount) events") }
            Row(title: "Recorded") { value(m.createdAt.formatted(date: .abbreviated, time: .shortened)) }
            if let s = m.mouseDeltaStd { Row(title: "Mouse") { value(String(format: "σ %.1f × %.1f", s[0], s[1])) } }
        }
    }

    private func value(_ s: String) -> some View { Text(s).font(Theme.font(13)).foregroundStyle(Theme.text2).lineLimit(1).truncationMode(.middle) }
}

/// Where a recording's playback is, updated 20 times a second while it plays.
@MainActor @Observable
final class Playhead {
    var time = 0.0
}

/// A recording's player and playhead, kept across redraws in `@State`.
@MainActor
final class DetailSession {
    private let video: URL
    let playhead = Playhead()
    /// Made on first use, so the throwaway copies SwiftUI makes while redrawing never open the video.
    private(set) lazy var player = AVPlayer(url: video)
    init(video: URL) { self.video = video }
}

/// Builds `content` from the playhead, so only this part redraws as the video plays.
struct PlayheadReader<Content: View>: View {
    let playhead: Playhead
    @ViewBuilder let content: (Double) -> Content
    var body: some View { content(playhead.time) }
}

/// Per-key / per-button activity over time, sampled at 10 Hz.
struct ActivityRow: Identifiable, Sendable {
    let id: String
    let label: String
    let active: [Bool]

    static func load(url: URL, meta: RecordingMeta) -> [ActivityRow] {
        guard let frames = try? RecordingIO.readFrames(url), let events = try? RecordingIO.readEvents(url) else { return [] }
        let steps = TimelineBuilder.build(frames: frames, events: events, meta: meta, annotations: RecordingAnnotations(), rateHz: 10)
        var counts: [String: Int] = [:]
        for s in steps { for k in s.action.keys { counts[k, default: 0] += 1 }; for p in s.action.pointer { counts["p:" + p.rawValue, default: 0] += 1 } }
        var rows = counts.sorted { $0.value > $1.value }.prefix(10).map { key, _ -> ActivityRow in
            let isPointer = key.hasPrefix("p:")
            let label = isPointer ? PointerEvent(rawValue: String(key.dropFirst(2)))?.label ?? key : KeyCatalog.info(key)?.label.uppercased() ?? key
            return ActivityRow(id: key, label: label.count > 5 ? String(label.prefix(4)) + "…" : label, active: steps.map { isPointer ? $0.action.pointer.contains(PointerEvent(rawValue: String(key.dropFirst(2)))!) : $0.action.keys.contains(key) })
        }
        let moving = steps.map { abs($0.action.dx) + abs($0.action.dy) > 1 }
        if moving.contains(true) { rows.append(ActivityRow(id: "mouse", label: "Mouse", active: moving)) }
        return rows
    }
}

/// "Correction" label for recordings made with the correction shortcut.
struct CorrectionTag: View {
    var model: String?
    var compact = false
    var body: some View {
        HStack(spacing: 4) {
            Image(systemName: "arrow.uturn.backward.circle.fill").font(.system(size: compact ? 9.5 : 11, weight: .semibold))
            Text("Correction").font(Theme.font(compact ? 10.5 : 11.5, .semibold))
        }
        .foregroundStyle(Theme.correction)
        .padding(.horizontal, compact ? 6 : 8).padding(.vertical, compact ? 1.5 : 3)
        .background(Theme.correction.opacity(0.14), in: Capsule())
        .help(model.map { "You corrected \($0). The part before is the AI's, kept as context." } ?? "You corrected the AI. The part before is the AI's, kept as context.")
    }
}

private struct LegendDot: View {
    let color: Color
    let text: String
    var body: some View {
        HStack(spacing: 5) {
            RoundedRectangle(cornerRadius: 2).fill(color).frame(width: 10, height: 6)
            Text(text).font(Theme.font(11.5, .medium)).foregroundStyle(Theme.muted)
        }
    }
}

struct ActivityTimeline: View {
    let rows: [ActivityRow]
    let duration: Double
    let current: Double
    let annotations: RecordingAnnotations
    let seek: (Double) -> Void

    var body: some View {
        GeometryReader { geo in
            let labelW: CGFloat = 56, w = geo.size.width - labelW
            ZStack(alignment: .topLeading) {
                Canvas { ctx, size in
                    // Instruction segments and exclusions along the top band.
                    for s in annotations.segments {
                        let x0 = labelW + w * min(1, s.start / max(duration, 0.01)), x1 = labelW + w * min(1, s.end / max(duration, 0.01))
                        ctx.fill(Path(CGRect(x: x0, y: 0, width: max(2, x1 - x0), height: 8)), with: .color(Theme.accent.opacity(0.55)))
                    }
                    for r in annotations.excluded {
                        let x0 = labelW + w * r.start / max(duration, 0.01), x1 = labelW + w * r.end / max(duration, 0.01)
                        ctx.fill(Path(CGRect(x: x0, y: 0, width: max(2, x1 - x0), height: size.height)), with: .color(Color.white.opacity(0.08)))
                    }
                    // The AI's part (a correction's history, or the AI playing in a correction run).
                    for r in annotations.modelControlled {
                        let x0 = labelW + w * min(1, r.start / max(duration, 0.01)), x1 = labelW + w * min(1, r.end / max(duration, 0.01))
                        ctx.fill(Path(CGRect(x: x0, y: 10, width: max(2, x1 - x0), height: size.height - 10)), with: .color(Theme.ai.opacity(0.07)))
                    }
                    let ai = annotations.modelControlled
                    for (i, row) in rows.enumerated() {
                        let y = 14 + CGFloat(i) * 14
                        ctx.draw(Text(row.label).font(Theme.font(10, .medium)).foregroundStyle(Theme.muted), at: CGPoint(x: 2, y: y + 5), anchor: .leading)
                        let n = max(row.active.count, 1)
                        // whether step j is the AI's: runs are split where that changes
                        let isAI = { (j: Int) in !ai.isEmpty && ai.contains { r in let t = duration * (Double(j) + 0.5) / Double(n); return t >= r.start && t < r.end } }
                        var run: Int?, runAI = false
                        for j in 0 ... row.active.count {
                            let on = j < row.active.count && row.active[j]
                            let jAI = on && isAI(j)
                            if let st = run, !on || jAI != runAI {
                                let base = runAI ? Theme.ai : row.id == "mouse" ? Theme.accentLine : Theme.accent
                                ctx.fill(Path(roundedRect: CGRect(x: labelW + w * CGFloat(st) / CGFloat(n), y: y, width: max(1.5, w * CGFloat(j - st) / CGFloat(n)), height: 10), cornerRadius: 2),
                                         with: .color(row.id == "mouse" ? base.opacity(0.55) : base))
                                run = nil
                            }
                            if on, run == nil { run = j; runAI = jAI }
                        }
                    }
                    let x = labelW + w * min(1, current / max(duration, 0.01))
                    ctx.fill(Path(CGRect(x: x - 0.75, y: 0, width: 1.5, height: size.height)), with: .color(Theme.text))
                }
                .contentShape(Rectangle())
                .gesture(DragGesture(minimumDistance: 0).onChanged { v in
                    seek(max(0, min(duration, Double((v.location.x - labelW) / w) * duration)))
                })
            }
        }
    }
}

struct AnnotationEditor: View {
    @Binding var annotations: RecordingAnnotations
    let currentTime: Double
    let duration: Double
    let app: AppModel
    let recording: LibraryRecording
    @State private var excludeStart: Double?

    var body: some View {
        Panel {
            VStack(alignment: .leading, spacing: 12) {
                HStack {
                    Text("Instructions").font(Theme.font(14, .semibold))
                    Spacer()
                    if annotations.segments.contains(where: { $0.source == .auto }) && !app.labels.isLabelling(recording.url) {
                        Button("Clear automatic") { withAnimation(Theme.spring) { annotations.segments.removeAll { $0.source == .auto } } }
                            .buttonStyle(.atQuiet).help("Remove the instructions Auto Label wrote. Yours stay.")
                    }
                    AutoLabelButton(app: app, recording: recording)
                }
                if annotations.segments.isEmpty {
                    Text("No instructions yet. Add what you were doing at each point, or let Auto Label write them.")
                        .font(Theme.font(12.5)).foregroundStyle(Theme.muted).fixedSize(horizontal: false, vertical: true)
                }
                ForEach($annotations.segments) { $seg in
                    SegmentEditor(segment: $seg) { withAnimation(Theme.spring) { annotations.segments.removeAll { $0.id == seg.id } } }
                        .transition(.opacity.combined(with: .move(edge: .top)))
                }
                Button { withAnimation(Theme.spring) { add() } } label: { Label("Add at \(currentTime.durationText)", systemImage: "plus") }.buttonStyle(.atSmall)
            }
        }
        Panel {
            VStack(alignment: .leading, spacing: 12) {
                Text("Left out of training").font(Theme.font(14, .semibold))
                if annotations.excluded.isEmpty && excludeStart == nil {
                    Text("Mark menus, loading screens or mistakes so the model doesn't learn them.").font(Theme.font(12.5)).foregroundStyle(Theme.muted).fixedSize(horizontal: false, vertical: true)
                }
                ForEach(annotations.excluded) { r in
                    let d = recording.meta.duration
                    HStack(spacing: 8) {
                        Text("\(r.start.durationText) – \(min(r.end, d).durationText)").font(Theme.font(13)).monospacedDigit()
                        if r.start <= 0.001 { Pill(text: "Trim start", color: Theme.text2) } else if r.end >= d - 0.001 { Pill(text: "Trim end", color: Theme.text2) }
                        Spacer()
                        Button { withAnimation(Theme.spring) { annotations.excluded.removeAll { $0.id == r.id } } } label: { Image(systemName: "xmark").font(.system(size: 10, weight: .bold)) }.buttonStyle(.atQuiet)
                    }
                }
                if let s = excludeStart {
                    HStack(spacing: 8) {
                        Text("\(s.durationText) → \(currentTime.durationText)").font(Theme.font(13)).monospacedDigit()
                        Spacer()
                        Button("Cancel") { excludeStart = nil }.buttonStyle(.atSmall)
                        Button("Exclude") {
                            withAnimation(Theme.spring) { annotations.excluded.append(TimeRange(start: min(s, currentTime), end: max(s, currentTime))) }
                            excludeStart = nil
                        }
                        .buttonStyle(.atSmallPrimary)
                    }
                } else {
                    Button { excludeStart = currentTime } label: { Label("Start at \(currentTime.durationText)", systemImage: "scissors") }.buttonStyle(.atSmall)
                }
            }
        }
    }

    func add() {
        let end = min(duration, currentTime + 10)
        annotations.segments.append(TextSegment(start: currentTime, end: end, text: "", source: .user))
        annotations.segments.sort { $0.start < $1.start }
    }
}

/// One instruction: its time range, text, what the labeller saw, and its variations.
struct SegmentEditor: View {
    @Binding var segment: TextSegment
    let onRemove: () -> Void
    @State private var showVariations = false

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Image(systemName: Self.icon(segment.source)).font(.system(size: 11))
                    .foregroundStyle(segment.source == .auto ? Theme.ai : Theme.muted).help(Self.sourceName(segment.source))
                TimeField(value: $segment.start).frame(width: 52)
                Text("–").foregroundStyle(Theme.muted)
                TimeField(value: $segment.end).frame(width: 52)
                Spacer()
                Button { withAnimation(Theme.snappy) { showVariations.toggle() } } label: {
                    HStack(spacing: 4) {
                        Image(systemName: "chevron.right").font(.system(size: 8, weight: .bold)).rotationEffect(.degrees(showVariations ? 90 : 0))
                        Text(variationsLabel)
                    }
                    .font(Theme.font(11.5, .medium)).foregroundStyle((segment.variants ?? []).isEmpty ? Theme.faint : Theme.ai)
                }
                .buttonStyle(.plain)
                .help("Other wordings of this instruction. Training picks one at random for each clip.")
                Button(action: onRemove) { Image(systemName: "xmark").font(.system(size: 10, weight: .bold)) }
                    .buttonStyle(.atQuiet).help("Remove")
            }
            TextField("What were you doing?", text: $segment.text, axis: .vertical).textFieldStyle(DarkFieldStyle()).lineLimit(1 ... 3)
            if let o = segment.observation, !o.isEmpty {
                Label { Text(o) } icon: { Image(systemName: "eye") }
                    .font(Theme.font(11.5)).foregroundStyle(Theme.muted).fixedSize(horizontal: false, vertical: true)
                    .help("What the labelling model saw in this part")
            }
            if showVariations {
                VStack(alignment: .leading, spacing: 5) {
                    ForEach(Array((segment.variants ?? []).enumerated()), id: \.offset) { i, _ in
                        HStack(spacing: 6) {
                            TextField("Another way to say it", text: variantBinding(i)).textFieldStyle(DarkFieldStyle()).font(Theme.font(12.5))
                            Button { removeVariant(i) } label: { Image(systemName: "minus").font(.system(size: 10, weight: .bold)) }
                                .buttonStyle(.atQuiet).help("Remove this variation")
                        }
                    }
                    Button { withAnimation(Theme.snappy) { segment.variants = (segment.variants ?? []) + [""] } } label: {
                        Label("Add variation", systemImage: "plus").font(Theme.font(12))
                    }
                    .buttonStyle(.atQuiet)
                }
                .padding(.leading, 14)
                .transition(.opacity.combined(with: .move(edge: .top)))
            }
        }
    }

    var variationsLabel: String {
        let n = (segment.variants ?? []).filter { !$0.trimmingCharacters(in: .whitespaces).isEmpty }.count
        return n == 0 ? "Variations" : "\(n) variation\(n == 1 ? "" : "s")"
    }

    func variantBinding(_ i: Int) -> Binding<String> {
        Binding(get: { (segment.variants ?? []).indices.contains(i) ? segment.variants![i] : "" },
                set: { v in if var list = segment.variants, list.indices.contains(i) { list[i] = v; segment.variants = list } })
    }

    func removeVariant(_ i: Int) {
        withAnimation(Theme.snappy) {
            guard var list = segment.variants, list.indices.contains(i) else { return }
            list.remove(at: i)
            segment.variants = list.isEmpty ? nil : list
        }
    }

    static func icon(_ s: TextSegment.Source) -> String {
        switch s {
        case .user: "person"
        case .auto: "sparkles"
        case .typing: "keyboard"
        case .task: "flag"
        }
    }

    static func sourceName(_ s: TextSegment.Source) -> String {
        switch s {
        case .user: "Written by you"
        case .auto: "Written by Auto Label"
        case .typing: "Typed text"
        case .task: "Whole-recording instruction"
        }
    }
}

struct TimeField: View {
    @Binding var value: Double
    var body: some View {
        TextField("", value: $value, format: .number.precision(.fractionLength(1)))
            .textFieldStyle(.plain).font(Theme.font(12)).monospacedDigit().multilineTextAlignment(.center)
            .frame(height: 24).background(Theme.raised, in: RoundedRectangle(cornerRadius: 6, style: .continuous))
    }
}

/// Your keys (top) vs. the model's (bottom) for the most used keys in the window.
struct KeyComparisonStrip: View {
    let result: ReplayInspector.Result
    var body: some View {
        let counts = result.human.flatMap(\.keys).reduce(into: [String: Int]()) { $0[$1, default: 0] += 1 }
            .merging(result.model.flatMap(\.keys).reduce(into: [String: Int]()) { $0[$1, default: 0] += 1 }, uniquingKeysWith: +)
        let keys = counts.sorted { $0.value > $1.value }.prefix(4).map(\.key)
        Canvas { ctx, size in
            let n = max(result.human.count, 1), labelW: CGFloat = 70, w = size.width - labelW
            let rowH = size.height / CGFloat(max(keys.count * 2, 1))
            for (ki, k) in keys.enumerated() {
                for (j, (seq, name)) in [(result.human, "You"), (result.model, "Model")].enumerated() {
                    let y = CGFloat(ki * 2 + j) * rowH
                    ctx.draw(Text("\(KeyCatalog.info(k)?.label.uppercased() ?? k) · \(name)").font(.caption2).foregroundStyle(.secondary), at: CGPoint(x: 2, y: y + rowH / 2), anchor: .leading)
                    for (t, a) in seq.enumerated() where a.keys.contains(k) {
                        ctx.fill(Path(CGRect(x: labelW + w * CGFloat(t) / CGFloat(n), y: y + 2, width: max(1, w / CGFloat(n)), height: rowH - 4)),
                                 with: .color(j == 0 ? .accentColor : .green))
                    }
                }
            }
        }
        .background(.quaternary.opacity(0.3), in: RoundedRectangle(cornerRadius: 8))
    }
}

/// AppKit's player view. SwiftUI's `VideoPlayer` (AVKit's SwiftUI overlay) crashes on this macOS
/// version while building its type metadata, so the Library uses `AVPlayerView` directly.
struct PlayerView: NSViewRepresentable {
    let player: AVPlayer

    func makeNSView(context: Context) -> AVPlayerView {
        let v = AVPlayerView()
        v.player = player
        v.controlsStyle = .inline
        v.showsFullScreenToggleButton = true
        v.videoGravity = .resizeAspect
        return v
    }

    func updateNSView(_ v: AVPlayerView, context: Context) {
        if v.player !== player { v.player = player }
    }

    static func dismantleNSView(_ v: AVPlayerView, coordinator: ()) {
        v.player?.pause()
        v.player = nil
    }
}
