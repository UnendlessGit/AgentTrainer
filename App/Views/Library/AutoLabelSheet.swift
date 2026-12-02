import ATCore
import ATLanguage
import AVFoundation
import SwiftUI

/// Auto Label: notes about the footage, the model server, how to label, and a review of what was
/// written. Labelling keeps going if the sheet is closed.
struct AutoLabelSheet: View {
    let app: AppModel
    let target: AutoLabelTarget
    @Environment(\.dismiss) private var dismiss
    @State private var tab = Tab.notes

    enum Tab: Hashable { case notes, review }

    private var labels: LabelController { app.labels }
    private var recordings: [LibraryRecording] {
        let want = Set(target.recordings)
        return app.library.all.filter { want.contains($0.url) }
    }
    private var thisRun: Bool { !labels.recordings.isEmpty && Set(labels.recordings) == Set(target.recordings) }

    var body: some View {
        let recs = recordings
        VStack(alignment: .leading, spacing: 0) {
            header(recs).padding(.horizontal, 28).padding(.top, 24).padding(.bottom, 16)
            HStack(alignment: .top, spacing: 18) {
                VStack(alignment: .leading, spacing: 12) {
                    Segmented(options: [(Tab.notes, "Notes"), (.review, labels.items.isEmpty ? "Review" : "Review (\(labels.items.count))")], selection: $tab, compact: true)
                    Group {
                        switch tab {
                        case .notes: FolderNotesPanel(app: app, target: target)
                        case .review: LabelReviewPanel(app: app)
                        }
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                }
                .frame(minWidth: 380, maxWidth: .infinity, maxHeight: .infinity)
                ScrollView {
                    VStack(alignment: .leading, spacing: 14) {
                        LabelServerPanel(app: app)
                        LabelOptionsPanel(app: app, recordings: recs)
                            .disabled(labels.running)
                    }
                    .padding(.bottom, 6)
                }
                .scrollIndicators(.never)
                .frame(width: 372)
            }
            .padding(.horizontal, 28)
            .frame(maxHeight: .infinity)
            footer(recs).padding(.horizontal, 28).padding(.vertical, 18)
        }
        .frame(minWidth: 880, idealWidth: 1000, maxWidth: 1500, minHeight: 600, idealHeight: 760, maxHeight: 1200)
        .background(Theme.ground)
        .preferredColorScheme(.dark)
        .animation(Theme.spring, value: labels.running)
        .animation(Theme.spring, value: tab)
        .onAppear { if labels.running && thisRun || !labels.items.isEmpty && thisRun { tab = .review } }
        .onChange(of: labels.running) { _, on in if on && thisRun { tab = .review } }
        .task { await app.labels.servers.refresh() }
    }

    private func header(_ recs: [LibraryRecording]) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 14) {
            VStack(alignment: .leading, spacing: 6) {
                Text("Auto Label").displayStyle(30)
                Text(subtitle(recs)).font(Theme.font(13)).foregroundStyle(Theme.muted).lineLimit(1).truncationMode(.middle)
            }
            Spacer()
        }
    }

    private func subtitle(_ recs: [LibraryRecording]) -> String {
        let footage = recs.reduce(0) { $0 + $1.meta.duration }.durationText
        if let f = target.folder { return "\(f.lastPathComponent) · \(recs.count) recording\(recs.count == 1 ? "" : "s") · \(footage) of footage" }
        return recs.count == 1 ? "\(recs[0].meta.name) · \(footage)" : "\(recs.count) recordings · \(footage) of footage"
    }

    /// Recordings this run would label (all of them, or those without instructions yet).
    private func todo(_ recs: [LibraryRecording]) -> Int {
        guard app.settings.stored.labelOptions.onlyUnlabelled else { return recs.count }
        return recs.filter { !LabelController.hasInstructions($0.url) }.count
    }

    @ViewBuilder
    private func footer(_ recs: [LibraryRecording]) -> some View {
        let servers = labels.servers
        HStack(spacing: 12) {
            if labels.running && thisRun {
                LabelProgressLine(labels: labels)
                Spacer(minLength: 12)
                Button("Close") { dismiss() }.buttonStyle(.atSecondary).help("Labelling keeps going; its progress shows at the bottom of the window.")
                Button("Stop") { labels.stop() }.buttonStyle(.atDestructive)
            } else {
                if let e = labels.lastError, thisRun {
                    LabelErrorLine(app: app, message: e)
                } else if labels.running {
                    Text("Another Auto Label run is going. Wait for it or stop it first.").font(Theme.font(12.5)).foregroundStyle(Theme.warning)
                } else if thisRun, !labels.progress.status.isEmpty {
                    Label("\(labels.progress.status). \(labels.written) instruction\(labels.written == 1 ? "" : "s") written\(labels.skipped > 0 ? ", \(labels.skipped) recording\(labels.skipped == 1 ? "" : "s") skipped" : "").",
                          systemImage: "checkmark.circle.fill")
                        .font(Theme.font(13)).foregroundStyle(Theme.text2).lineLimit(2)
                }
                Spacer(minLength: 12)
                Button(thisRun && labels.written > 0 ? "Done" : "Cancel") { dismiss() }.buttonStyle(.atSecondary).keyboardShortcut(.cancelAction)
                let n = todo(recs)
                Button {
                    labels.label(target.recordings)
                    tab = .review
                } label: {
                    Label(thisRun && labels.written > 0 ? "Label again" : n == 1 ? "Label recording" : n == 0 ? "Nothing to label" : "Label \(n) recordings", systemImage: "sparkles")
                }
                .buttonStyle(.atPrimary)
                .disabled(!servers.ready || labels.running || n == 0)
                .help(servers.ready ? "" : "Start a model server first (right).")
            }
        }
    }
}

/// An error, with a button that fixes it when it can (starting the server).
private struct LabelErrorLine: View {
    let app: AppModel
    let message: String?
    var body: some View {
        let s = app.labels.servers
        let kind = s.config.kind
        HStack(spacing: 10) {
            Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(Theme.warning)
            Text(message ?? "\(kind.title) isn't running.").font(Theme.font(12.5)).foregroundStyle(Theme.warning).lineLimit(2)
            if s.status != .online, s.canStart(kind) {
                Button { Task { await s.start() } } label: {
                    if s.starting { HStack(spacing: 6) { ProgressView().controlSize(.mini); Text("Starting…") } } else { Text("Start \(kind.title)") }
                }
                .buttonStyle(.atSmall)
                .disabled(s.starting)
            }
        }
    }
}

// MARK: Progress

struct LabelProgressLine: View {
    let labels: LabelController
    var body: some View {
        let p = labels.progress
        HStack(spacing: 14) {
            GeometryReader { g in
                ZStack(alignment: .leading) {
                    Capsule().fill(Theme.track)
                    Capsule().fill(Theme.ai).frame(width: max(6, g.size.width * min(1, max(0, p.fraction))))
                }
            }
            .frame(width: 180, height: 6)
            .animation(Theme.spring, value: p.fraction)
            VStack(alignment: .leading, spacing: 2) {
                Text(p.status).font(Theme.font(13, .medium)).foregroundStyle(Theme.text).lineLimit(1).truncationMode(.middle)
                Text(detail(p)).font(Theme.font(12)).monospacedDigit().foregroundStyle(Theme.muted).lineLimit(1)
            }
        }
    }

    func detail(_ p: LabelController.Progress) -> String {
        var parts = ["\(Int(p.fraction * 100))%"]
        if p.count > 1 { parts.append("\(p.recording) of \(p.count) recordings done") }
        if let left = p.secondsLeft { parts.append("about \(Self.left(left)) left") }
        parts.append("\(labels.written) instruction\(labels.written == 1 ? "" : "s")")
        return parts.joined(separator: " · ")
    }

    static func left(_ s: Double) -> String {
        s < 90 ? "1 min" : s < 3600 ? "\(Int((s / 60).rounded())) min" : String(format: "%.1f h", s / 3600)
    }
}

// MARK: Notes

/// Notes about a folder's footage (the game, the goals, what to call things). Every recording in
/// the folder, and in folders inside it, is labelled following them.
struct FolderNotesPanel: View {
    let app: AppModel
    let target: AutoLabelTarget
    @State private var folder: URL?
    @State private var text = ""
    @FocusState private var focused: Bool

    private var labels: LabelController { app.labels }
    private var root: URL { app.library.fs.root }

    /// Folders whose notes apply: the folder being labelled, else the recordings' own folders.
    private var folders: [URL] {
        if let f = target.folder { return [f] }
        var seen = Set<String>(), out: [URL] = []
        for u in target.recordings {
            let f = u.deletingLastPathComponent().standardizedFileURL
            if seen.insert(f.path).inserted { out.append(f) }
        }
        return out
    }

    var body: some View {
        let current = folder ?? folders.first ?? root
        Panel(padding: 0) {
            VStack(alignment: .leading, spacing: 0) {
                HStack(spacing: 10) {
                    Image(systemName: "folder").foregroundStyle(Theme.muted)
                    if folders.count > 1 {
                        Menu {
                            ForEach(folders, id: \.self) { f in Button(name(f)) { switchTo(f) } }
                        } label: { Text("Notes on \(name(current))").font(Theme.font(14, .semibold)) }
                        .menuStyle(.borderlessButton).fixedSize()
                    } else {
                        Text("Notes on \(name(current))").font(Theme.font(14, .semibold)).lineLimit(1)
                    }
                    Spacer()
                    describeButton(current)
                }
                .padding(.horizontal, 18).padding(.top, 14).padding(.bottom, 8)
                Text("The game, the goal, names of places and things, how instructions should sound. Auto Label follows these for every recording in this folder and the folders inside it.")
                    .font(Theme.font(12)).foregroundStyle(Theme.muted).fixedSize(horizontal: false, vertical: true)
                    .padding(.horizontal, 18).padding(.bottom, 10)
                ZStack(alignment: .topLeading) {
                    TextEditor(text: $text)
                        .font(Theme.font(13.5))
                        .scrollContentBackground(.hidden)
                        .focused($focused)
                        .padding(.horizontal, 8).padding(.vertical, 8)
                    if text.isEmpty && labels.draft == nil {
                        Text(Self.placeholder).font(Theme.font(13.5)).foregroundStyle(Theme.faint)
                            .padding(.horizontal, 13).padding(.vertical, 8).allowsHitTesting(false)
                    }
                }
                .background(Theme.raised.opacity(0.6), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                .padding(.horizontal, 14)
                .frame(maxHeight: .infinity)
                if let d = labels.draft { draftBox(d).padding(.horizontal, 14).padding(.top, 10) }
                if let e = labels.describeError { InlineError(message: e).padding(.horizontal, 14).padding(.top, 10) }
                inherited(current).padding(.horizontal, 18).padding(.vertical, 12)
            }
        }
        .onAppear { if folder == nil { switchTo(folders.first ?? root) } }
        .onChange(of: text) { _, t in FolderNotes.write(t, to: current) }
        .animation(Theme.spring, value: labels.draft == nil)
    }

    static let placeholder = """
    e.g. This is Blade Ball on Roblox. Each round I parry the ball by pressing F just before it hits me, and dodge with Q.
    Call the arena “the platform”. Keep instructions short and about the goal, not the keys.
    """

    private func name(_ f: URL) -> String { f.standardizedFileURL.path == root.standardizedFileURL.path ? "Library" : f.lastPathComponent }

    private func switchTo(_ f: URL) {
        folder = f
        text = FolderNotes.read(f)
    }

    @ViewBuilder
    private func describeButton(_ current: URL) -> some View {
        if labels.describing {
            Button { labels.stopDescribing() } label: { Label("Stop", systemImage: "stop.fill") }.buttonStyle(.atQuiet)
        } else {
            Button {
                let recs = Array(target.recordings.prefix(3))
                labels.describe(recs, notes: FolderNotes.combined(for: target.recordings[0], root: root)) { result in
                    let t = result.trimmingCharacters(in: .whitespacesAndNewlines)
                    guard !t.isEmpty else { return }
                    text = text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? t : text + "\n\n" + t
                }
            } label: { Label("Describe what you see", systemImage: "eye") }
            .buttonStyle(.atSmall)
            .disabled(!labels.servers.ready || target.recordings.isEmpty)
            .help(labels.servers.ready ? "The model looks at a few frames and drafts notes for you to fix." : "Start a model server first.")
        }
    }

    private func draftBox(_ d: String) -> some View {
        HStack(alignment: .top, spacing: 10) {
            Image(systemName: "sparkles").font(.system(size: 11, weight: .semibold)).foregroundStyle(Theme.ai)
                .frame(width: 22, height: 22).background(Theme.ai.opacity(0.14), in: Circle())
            if d.isEmpty {
                HStack(spacing: 8) { ProgressView().controlSize(.small); Text("Looking at the footage…") }
                    .font(Theme.font(12.5)).foregroundStyle(Theme.muted).padding(.top, 2)
            } else {
                Text(d + " ▍").font(Theme.font(12.5)).foregroundStyle(Theme.text2).fixedSize(horizontal: false, vertical: true).padding(.top, 2)
            }
            Spacer(minLength: 0)
        }
        .padding(12)
        .frame(maxHeight: 180, alignment: .top)
        .background(Theme.ai.opacity(0.07), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .transition(.opacity)
    }

    /// Notes on folders further out, which apply too.
    @ViewBuilder
    private func inherited(_ current: URL) -> some View {
        let outer = outerNotes(current)
        if !outer.isEmpty {
            DisclosureGroup {
                VStack(alignment: .leading, spacing: 8) {
                    ForEach(outer, id: \.0) { f, t in
                        VStack(alignment: .leading, spacing: 2) {
                            Text(name(f)).font(Theme.font(11.5, .semibold)).foregroundStyle(Theme.muted)
                            Text(t).font(Theme.font(12)).foregroundStyle(Theme.text2).lineLimit(4)
                        }
                    }
                }
                .padding(.top, 6)
            } label: {
                Text("Also follows notes on \(outer.map { name($0.0) }.joined(separator: ", "))").font(Theme.font(12)).foregroundStyle(Theme.muted)
            }
        } else {
            Text("Saved with the folder as you type.").font(Theme.font(11.5)).foregroundStyle(Theme.faint)
        }
    }

    private func outerNotes(_ current: URL) -> [(URL, String)] {
        let rootPath = root.standardizedFileURL.path
        var out: [(URL, String)] = []
        var f = current.standardizedFileURL
        while f.path != rootPath, f.path.hasPrefix(rootPath), f.pathComponents.count > 1 {
            f = f.deletingLastPathComponent().standardizedFileURL
            let t = FolderNotes.read(f)
            if !t.isEmpty { out.insert((f, t), at: 0) }
        }
        return out
    }
}

// MARK: Review

/// What this run wrote: look at the moment, keep it, reword it or delete it.
struct LabelReviewPanel: View {
    let app: AppModel
    var body: some View {
        let labels = app.labels
        let multi = Set(labels.items.map(\.recording)).count > 1
        Panel(padding: 0) {
            VStack(alignment: .leading, spacing: 0) {
                HStack(spacing: 8) {
                    Text(labels.running ? "Writing instructions" : labels.items.isEmpty ? "Nothing to review yet" : "\(labels.items.count) instruction\(labels.items.count == 1 ? "" : "s") written")
                        .font(Theme.font(14, .semibold))
                    if labels.running { LiveDot(color: Theme.ai, size: 6) }
                    Spacer()
                    let unkept = labels.items.filter { !$0.kept }.count
                    if unkept > 0 {
                        Button("Keep all \(unkept)") { withAnimation(Theme.spring) { labels.keepAll() } }.buttonStyle(.atQuiet)
                            .help("Make them your own instructions, so a later run won't replace them.")
                    }
                }
                .padding(.horizontal, 18).padding(.top, 14).padding(.bottom, 10)
                ScrollViewReader { proxy in
                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: 10) {
                            if labels.items.isEmpty { empty(labels) }
                            ForEach(labels.items) { item in
                                ReviewRow(app: app, item: item, showName: multi).id(item.id)
                                    .transition(.opacity.combined(with: .move(edge: .bottom)))
                            }
                        }
                        .padding(.horizontal, 14).padding(.bottom, 14)
                    }
                    .scrollIndicators(.never)
                    .onChange(of: labels.items.count) { _, _ in
                        if labels.running, let id = labels.items.last?.id { withAnimation(Theme.spring) { proxy.scrollTo(id, anchor: .bottom) } }
                    }
                }
            }
        }
        .animation(Theme.spring, value: labels.items)
    }

    @ViewBuilder
    private func empty(_ labels: LabelController) -> some View {
        if labels.running {
            HStack(spacing: 10) {
                ProgressView().controlSize(.small)
                Text(labels.progress.status.isEmpty ? "Starting" : labels.progress.status).font(Theme.font(13)).foregroundStyle(Theme.muted)
            }
            .padding(.vertical, 8).padding(.horizontal, 4)
        } else {
            Text("Instructions appear here as they're written. Keep the good ones, fix the wording, or delete the wrong ones.")
                .font(Theme.font(13)).foregroundStyle(Theme.muted).fixedSize(horizontal: false, vertical: true)
                .padding(.vertical, 8).padding(.horizontal, 4)
        }
    }
}

private struct ReviewRow: View {
    let app: AppModel
    let item: LabelController.Item
    let showName: Bool
    @State private var editing = false
    @State private var draft = ""
    @State private var open = false
    @State private var hover = false
    @FocusState private var focused: Bool

    var body: some View {
        let seg = item.segment
        HStack(alignment: .top, spacing: 12) {
            Button { app.show(recording: item.recording, at: seg.start) } label: {
                MomentThumb(recording: item.recording, time: (seg.start + seg.end) / 2)
                    .frame(width: 112, height: 63)
                    .overlay(alignment: .bottomLeading) {
                        Text(seg.start.durationText).font(Theme.font(10.5, .semibold)).monospacedDigit()
                            .padding(.horizontal, 5).padding(.vertical, 2)
                            .background(.black.opacity(0.65), in: RoundedRectangle(cornerRadius: 4, style: .continuous))
                            .padding(4)
                    }
            }
            .buttonStyle(.plain)
            .help("Show this moment in the recording")
            VStack(alignment: .leading, spacing: 5) {
                HStack(spacing: 6) {
                    Text("\(seg.start.durationText)–\(seg.end.durationText)").monospacedDigit()
                    if showName { Text("· \(name)").lineLimit(1).truncationMode(.middle) }
                    if item.kept { Image(systemName: "checkmark.circle.fill").foregroundStyle(Theme.live).help("Kept") }
                }
                .font(Theme.font(11.5)).foregroundStyle(Theme.faint)
                if editing {
                    TextField("Instruction", text: $draft, axis: .vertical)
                        .textFieldStyle(DarkFieldStyle()).lineLimit(1 ... 4).focused($focused)
                        .onSubmit(save)
                        .onExitCommand { editing = false }
                } else {
                    Text(seg.text).font(Theme.font(14, .medium)).foregroundStyle(Theme.text).fixedSize(horizontal: false, vertical: true)
                        .onTapGesture(count: 2) { startEditing() }
                }
                if let o = seg.observation, !o.isEmpty {
                    Label { Text(o) } icon: { Image(systemName: "eye") }
                        .font(Theme.font(12)).foregroundStyle(Theme.muted).fixedSize(horizontal: false, vertical: true)
                }
                if let v = seg.variants, !v.isEmpty {
                    Button { withAnimation(Theme.snappy) { open.toggle() } } label: {
                        HStack(spacing: 4) {
                            Image(systemName: "chevron.right").font(.system(size: 9, weight: .bold)).rotationEffect(.degrees(open ? 90 : 0))
                            Text("\(v.count) other wording\(v.count == 1 ? "" : "s")")
                        }
                        .font(Theme.font(12, .medium)).foregroundStyle(Theme.ai)
                    }
                    .buttonStyle(.plain)
                    if open {
                        VStack(alignment: .leading, spacing: 3) {
                            ForEach(v, id: \.self) { Text("· \($0)").font(Theme.font(12.5)).foregroundStyle(Theme.text2) }
                        }
                        .transition(.opacity)
                    }
                }
            }
            Spacer(minLength: 0)
            actions.opacity(hover || editing ? 1 : 0.55)
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(hover ? Theme.raisedHover.opacity(0.7) : Theme.raised.opacity(0.5), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .onHover { hover = $0 }
    }

    private var name: String { app.library.all.first { $0.url == item.recording }?.meta.name ?? item.recording.deletingPathExtension().lastPathComponent }

    @ViewBuilder
    private var actions: some View {
        VStack(spacing: 4) {
            if editing {
                iconButton("checkmark", "Save", Theme.live, save)
                iconButton("xmark", "Cancel", Theme.muted) { editing = false }
            } else {
                if !item.kept { iconButton("checkmark", "Keep (it becomes yours, and a later run won't replace it)", Theme.live) { app.labels.keep(item) } }
                iconButton("pencil", "Edit the wording", Theme.text2, startEditing)
                iconButton("trash", "Delete", Theme.dangerText) { withAnimation(Theme.spring) { app.labels.delete(item) } }
            }
        }
    }

    private func iconButton(_ symbol: String, _ help: String, _ color: Color, _ action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Image(systemName: symbol).font(.system(size: 12, weight: .semibold)).foregroundStyle(color)
                .frame(width: 28, height: 26).background(Theme.raised, in: RoundedRectangle(cornerRadius: 7, style: .continuous))
        }
        .buttonStyle(.plain)
        .help(help)
    }

    private func startEditing() {
        draft = item.segment.text
        editing = true
        focused = true
    }

    private func save() {
        app.labels.edit(item, text: draft)
        editing = false
    }
}

/// A frame of a recording at a moment, made once and cached.
struct MomentThumb: View {
    let recording: URL
    let time: Double
    @State private var image: NSImage?

    private static let cache = NSCache<NSString, NSImage>()

    var body: some View {
        let key = "\(recording.path)|\(Int(time * 10))" as NSString
        ZStack {
            RoundedRectangle(cornerRadius: 7, style: .continuous).fill(Theme.raised)
            if let img = Self.cache.object(forKey: key) ?? image {
                Image(nsImage: img).resizable().aspectRatio(contentMode: .fill)
            } else {
                Image(systemName: "film").font(.system(size: 11)).foregroundStyle(Theme.faint)
            }
        }
        .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 7, style: .continuous).strokeBorder(Color.white.opacity(0.06)))
        .task(id: key) {
            if let hit = Self.cache.object(forKey: key) { image = hit; return }
            let gen = AVAssetImageGenerator(asset: AVURLAsset(url: recording.appendingPathComponent(RecordingPackage.video)))
            gen.maximumSize = CGSize(width: 256, height: 256)
            gen.appliesPreferredTrackTransform = true
            gen.requestedTimeToleranceBefore = CMTime(value: 1, timescale: 4)
            gen.requestedTimeToleranceAfter = CMTime(value: 1, timescale: 4)
            guard let cg = try? await gen.image(at: CMTime(seconds: time, preferredTimescale: 600)).image else { return }
            let img = NSImage(cgImage: cg, size: NSSize(width: cg.width, height: cg.height))
            Self.cache.setObject(img, forKey: key)
            withAnimation(.easeOut(duration: 0.2)) { image = img }
        }
    }
}

// MARK: Server

/// The model server: which one, whether it's answering, its model, and starting or testing it.
struct LabelServerPanel: View {
    let app: AppModel

    var body: some View {
        @Bindable var settings = app.settings
        let s = app.labels.servers
        let kind = s.config.kind
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 8) {
                Text("Model server").font(Theme.font(14, .semibold))
                Spacer()
                statusLine(s)
            }
            .padding(.horizontal, 18).padding(.top, 14).padding(.bottom, 10)
            kindPicker(s).padding(.horizontal, 14).padding(.bottom, 10)
            Rectangle().fill(Color.white.opacity(0.06)).frame(height: 1).padding(.leading, 18)
            VStack(alignment: .leading, spacing: 10) {
                HStack(spacing: 10) {
                    Text("Address").font(Theme.font(13)).foregroundStyle(Theme.muted).frame(width: 64, alignment: .leading)
                    TextField(kind.defaultURL, text: $settings.stored.labelServer.url)
                        .textFieldStyle(DarkFieldStyle())
                        .onSubmit { Task { await s.refresh() } }
                }
                if kind == .custom {
                    HStack(spacing: 10) {
                        Text("API key").font(Theme.font(13)).foregroundStyle(Theme.muted).frame(width: 64, alignment: .leading)
                        SecureField("Optional", text: $settings.stored.labelServer.apiKey)
                            .textFieldStyle(DarkFieldStyle())
                            .onSubmit { Task { await s.refresh() } }
                    }
                }
                HStack(spacing: 10) {
                    Text("Model").font(Theme.font(13)).foregroundStyle(Theme.muted).frame(width: 64, alignment: .leading)
                    modelMenu(s)
                }
                if kind == .splash, s.status != .online, s.splashApp != nil { splashStartMenu(s) }
            }
            .padding(.horizontal, 18).padding(.vertical, 12)
            buttons(s).padding(.horizontal, 18).padding(.bottom, 14)
            if let e = s.startError { InlineError(message: e).padding(.horizontal, 14).padding(.bottom, 12) }
            if let t = s.testResult {
                Text(t).font(Theme.font(12)).foregroundStyle(Theme.text2).fixedSize(horizontal: false, vertical: true)
                    .padding(.horizontal, 18).padding(.bottom, 14)
            }
            if let per = app.settings.stored.labelSecondsPerClip, s.status == .online {
                Text(String(format: "Last run: about %.0f s per clip.", per)).font(Theme.font(12)).foregroundStyle(Theme.faint)
                    .padding(.horizontal, 18).padding(.bottom, 14)
            }
            if case .offline = s.status, s.startError == nil {
                Text(hint(kind, s)).font(Theme.font(12)).foregroundStyle(Theme.muted).fixedSize(horizontal: false, vertical: true)
                    .padding(.horizontal, 18).padding(.bottom, 14)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Theme.surface, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 16, style: .continuous).strokeBorder(Theme.hairline))
        .task { if s.status == .unknown { await s.refresh() } }
        .animation(Theme.spring, value: s.status)
    }

    @ViewBuilder
    private func statusLine(_ s: LabelServers) -> some View {
        HStack(spacing: 6) {
            switch s.status {
            case .online:
                LiveDot(color: Theme.live, size: 7, pulsing: false)
                Text(s.ready ? "Ready" : "No vision model").foregroundStyle(s.ready ? Theme.live : Theme.warning)
            case .checking, .unknown:
                ProgressView().controlSize(.mini)
                Text("Checking").foregroundStyle(Theme.muted)
            case .offline:
                LiveDot(color: Theme.danger, size: 7, pulsing: false)
                Text("Not running").foregroundStyle(Theme.dangerText)
            }
            Button { Task { await s.refresh() } } label: { Image(systemName: "arrow.clockwise").font(.system(size: 11, weight: .semibold)) }
                .buttonStyle(.plain).foregroundStyle(Theme.muted).help("Check again")
        }
        .font(Theme.font(12, .medium))
    }

    private func kindPicker(_ s: LabelServers) -> some View {
        HStack(spacing: 2) {
            ForEach(LabelServerConfig.Kind.allCases) { k in
                let on = k == s.config.kind
                Button { withAnimation(Theme.spring) { s.choose(k) } } label: {
                    HStack(spacing: 5) {
                        if s.running.contains(k) { Circle().fill(Theme.live).frame(width: 6, height: 6) }
                        Text(k.title)
                    }
                    .font(Theme.font(12.5, on ? .semibold : .medium))
                    .foregroundStyle(on ? Color.black : Theme.muted)
                    .frame(maxWidth: .infinity).frame(height: 28)
                    .background { if on { RoundedRectangle(cornerRadius: 7, style: .continuous).fill(Theme.text) } }
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .help(s.running.contains(k) ? "\(k.title) is running" : k == .custom ? "Any server with an OpenAI-style API" : "")
            }
        }
        .padding(3)
        .background(Theme.raised, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
    }

    @ViewBuilder
    private func modelMenu(_ s: LabelServers) -> some View {
        let current = s.model
        if s.models.isEmpty {
            Text(s.status == .online ? "No models loaded" : current.isEmpty ? "—" : current)
                .font(Theme.font(13)).foregroundStyle(Theme.faint).lineLimit(1).truncationMode(.middle)
        } else {
            Menu {
                ForEach(s.models, id: \.id) { m in
                    Button { s.chooseModel(m.id) } label: {
                        Text(m.id + (m.vision == false ? " (can't see images)" : "") + (m.loaded == true ? " · loaded" : ""))
                    }
                    .disabled(m.vision == false)
                }
            } label: {
                Text(current.isEmpty ? "Choose a model" : current).font(Theme.font(13)).lineLimit(1).truncationMode(.middle)
            }
            .menuStyle(.borderlessButton)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private func splashStartMenu(_ s: LabelServers) -> some View {
        let all = s.splashModels.filter(\.vision)
        return HStack(spacing: 10) {
            Text("Start with").font(Theme.font(13)).foregroundStyle(Theme.muted).frame(width: 64, alignment: .leading)
            if all.isEmpty {
                Text("No Splash model can see images").font(Theme.font(12.5)).foregroundStyle(Theme.faint)
            } else {
                Menu {
                    ForEach(all) { m in Button(m.id) { s.splashStartModel = m } }
                } label: {
                    Text(s.splashStartModel?.title ?? "Choose").font(Theme.font(13)).lineLimit(1).truncationMode(.middle)
                }
                .menuStyle(.borderlessButton)
                .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
    }

    @ViewBuilder
    private func buttons(_ s: LabelServers) -> some View {
        let kind = s.config.kind
        HStack(spacing: 8) {
            if s.status != .online, s.canStart(kind) {
                Button { Task { await s.start() } } label: {
                    if s.starting {
                        HStack(spacing: 6) { ProgressView().controlSize(.mini); Text(kind == .splash ? "Loading model…" : "Starting…") }
                    } else { Label("Start \(kind.title)", systemImage: "play.fill") }
                }
                .buttonStyle(.atSmallPrimary)
                .disabled(s.starting)
            }
            if s.startedSplash {
                Button("Stop server") { s.stopStartedServer() }.buttonStyle(.atSmall)
                    .help("Stops the Splash server AgentTrainer started and gives its memory back. It also stops when AgentTrainer quits.")
            }
            if s.status == .online {
                Button { Task { await s.test(image: testImage()) } } label: {
                    if s.testing { HStack(spacing: 6) { ProgressView().controlSize(.mini); Text("Testing…") } } else { Label("Test", systemImage: "checkmark.seal") }
                }
                .buttonStyle(.atSmall)
                .disabled(!s.ready || s.testing)
                .help("Sends one frame and shows what the model says, and how long it took.")
            }
            Spacer(minLength: 0)
        }
    }

    private func hint(_ kind: LabelServerConfig.Kind, _ s: LabelServers) -> String {
        switch kind {
        case .splash: s.splashApp == nil ? "Install Splash, download a model that can see images (like Inkling 2 Mini), then start it here." : "AgentTrainer can start Splash's server with a model that can see images, and stops it when you quit."
        case .lmStudio: s.lmsTool == nil ? "Open LM Studio, load a vision model and start its server (Developer tab)." : "Load a vision model in LM Studio. Start runs its server."
        case .ollama: s.ollamaApp == nil ? "Install Ollama and pull a vision model, e.g. ollama pull qwen2.5vl." : "Pull a vision model, e.g. ollama pull qwen2.5vl. Start opens Ollama."
        case .custom: "Any server with an OpenAI-style API (/v1/chat/completions) and a model that can see images."
        }
    }

    /// A frame from the newest recording, so the test looks like real work.
    private func testImage() -> Data? {
        guard let r = app.library.all.max(by: { $0.meta.createdAt < $1.meta.createdAt }) else { return nil }
        let gen = AVAssetImageGenerator(asset: AVURLAsset(url: r.url.appendingPathComponent(RecordingPackage.video)))
        gen.maximumSize = CGSize(width: 640, height: 640)
        let t = CMTime(seconds: r.meta.duration / 2, preferredTimescale: 600)
        guard let cg = try? gen.copyCGImage(at: t, actualTime: nil) else { return nil }
        return AutoLabeler.jpeg(cg)
    }
}

// MARK: Options

struct LabelOptionsPanel: View {
    let app: AppModel
    let recordings: [LibraryRecording]
    @State private var advanced = false

    var body: some View {
        @Bindable var settings = app.settings
        let o = settings.stored.labelOptions
        VStack(alignment: .leading, spacing: 14) {
            Rows(title: "Quality", footer: o.quality?.note ?? "Your own mix (see Advanced).") {
                Segmented(options: LabelQuality.allCases.map { (Optional($0), $0.title) },
                          selection: Binding(get: { o.quality }, set: { if let q = $0 { settings.stored.labelOptions.apply(q) } }), compact: true)
            }
            Rows(footer: detailNote(o.detail)) {
                VStack(alignment: .leading, spacing: 8) {
                    Text("New instruction").font(Theme.font(14)).foregroundStyle(Theme.text)
                    Segmented(options: [(LabelDetail.fine, "Often"), (.normal, "Once per goal"), (.broad, "Rarely")], selection: $settings.stored.labelOptions.detail, compact: true)
                }
                Toggle(isOn: $settings.stored.labelOptions.replaceAutomatic) {
                    Row(title: "Replace earlier automatic ones", detail: "Yours are always kept.")
                }
                Toggle(isOn: $settings.stored.labelOptions.onlyUnlabelled) {
                    Row(title: "Only recordings without instructions")
                }
            }
            .toggleStyle(.oled)
            VStack(alignment: .leading, spacing: 0) {
                Button { withAnimation(Theme.snappy) { advanced.toggle() } } label: {
                    HStack(spacing: 6) {
                        Image(systemName: "chevron.right").font(.system(size: 10, weight: .bold)).rotationEffect(.degrees(advanced ? 90 : 0))
                        Text("Advanced").font(Theme.font(13, .medium))
                        Spacer()
                    }
                    .foregroundStyle(Theme.muted).padding(.horizontal, 6).padding(.vertical, 4).contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                if advanced {
                    Rows {
                        Row(title: "Wordings", detail: "Extra ways to say each instruction") {
                            NumberStepper(value: $settings.stored.labelOptions.variations, range: 0 ... 8)
                        }
                        Row(title: "Frame detail") {
                            Segmented(options: [(LabelVideoDetail.standard, "Standard"), (.high, "High")], selection: $settings.stored.labelOptions.video, compact: true)
                        }
                        Toggle(isOn: $settings.stored.labelOptions.doubleCheck) {
                            Row(title: "Double-check", detail: "A second look checks each instruction against its clip.")
                        }
                        Row(title: "At the same time", detail: "Recordings labelled side by side") {
                            NumberStepper(value: $settings.stored.labelOptions.parallel, range: 1 ... 4)
                        }
                    }
                    .toggleStyle(.oled)
                    .padding(.top, 8)
                    .transition(.opacity)
                }
            }
            estimate(o)
        }
    }

    func detailNote(_ d: LabelDetail) -> String {
        switch d {
        case .fine: "A new instruction every few seconds: each turn, jump or pickup."
        case .normal: "About one instruction per goal, every 5 to 15 seconds."
        case .broad: "Long stretches under one broad goal."
        }
    }

    /// Time for the run, from this server's measured speed when there is one.
    @ViewBuilder
    func estimate(_ o: LabelOptions) -> some View {
        let footage = recordings.reduce(0) { $0 + $1.meta.duration }
        let clips = max(1, footage / o.detail.seconds)
        let measured = app.settings.stored.labelSecondsPerClip
        let perClip = (measured ?? (o.video == .high ? 18 : 11)) * (o.doubleCheck ? 1.5 : 1)
        let side = Double(max(1, min(o.parallel, recordings.count)))
        let total = clips * perClip / (1 + 0.6 * (side - 1))
        HStack(alignment: .top, spacing: 8) {
            Image(systemName: "clock").font(.system(size: 12)).padding(.top, 1)
            VStack(alignment: .leading, spacing: 2) {
                Text("About \(LabelProgressLine.left(total)) for \(footage.durationText) of footage")
                Text(measured != nil ? "From your server's speed last time (\(String(format: "%.0f", measured!)) s a clip)." : "A rough guess until the first run measures your server.")
                    .font(Theme.font(11.5)).foregroundStyle(Theme.faint)
            }
        }
        .font(Theme.font(12.5)).foregroundStyle(Theme.muted)
        .padding(.horizontal, 6)
    }
}
