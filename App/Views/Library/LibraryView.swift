import ATCapture
import ATCore
import ImageIO
import SwiftUI

struct LibraryView: View {
    @Bindable var app: AppModel
    // Selection, open folders and search live on the app model, so they survive switching tabs.
    private var selection: Set<URL> { get { app.libraryUI.selection } nonmutating set { app.libraryUI.selection = newValue } }
    private var anchor: URL? { get { app.libraryUI.anchor } nonmutating set { app.libraryUI.anchor = newValue } }
    private var expanded: Set<URL> { get { app.libraryUI.expanded } nonmutating set { app.libraryUI.expanded = newValue } }
    private var search: String { get { app.libraryUI.search } nonmutating set { app.libraryUI.search = newValue } }
    @State private var newFolderParent: URL?
    @State private var importingVideos = false
    @State private var videoImport: String?
    @State private var renaming: URL?
    @State private var renamingMany: [URL] = []
    @State private var instructionFor: [URL] = []
    @State private var nameField = ""
    @State private var confirmTrash: [URL] = []
    /// The search text once typing pauses (what the sidebar is filtered by).
    @State private var query = ""

    private var lib: LibraryStore { app.library }

    var body: some View {
        HStack(spacing: 0) {
            sidebar.frame(width: 360).riseIn()
            Rectangle().fill(Theme.hairline).frame(width: 1)
            // Plays once when the tab opens; picking another recording swaps the content without a fade.
            detail.frame(maxWidth: .infinity, maxHeight: .infinity).riseIn(0.06)
        }
        .onAppear {
            lib.refreshInBackground()
            if expanded.isEmpty, let first = lib.tree.children.first { expanded.insert(first.url) }
            if CommandLine.arguments.contains("--open-first-recording"), selection.isEmpty, let r = visibleOrder.first ?? lib.all.first?.url { selection = [r] }
            if CommandLine.arguments.contains("--arm-first-recording"), let r = lib.all.first(where: { selection.contains($0.url) }) { app.replay.arm(r) }
        }
        .onChange(of: lib.all) { _, recs in
            let present = Set(recs.map(\.url))
            selection = selection.filter(present.contains)
            app.replay.relocate(in: recs)
        }
        .alert("New folder", isPresented: Binding(get: { newFolderParent != nil }, set: { if !$0 { newFolderParent = nil } })) {
            TextField("Name", text: $nameField)
            Button("Create") {
                if let p = newFolderParent, let made = lib.createFolder(nameField, in: p) { expanded.formUnion([p, made]) }
                nameField = ""
            }
            Button("Cancel", role: .cancel) { nameField = "" }
        }
        .alert("Rename", isPresented: Binding(get: { renaming != nil }, set: { if !$0 { renaming = nil } })) {
            TextField("Name", text: $nameField)
            Button("Rename") {
                if let u = renaming {
                    let wasSelected = selection.contains(u)
                    let new = lib.rename([u], base: nameField)
                    if wasSelected { selection = Set(new) }
                }
                nameField = ""
            }
            Button("Cancel", role: .cancel) { nameField = "" }
        }
        .alert("Rename \(renamingMany.count) recordings", isPresented: Binding(get: { !renamingMany.isEmpty }, set: { if !$0 { renamingMany = [] } })) {
            TextField("Name", text: $nameField)
            Button("Rename") { selection = Set(lib.rename(renamingMany, base: nameField)); nameField = "" }
            Button("Cancel", role: .cancel) { nameField = "" }
        } message: {
            Text("They will be named “\(nameField.isEmpty ? "Name" : nameField) 1”, “… 2” and so on, in list order.")
        }
        .alert("Manual Label for \(instructionFor.count) recording\(instructionFor.count == 1 ? "" : "s")", isPresented: Binding(get: { !instructionFor.isEmpty }, set: { if !$0 { instructionFor = [] } })) {
            TextField("e.g. Drive along the road", text: $nameField)
            Button("Set") { lib.setInstruction(nameField, for: instructionFor); nameField = "" }
            Button("Cancel", role: .cancel) { nameField = "" }
        } message: {
            Text("Applies to the whole of each recording and replaces any earlier whole-recording instruction. Leave empty to remove it. Timed instructions are kept.")
        }
        .sheet(item: $app.autoLabelTarget) { t in AutoLabelSheet(app: app, target: t) }
        .confirmationDialog(confirmTrash.count == 1 ? "Move to Trash?" : "Move \(confirmTrash.count) items to Trash?",
                            isPresented: Binding(get: { !confirmTrash.isEmpty }, set: { if !$0 { confirmTrash = [] } })) {
            Button("Move to Trash", role: .destructive) { lib.trash(confirmTrash); selection.subtract(confirmTrash); confirmTrash = [] }
        } message: {
            Text(confirmTrash.count == 1 ? "“\(confirmTrash.first?.deletingPathExtension().lastPathComponent ?? "")” will be moved to the Trash. You can restore it from there."
                 : "\(confirmTrash.count) items will be moved to the Trash. You can restore them from there.")
        }
    }

    // MARK: Data

    /// One line of the sidebar. The tree is flattened into these so the list stays lazy: only the
    /// rows on screen are built, however many recordings an open folder holds.
    private enum Row: Identifiable {
        case folder(url: URL, name: String, icon: String, count: Int, depth: Int, isFolder: Bool, open: Bool)
        case recording(LibraryRecording, depth: Int)
        case empty(URL, depth: Int)

        var id: String {
            switch self {
            case .folder(let u, _, _, _, _, _, _): "f:" + u.path
            case .recording(let r, _): "r:" + r.url.path
            case .empty(let u, _): "e:" + u.path
            }
        }
    }

    private var searching: Bool { !query.isEmpty }

    private func matches(_ r: LibraryRecording) -> Bool {
        r.meta.name.localizedCaseInsensitiveContains(query) || r.meta.target.displayName.localizedCaseInsensitiveContains(query)
    }

    private func isOpen(_ url: URL) -> Bool { searching || expanded.contains(url) }

    /// The sidebar's rows. While searching, every folder with a match is open, folders without
    /// one are hidden, and the counts are the number of matches.
    private var rows: [Row] {
        let searching = searching
        func recs(_ url: URL, all: Bool = false) -> [LibraryRecording] {
            let a = lib.recordings(in: url)
            return searching && !all ? a.filter(matches) : a
        }
        var out: [Row] = []
        let root = lib.fs.root
        let rootRecs = recs(root)
        if !rootRecs.isEmpty || (!searching && lib.tree.recordingCount > 0) {
            let open = isOpen(root)
            out.append(.folder(url: root, name: "Unsorted", icon: "tray", count: searching ? rootRecs.count : lib.tree.recordingCount, depth: 0, isFolder: false, open: open))
            if open { out += rootRecs.map { .recording($0, depth: 0) } }
        }
        // A folder whose name matches shows everything in it.
        func walk(_ f: LibraryFolder, _ depth: Int, all: Bool = false) -> (rows: [Row], count: Int) {
            let open = isOpen(f.url)
            // Closed folders (when not searching) don't need their insides worked out.
            guard open else {
                return ([.folder(url: f.url, name: f.name, icon: "folder", count: lib.totalCount(f.url), depth: depth, isFolder: true, open: false)], 0)
            }
            let all = all || (searching && f.name.localizedCaseInsensitiveContains(query))
            let own = recs(f.url, all: all)
            let kids = f.children.map { walk($0, depth + 1, all: all) }
            let count = searching ? own.count + kids.reduce(0) { $0 + $1.count } : lib.totalCount(f.url)
            if searching && count == 0 { return ([], 0) }
            var r: [Row] = [.folder(url: f.url, name: f.name, icon: "folder", count: count, depth: depth, isFolder: true, open: true)]
            r += own.map { .recording($0, depth: depth) }
            r += kids.flatMap(\.rows)
            if !searching && own.isEmpty && f.children.isEmpty { r.append(.empty(f.url, depth: depth)) }
            return (r, count)
        }
        for f in lib.tree.children { out += walk(f, 0).rows }
        return out
    }

    /// Recordings in the order they appear in the sidebar (for ⇧-click ranges and ⌘A).
    private var visibleOrder: [URL] {
        rows.compactMap { if case .recording(let r, _) = $0 { r.url } else { nil } }
    }

    private var selected: [LibraryRecording] { lib.all.filter { selection.contains($0.url) } }

    private func click(_ url: URL) {
        let flags = NSEvent.modifierFlags
        if flags.contains(.command) {
            if selection.contains(url) { selection.remove(url) } else { selection.insert(url) }
            anchor = url
        } else if flags.contains(.shift), let a = anchor {
            let order = visibleOrder
            if let i = order.firstIndex(of: a), let j = order.firstIndex(of: url) { selection = Set(order[min(i, j) ... max(i, j)]) }
        } else {
            selection = [url]
            anchor = url
        }
    }

    private func toggle(_ url: URL) {
        withAnimation(.easeOut(duration: 0.18)) { if expanded.contains(url) { expanded.remove(url) } else { expanded.insert(url) } }
    }

    // MARK: Sidebar

    /// Where imported videos go: the selected folder, the selected recording's folder, or the Library itself.
    private var importFolder: URL {
        guard let u = selection.first else { return lib.fs.root }
        var isDir: ObjCBool = false
        if u.pathExtension != RecordingPackage.fileExtension, FileManager.default.fileExists(atPath: u.path, isDirectory: &isDir), isDir.boolValue { return u }
        return u.deletingLastPathComponent()
    }

    private func importVideos(_ urls: [URL]) {
        let folder = importFolder
        videoImport = "Importing \(urls.count) video\(urls.count == 1 ? "" : "s")…"
        Task {
            var done = 0, failed: [String] = []
            for u in urls {
                let scoped = u.startAccessingSecurityScopedResource()
                let r = await Task.detached { Result { try VideoImporter.importVideo(u, into: folder) } }.value
                if scoped { u.stopAccessingSecurityScopedResource() }
                if case .failure(let e) = r { failed.append("\(u.lastPathComponent): \(e.localizedDescription)") } else { done += 1 }
                videoImport = "Imported \(done) of \(urls.count)…"
            }
            lib.refresh()
            videoImport = failed.isEmpty ? nil : failed.joined(separator: "\n")
            if failed.isEmpty { return }
            try? await Task.sleep(for: .seconds(8))
            videoImport = nil
        }
    }

    private var sidebar: some View {
        VStack(spacing: 0) {
            HStack(spacing: 8) {
                HStack(spacing: 8) {
                    Image(systemName: "magnifyingglass").font(.system(size: 12, weight: .medium)).foregroundStyle(Theme.muted)
                    TextField("Search", text: $app.libraryUI.search).textFieldStyle(.plain).font(Theme.font(13.5))
                    if !search.isEmpty {
                        Button { search = "" } label: { Image(systemName: "xmark.circle.fill").foregroundStyle(Theme.muted) }.buttonStyle(.plain)
                    }
                }
                .padding(.horizontal, 12).frame(height: 34)
                .background(Theme.raised, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                Button { nameField = ""; newFolderParent = lib.fs.root } label: { Image(systemName: "folder.badge.plus").font(.system(size: 14)) }
                    .buttonStyle(ATButtonStyle(kind: .secondary, height: 34)).help("New folder")
                Button { importingVideos = true } label: { Image(systemName: "film.stack").font(.system(size: 13)) }
                    .buttonStyle(ATButtonStyle(kind: .secondary, height: 34))
                    .help("Import videos: gameplay without recorded input. A labeller model can guess their inputs so they can join training.")
                    .disabled(videoImport != nil)
            }
            .padding(.horizontal, 16).padding(.top, 18).padding(.bottom, 10)
            // Filter once typing pauses, not on every keystroke.
            .task(id: search) {
                let q = search.trimmingCharacters(in: .whitespaces)
                if !q.isEmpty { try? await Task.sleep(for: .milliseconds(120)) }
                guard !Task.isCancelled else { return }
                query = q
            }
            .fileImporter(isPresented: $importingVideos, allowedContentTypes: [.movie], allowsMultipleSelection: true) { result in
                guard case .success(let urls) = result, !urls.isEmpty else { return }
                importVideos(urls)
            }
            if let videoImport {
                Text(videoImport).font(Theme.font(12)).foregroundStyle(Theme.muted).padding(.horizontal, 16).padding(.bottom, 6)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }

            if let e = lib.lastError {
                HStack(alignment: .top, spacing: 8) {
                    Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(Theme.warning).font(.system(size: 12))
                    Text(e).font(Theme.font(12)).foregroundStyle(Theme.text2).fixedSize(horizontal: false, vertical: true)
                    Spacer(minLength: 4)
                    Button { lib.lastError = nil } label: { Image(systemName: "xmark").font(.system(size: 10, weight: .bold)) }.buttonStyle(.atQuiet)
                }
                .padding(10)
                .background(Theme.warning.opacity(0.12), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                .padding(.horizontal, 16).padding(.bottom, 8)
            }

            ScrollViewReader { proxy in
            ScrollView {
                let list = rows
                LazyVStack(alignment: .leading, spacing: 2) {
                    ForEach(list) { row in
                        switch row {
                        case let .folder(url, name, icon, count, depth, isFolder, open):
                            folderRow(url: url, name: name, icon: icon, count: count, depth: depth, isFolder: isFolder, open: open)
                        case let .recording(r, depth):
                            recordingRow(r, depth: depth)
                        case let .empty(_, depth):
                            Text("Empty — drag recordings here").font(Theme.font(12)).foregroundStyle(Theme.faint)
                                .padding(.leading, 34 + CGFloat(depth) * 16).frame(height: 26)
                        }
                    }
                    if list.isEmpty {
                        VStack(spacing: 10) {
                            Image(systemName: searching ? "magnifyingglass" : "film.stack").font(.system(size: 28, weight: .light)).foregroundStyle(Theme.faint)
                            Text(searching ? "No results for “\(query)”" : "No recordings yet").font(Theme.font(14, .semibold)).multilineTextAlignment(.center)
                            Text(searching ? "Search looks at folder names, recording names and apps." : "Record something in the Record tab.").font(Theme.font(12.5)).foregroundStyle(Theme.muted)
                        }
                        .frame(maxWidth: .infinity).padding(.top, 60).padding(.horizontal, 20)
                    }
                }
                .padding(.horizontal, 10).padding(.bottom, 12)
            }
            .scrollIndicators(.never)
            // Coming back to the tab: bring the selected recording into view.
            .onAppear {
                if let u = anchor.flatMap({ selection.contains($0) ? $0 : nil }) ?? visibleOrder.first(where: selection.contains) {
                    proxy.scrollTo("r:" + u.path, anchor: .center)
                }
            }
            }
            .focusable()
            .focusEffectDisabled()
            .onDeleteCommand { if !selection.isEmpty { confirmTrash = selected.map(\.url) } }
            .onCommand(#selector(NSResponder.selectAll(_:))) { selection = Set(visibleOrder) }

            Rectangle().fill(Theme.hairline).frame(height: 1)
            HStack {
                Text(footer).font(Theme.font(12)).foregroundStyle(Theme.muted).contentTransition(.numericText())
                Spacer()
            }
            .padding(.horizontal, 18).frame(height: 40)
        }
    }

    private var footer: String {
        let total = lib.all.reduce(0) { $0 + $1.meta.duration }
        let base = "\(lib.all.count) recordings · \(total.durationText)"
        return selection.count > 1 ? "\(selection.count) selected · " + base : base + " · ⌘-click to select several"
    }

    private func folderRow(url: URL, name: String, icon: String, count: Int, depth: Int, isFolder: Bool, open: Bool) -> some View {
        Button { toggle(url) } label: {
            HStack(spacing: 9) {
                Image(systemName: "chevron.right").font(.system(size: 10, weight: .bold)).foregroundStyle(Theme.muted)
                    .rotationEffect(.degrees(open ? 90 : 0))
                Image(systemName: open && isFolder ? "folder.fill" : icon).font(.system(size: 14)).foregroundStyle(Theme.text2).frame(width: 18)
                Text(name).font(Theme.font(14, .semibold)).lineLimit(1)
                Spacer(minLength: 4)
                Text("\(count)").font(Theme.font(12)).monospacedDigit().foregroundStyle(Theme.muted)
            }
            .padding(.leading, 10 + CGFloat(depth) * 16).padding(.trailing, 10)
            .frame(height: 38)
            .contentShape(Rectangle())
        }
        .buttonStyle(RowButtonStyle())
        .dropDestination(for: URL.self) { urls, _ in
            lib.move(urls.filter { $0 != url }, into: url)
            withAnimation(.easeOut(duration: 0.18)) { _ = expanded.insert(url) }
            return true
        }
        .contextMenu {
            Button("New Folder Inside…") { nameField = ""; newFolderParent = url }
            let inside = recordingsInside(url)
            Button(inside.isEmpty ? "Auto Label Folder…" : "Auto Label Folder (\(inside.count))…") {
                app.autoLabelTarget = AutoLabelTarget(recordings: inside, folder: url)
            }
            .disabled(inside.isEmpty)
            if isFolder {
                Button("Rename…") { nameField = name; renaming = url }
                Menu("Move To") { moveTargets(for: [url]) }
            }
            Button("Show in Finder") { NSWorkspace.shared.activateFileViewerSelecting([url]) }
            if isFolder {
                Divider()
                Button("Move to Trash…", role: .destructive) { confirmTrash = [url] }
            }
        }
    }

    private func recordingRow(_ r: LibraryRecording, depth: Int) -> some View {
        let on = selection.contains(r.url)
        return Button { click(r.url) } label: {
            HStack(spacing: 10) {
                AsyncThumb(url: r.thumbnail).frame(width: 48, height: 28)
                VStack(alignment: .leading, spacing: 1) {
                    Text(r.meta.name).font(Theme.font(13, .medium)).lineLimit(1).truncationMode(.middle)
                    HStack(spacing: 6) {
                        Text(r.meta.duration.durationText).font(Theme.font(11.5)).foregroundStyle(Theme.muted)
                        if r.meta.isCorrectionRun { CorrectionTag(model: r.meta.modelName, compact: true) }
                    }
                }
                Spacer(minLength: 0)
                if app.replay.isArmed(r.url) {
                    Image(systemName: app.replay.isActive ? "dot.radiowaves.left.and.right" : "play.circle.fill")
                        .font(.system(size: 13)).foregroundStyle(Theme.live)
                        .help("Armed for replay · \(app.settings.stored.replayHotkey.display)")
                }
            }
            .padding(.leading, 34 + CGFloat(depth) * 16).padding(.trailing, 10).padding(.vertical, 6)
            .contentShape(Rectangle())
        }
        .buttonStyle(RowButtonStyle(selected: on))
        .draggable(r.url)
        .contextMenu {
            let targets = on ? selected.map(\.url) : [r.url]
            if targets.count == 1 {
                Button("Rename…") { nameField = r.meta.name; renaming = r.url }
            } else {
                Button("Rename \(targets.count) Recordings…") { nameField = ""; renamingMany = targets }
            }
            Button(targets.count == 1 ? "Auto Label…" : "Auto Label \(targets.count)…") { app.autoLabelTarget = AutoLabelTarget(recordings: targets) }
            Menu(targets.count == 1 ? "Split Into Parts" : "Split \(targets.count) Into Parts") {
                ForEach([1.0, 2, 3, 5, 10], id: \.self) { m in
                    Button("About \(String(format: "%g", m)) min each") {
                        var o = app.settings.stored.split
                        o.minutes = m
                        for u in targets { app.library.split(u, options: o) }
                    }
                }
            }
            Button(targets.count == 1 ? "Manual Label…" : "Manual Label \(targets.count)…") { nameField = ""; instructionFor = targets }
            if targets.count == 1 {
                Button("Arm for Replay (\(app.settings.stored.replayHotkey.display))") { withAnimation(Theme.spring) { app.replay.arm(r) } }
                    .disabled(app.replay.isActive || app.replay.isArmed(r.url))
            }
            Menu(targets.count == 1 ? "Move To" : "Move \(targets.count) To") { moveTargets(for: targets) }
            Button("Show in Finder") { NSWorkspace.shared.activateFileViewerSelecting(targets) }
            Divider()
            Button(targets.count == 1 ? "Move to Trash…" : "Move \(targets.count) to Trash…", role: .destructive) { confirmTrash = targets }
        }
    }

    /// Every recording in a folder and the folders inside it, in library order.
    private func recordingsInside(_ folder: URL) -> [URL] {
        let p = folder.standardizedFileURL.path + "/"
        return lib.all.filter { $0.url.standardizedFileURL.path.hasPrefix(p) }.map(\.url)
    }

    @ViewBuilder
    func moveTargets(for urls: [URL]) -> some View {
        ForEach(lib.flatFolders, id: \.url) { t in
            Button(String(repeating: "    ", count: t.depth) + t.name) { lib.move(urls, into: t.url); expanded.formUnion(lib.ancestors(of: t.url) + [t.url]) }
                .disabled(urls.allSatisfy { u in t.url == u.deletingLastPathComponent().standardizedFileURL || t.url.path.hasPrefix(u.path + "/") || t.url == u })
        }
    }

    // MARK: Detail

    @ViewBuilder
    private var detail: some View {
        let sel = selected
        ZStack {
            if sel.count == 1, let r = sel.first {
                RecordingDetailView(app: app, recording: r,
                                    onRename: { nameField = r.meta.name; renaming = r.url },
                                    onTrash: { confirmTrash = [r.url] })
                    .id(r.url)
                    .transition(.identity)
            } else if sel.count > 1 {
                VStack(spacing: 18) {
                    ZStack {
                        ForEach(0 ..< min(3, sel.count), id: \.self) { i in
                            AsyncThumb(url: sel[i].thumbnail, maxPixel: 400).frame(width: 150, height: 86)
                                .rotationEffect(.degrees(Double(i - 1) * 6))
                                .offset(x: CGFloat(i - 1) * 26)
                                .shadow(color: .black.opacity(0.6), radius: 12, y: 6)
                        }
                    }
                    .frame(height: 120)
                    Text("\(sel.count) recordings selected").displayStyle(32)
                    Text("\(sel.reduce(0) { $0 + $1.meta.duration }.durationText) in total").font(Theme.font(14)).foregroundStyle(Theme.muted)
                    HStack(spacing: 8) {
                        Menu { moveTargets(for: sel.map(\.url)) } label: { Text("Move to…") }.menuStyle(.button).buttonStyle(.atSecondary).fixedSize()
                        Button("Rename…") { nameField = ""; renamingMany = sel.map(\.url) }.buttonStyle(.atSecondary)
                        Button { nameField = ""; instructionFor = sel.map(\.url) } label: { Label("Manual Label…", systemImage: "character.cursor.ibeam") }
                            .buttonStyle(.atSecondary)
                            .help("Write one instruction for the whole of each recording")
                        Button { app.autoLabelTarget = AutoLabelTarget(recordings: sel.map(\.url)) } label: { Label("Auto Label…", systemImage: "sparkles") }
                            .buttonStyle(.atSecondary)
                        Button("Move to Trash…") { confirmTrash = sel.map(\.url) }.buttonStyle(.atDestructive)
                    }
                    Text("⌘-click or ⇧-click to change the selection.").font(Theme.font(12)).foregroundStyle(Theme.faint)
                }
                .padding(32)
                .transition(.identity)
            } else {
                VStack(spacing: 12) {
                    Image(systemName: "film").font(.system(size: 36, weight: .light)).foregroundStyle(Theme.faint)
                    Text("No recording selected").font(Theme.font(17, .semibold))
                    Text("Open a folder and pick a recording to play it and edit its instructions.").font(Theme.font(13)).foregroundStyle(Theme.muted)
                }
                .transition(.identity)
            }
        }
    }
}

/// Recording thumbnails, shrunk to the size they're shown at and kept in memory, so reopening a
/// folder or scrolling back doesn't decode the 480-px JPEGs again.
enum ThumbCache {
    private static let cache: NSCache<NSString, NSImage> = { let c = NSCache<NSString, NSImage>(); c.countLimit = 2000; return c }()

    static func cached(_ url: URL, maxPixel: Int) -> NSImage? { cache.object(forKey: key(url, maxPixel)) }

    static func load(_ url: URL, maxPixel: Int) async -> NSImage? {
        if let hit = cached(url, maxPixel: maxPixel) { return hit }
        let img = await Task.detached(priority: .utility) { () -> NSImage? in
            guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
                  let cg = CGImageSourceCreateThumbnailAtIndex(src, 0, [
                      kCGImageSourceCreateThumbnailFromImageAlways: true,
                      kCGImageSourceThumbnailMaxPixelSize: maxPixel,
                      kCGImageSourceCreateThumbnailWithTransform: true,
                      kCGImageSourceShouldCacheImmediately: true,
                  ] as CFDictionary) else { return nil }
            return NSImage(cgImage: cg, size: NSSize(width: cg.width, height: cg.height))
        }.value
        if let img { cache.setObject(img, forKey: key(url, maxPixel)) }
        return img
    }

    private static func key(_ url: URL, _ maxPixel: Int) -> NSString { "\(maxPixel)|\(url.path)" as NSString }
}

struct AsyncThumb: View {
    let url: URL
    /// Longest side to decode at, in pixels (about twice the shown size).
    var maxPixel = 160
    @State private var image: NSImage?
    var body: some View {
        ZStack {
            RoundedRectangle(cornerRadius: 6, style: .continuous).fill(Theme.raised)
            // A cached thumbnail shows in the very first frame, with no placeholder flash.
            if let image = ThumbCache.cached(url, maxPixel: maxPixel) ?? image {
                Image(nsImage: image).resizable().interpolation(.high).aspectRatio(contentMode: .fill)
            } else {
                Image(systemName: "film").font(.system(size: 11)).foregroundStyle(Theme.faint)
            }
        }
        .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 6, style: .continuous).strokeBorder(Color.white.opacity(0.06)))
        .task(id: url) {
            if let hit = ThumbCache.cached(url, maxPixel: maxPixel) { image = hit; return }
            let img = await ThumbCache.load(url, maxPixel: maxPixel)
            withAnimation(.easeOut(duration: 0.2)) { image = img }
        }
    }
}
