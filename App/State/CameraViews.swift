import AppKit
import ATCapture
import ATCore
import ATRuntime
import Observation
import ScreenCaptureKit
import SwiftUI

/// The windows Record, Run and RL Training use, shared by all three: the main window (gets the AI's
/// keyboard and mouse, and the RL data bar) and up to four numbered extra windows the AI only
/// watches. Numbers are given with a right-click in the window picker. Every choice is
/// remembered by window id, and by app, title and position when the id changed (the game restarted).
@MainActor @Observable
final class WindowSelection {
    struct WindowRef: Codable, Hashable {
        var windowID: UInt32?
        var displayID: UInt32?
        var appBundleID: String?
        var title: String?
        var frame: CodableRect

        init(_ t: CaptureTarget) {
            windowID = t.info.windowID; displayID = t.info.displayID; appBundleID = t.info.appBundleID; title = t.info.title
            frame = CodableRect(t.frame)
        }
    }

    private(set) var targets: [CaptureTarget] = []
    private(set) var thumbnails: [String: NSImage] = [:]
    private(set) var ownApps: [SCRunningApplication] = []
    private(set) var loading = false
    var errorMessage: String?

    /// The main window (remembered).
    private(set) var main: WindowRef? { didSet { save() } }
    /// Extra windows by number (1…4).
    private(set) var numbered: [Int: WindowRef] = [:] { didSet { save() } }

    init() {
        let d = UserDefaults.standard
        if let m = d.data(forKey: "windowMain") { main = try? JSONDecoder().decode(WindowRef.self, from: m) }
        if let n = d.data(forKey: "windowNumbers"), let x = try? JSONDecoder().decode([Int: WindowRef].self, from: n) { numbered = x }
    }

    private func save() {
        let d = UserDefaults.standard
        d.set(main.flatMap { try? JSONEncoder().encode($0) }, forKey: "windowMain")
        d.set(try? JSONEncoder().encode(numbered), forKey: "windowNumbers")
    }

    /// Reloads the list. Thumbnails are made for new windows (all of them with `allThumbnails`).
    func refresh(allThumbnails: Bool = true) async {
        guard !refreshing else { return }
        refreshing = true
        loading = targets.isEmpty
        defer { refreshing = false; loading = false }
        do {
            let r = try await CaptureTargets.load()
            let known = Set(targets.map(\.id))
            if r.targets.map(\.id) != targets.map(\.id) || r.targets.map(\.name) != targets.map(\.name) {
                withAnimation(Theme.snappy) { targets = r.targets }
            }
            ownApps = r.ownApps
            if mainTarget == nil, let first = targets.first(where: { !$0.isDisplay }) ?? targets.first { main = WindowRef(first) }
            errorMessage = nil
            let alive = Set(targets.map(\.id))
            for id in thumbnails.keys where !alive.contains(id) { thumbnails[id] = nil }
            for t in targets.prefix(24) where allThumbnails || !known.contains(t.id) || thumbnails[t.id] == nil {
                if let img = await CaptureTargets.thumbnail(t, own: ownApps, maxWidth: 360) {
                    thumbnails[t.id] = NSImage(cgImage: img, size: .init(width: img.width, height: img.height))
                }
            }
        } catch {
            errorMessage = "Couldn't list windows and displays. Check Screen Recording permission in Settings. (\(error.localizedDescription))"
        }
    }

    // MARK: Watching for windows

    private var refreshing = false
    private var watchers = 0
    private var watchTimer: Timer?
    private var observers: [NSObjectProtocol] = []
    private var lastSignature: [String] = []
    private var lastThumbnails = Date.distantPast

    /// Keeps the list current while a window picker is on screen: a cheap check of the on-screen
    /// windows about once a second (and right away when an app launches or quits, or the Space
    /// changes); the list is only reloaded when a window appeared, closed or was renamed.
    func startWatching() {
        watchers += 1
        guard watchers == 1 else { return }
        lastSignature = Self.signature()
        Task { await refresh() }
        lastThumbnails = Date()
        watchTimer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in MainActor.assumeIsolated { self?.check() } }
        let nc = NSWorkspace.shared.notificationCenter
        for name in [NSWorkspace.didLaunchApplicationNotification, NSWorkspace.didTerminateApplicationNotification,
                     NSWorkspace.activeSpaceDidChangeNotification, NSWorkspace.didUnhideApplicationNotification, NSWorkspace.didHideApplicationNotification] {
            observers.append(nc.addObserver(forName: name, object: nil, queue: .main) { [weak self] _ in
                // apps open their first window a moment after launching
                MainActor.assumeIsolated { self?.check() }
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.6) { MainActor.assumeIsolated { self?.check() } }
            })
        }
    }

    func stopWatching() {
        watchers = max(0, watchers - 1)
        guard watchers == 0 else { return }
        watchTimer?.invalidate(); watchTimer = nil
        for o in observers { NSWorkspace.shared.notificationCenter.removeObserver(o) }
        observers = []
    }

    private func check() {
        let sig = Self.signature()
        let stale = Date().timeIntervalSince(lastThumbnails) > 10
        guard sig != lastSignature || stale else { return }
        let changed = sig != lastSignature
        lastSignature = sig
        if stale { lastThumbnails = Date() }
        Task { await refresh(allThumbnails: stale && !changed) }
    }

    /// The on-screen app windows (id + title), in a fixed order. About a millisecond to read.
    static func signature() -> [String] {
        guard let list = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] else { return [] }
        return list.compactMap { w -> String? in
            guard (w[kCGWindowLayer as String] as? Int) == 0, let id = w[kCGWindowNumber as String] as? Int,
                  let b = w[kCGWindowBounds as String] as? [String: CGFloat], (b["Width"] ?? 0) >= 120, (b["Height"] ?? 0) >= 90 else { return nil }
            return "\(id)|\(w[kCGWindowName as String] as? String ?? "")"
        }.sorted()
    }

    // MARK: Main

    var mainTarget: CaptureTarget? { main.flatMap(resolve) }
    var mainID: String? {
        get { mainTarget?.id }
        set {
            guard let t = targets.first(where: { $0.id == newValue }) else { return }
            main = WindowRef(t)
            // the main window can't also be an extra one
            if let n = number(of: t) { numbered[n] = nil }
        }
    }

    // MARK: Numbers

    /// The window that has `number` now (nil: none given, or its window isn't open).
    func target(number: Int) -> CaptureTarget? { numbered[number].flatMap(resolve) }
    /// Whether a number is given but its window isn't open.
    func isClosed(_ number: Int) -> Bool { numbered[number] != nil && target(number: number) == nil }
    func number(of t: CaptureTarget) -> Int? { numbered.keys.sorted().first { target(number: $0)?.id == t.id } }
    var usedNumbers: [Int] { numbered.keys.sorted() }

    /// Gives `t` a number (moving the number from another window; the main window loses its role).
    func assign(_ number: Int, to t: CaptureTarget) {
        guard (1 ... ViewsConfig.maxExtras).contains(number), !t.isDisplay else { return }
        for (n, _) in numbered where target(number: n)?.id == t.id { numbered[n] = nil }
        numbered[number] = WindowRef(t)
        if mainTarget?.id == t.id { main = nil; if let other = targets.first(where: { !$0.isDisplay && $0.id != t.id && self.number(of: $0) == nil }) { main = WindowRef(other) } }
    }

    func removeNumber(from t: CaptureTarget) { if let n = number(of: t) { numbered[n] = nil } }
    func clear(_ number: Int) { numbered[number] = nil }

    private func resolve(_ r: WindowRef) -> CaptureTarget? {
        if let d = r.displayID, r.windowID == nil { return targets.first { $0.isDisplay && $0.info.displayID == d } }
        let windows = targets.filter { !$0.isDisplay }
        if let id = r.windowID, let t = windows.first(where: { $0.info.windowID == id }) { return t }
        let same = windows.filter { $0.info.appBundleID == r.appBundleID && ($0.info.title ?? "") == (r.title ?? "") }
        return same.min { dist($0.frame, r.frame.cgRect) < dist($1.frame, r.frame.cgRect) }
    }

    private func dist(_ a: CGRect, _ b: CGRect) -> CGFloat { abs(a.midX - b.midX) + abs(a.midY - b.midY) }

    // MARK: Uses

    /// Runtime views for a model: each of its extra views watches the window with its number
    /// (a number with no open window is left out: the model sees that view as missing).
    func feedViews(for def: ModelDefinition) -> [ViewFeed.View] {
        def.architecture.extraViews.compactMap { v in
            guard let t = target(number: v.number), t.id != mainTarget?.id else { return nil }
            return ViewFeed.View(spec: v, target: t)
        }
    }

    /// Every numbered window, for recording (no model needed).
    func recordingViews() -> [(spec: ExtraView, target: CaptureTarget)] {
        usedNumbers.compactMap { n in
            guard let t = target(number: n), t.id != mainTarget?.id else { return nil }
            return (ExtraView(id: "w\(n)", name: "View \(n)", size: 128, number: n), t)
        }
    }

    // MARK: Show numbers on the windows

    private var labels: [NSPanel] = []

    /// Flashes each window's role over the real window: MAIN, ①, ②…
    func showNumbersOnWindows() {
        for p in labels { p.orderOut(nil) }
        labels = []
        var all: [(String, CaptureTarget, Bool)] = usedNumbers.compactMap { n in target(number: n).map { ("\(n)", $0, false) } }
        if let m = mainTarget { all.insert(("MAIN", m, true), at: 0) }
        guard let primary = NSScreen.screens.first else { return }
        for (label, t, isMain) in all {
            let f = t.frame
            let flipped = CGRect(x: f.minX, y: primary.frame.height - f.maxY, width: f.width, height: f.height)
            let size = CGSize(width: isMain ? 260 : 180, height: 180)
            let panel = NSPanel(contentRect: CGRect(x: flipped.midX - size.width / 2, y: flipped.midY - size.height / 2, width: size.width, height: size.height),
                                styleMask: [.nonactivatingPanel, .borderless], backing: .buffered, defer: false)
            panel.isOpaque = false
            panel.backgroundColor = .clear
            panel.ignoresMouseEvents = true
            panel.level = .screenSaver
            panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
            panel.sharingType = .none
            panel.contentView = NSHostingView(rootView: WindowNumberBadge(label: label, isMain: isMain, size: isMain ? 64 : 110))
            panel.orderFrontRegardless()
            labels.append(panel)
        }
        let shown = labels
        DispatchQueue.main.asyncAfter(deadline: .now() + 2.2) { [weak self] in
            for p in shown { p.orderOut(nil) }
            self?.labels.removeAll { shown.contains($0) }
        }
    }
}

/// The big number (or MAIN) shown on a window and on its tile in the picker.
struct WindowNumberBadge: View {
    let label: String
    var isMain = false
    var size: CGFloat = 44
    var dimmed = false
    var warning = false

    var body: some View {
        let fill: Color = isMain ? Theme.accent : warning ? Theme.warning : Theme.ai
        let text = Text(label)
            .font(.system(size: isMain ? size * 0.42 : size * 0.62, weight: .heavy, design: .rounded)).tracking(isMain ? 1.5 : 0)
            .foregroundStyle(.white)
            .frame(minWidth: size, minHeight: size)
        Group {
            if isMain {
                text.padding(.horizontal, size * 0.25)
                    .background(fill, in: Capsule())
                    .overlay(Capsule().strokeBorder(Color.white.opacity(0.5), lineWidth: 2))
            } else {
                text.background(fill, in: Circle())
                    .overlay(Circle().strokeBorder(Color.white.opacity(0.5), lineWidth: 2))
            }
        }
        .shadow(color: .black.opacity(0.5), radius: 8, y: 3)
        .opacity(dimmed ? 0.45 : 1)
    }
}

/// Right-click menu on a window in any picker: give it an extra-window number (1…4), remove it,
/// or flash the numbers over the real windows.
struct WindowNumberMenu: ViewModifier {
    let windows: WindowSelection
    let target: CaptureTarget
    var modelNumbers: Set<Int>? = nil
    var disabled = false

    func body(content: Content) -> some View {
        let number = windows.number(of: target)
        content.contextMenu {
            if !target.isDisplay {
                ForEach(1 ... ViewsConfig.maxExtras, id: \.self) { n in
                    Button { withAnimation(Theme.snappy) { windows.assign(n, to: target) } } label: { Text(label(n, current: number)) }
                        .disabled(disabled)
                }
                if number != nil {
                    Divider()
                    Button("Remove number") { withAnimation(Theme.snappy) { windows.removeNumber(from: target) } }.disabled(disabled)
                }
                Divider()
            }
            Button("Show numbers on the windows") { windows.showNumbersOnWindows() }
        }
    }

    private func label(_ n: Int, current: Int?) -> String {
        var s = "Extra window \(n)"
        if current == n { s += "  ✓" } else if windows.target(number: n) != nil { s += "  (move here)" }
        if let used = modelNumbers, !used.contains(n) { s += " · not used by this model" }
        return s
    }
}

extension View {
    func windowNumberMenu(_ windows: WindowSelection, _ target: CaptureTarget, modelNumbers: Set<Int>? = nil, disabled: Bool = false) -> some View {
        modifier(WindowNumberMenu(windows: windows, target: target, modelNumbers: modelNumbers, disabled: disabled))
    }
}
