import AppKit
import ATCapture
import ATCore
import ATRuntime
import Observation
import SwiftUI

/// Which window each model's camera views watch (Record, Run and RL Training share them).
/// Windows are remembered by window id, and by app, title and position when the id changed
/// (e.g. after the game restarted): the closest window of the same app and title is used.
@MainActor @Observable
final class CameraViews {
    struct WindowRef: Codable, Hashable {
        var windowID: UInt32?
        var appBundleID: String?
        var appName: String?
        var title: String?
        var frame: CodableRect
    }

    /// model id → view id → window.
    private(set) var assignments: [String: [String: WindowRef]] = [:] {
        didSet { if let d = try? JSONEncoder().encode(assignments) { UserDefaults.standard.set(d, forKey: "cameraViews") } }
    }

    init() {
        if let d = UserDefaults.standard.data(forKey: "cameraViews"), let a = try? JSONDecoder().decode([String: [String: WindowRef]].self, from: d) { assignments = a }
    }

    func assign(_ target: CaptureTarget?, view: ExtraView, model: UUID) {
        var m = assignments[model.uuidString] ?? [:]
        if let t = target {
            m[view.id] = WindowRef(windowID: t.info.windowID, appBundleID: t.info.appBundleID, appName: t.info.appName, title: t.info.title, frame: CodableRect(t.frame))
        } else {
            m[view.id] = nil
        }
        assignments[model.uuidString] = m
    }

    func ref(_ view: ExtraView, model: UUID) -> WindowRef? { assignments[model.uuidString]?[view.id] }

    /// The window a view watches now, among `targets` (nil = not assigned or not open).
    func target(for view: ExtraView, model: UUID, in targets: [CaptureTarget]) -> CaptureTarget? {
        guard let r = ref(view, model: model) else { return nil }
        let windows = targets.filter { !$0.isDisplay }
        if let id = r.windowID, let t = windows.first(where: { $0.info.windowID == id }) { return t }
        let same = windows.filter { $0.info.appBundleID == r.appBundleID && ($0.info.title ?? "") == (r.title ?? "") }
        return same.min { dist($0.frame, r.frame.cgRect) < dist($1.frame, r.frame.cgRect) }
    }

    private func dist(_ a: CGRect, _ b: CGRect) -> CGFloat { abs(a.midX - b.midX) + abs(a.midY - b.midY) }

    /// Runtime views for a model: every view with an open window (others count as missing).
    func feedViews(for def: ModelDefinition, model: UUID, in targets: [CaptureTarget], excluding main: CaptureTarget?) -> [ViewFeed.View] {
        def.architecture.extraViews.compactMap { v in
            guard let t = target(for: v, model: model, in: targets), t.id != main?.id else { return nil }
            return ViewFeed.View(spec: v, target: t)
        }
    }

    // MARK: Identify

    private var labels: [NSPanel] = []

    /// Flashes each view's name over its window for a moment.
    func identify(_ pairs: [(name: String, target: CaptureTarget)], main: CaptureTarget?) {
        for p in labels { p.orderOut(nil) }
        labels = []
        var all = pairs.map { ($0.name, $0.target, false) }
        if let m = main { all.insert(("MAIN · controls", m, true), at: 0) }
        guard let primary = NSScreen.screens.first else { return }
        for (name, t, isMain) in all {
            let f = t.frame
            let flipped = CGRect(x: f.minX, y: primary.frame.height - f.maxY, width: f.width, height: f.height)
            let size = CGSize(width: min(f.width, 420), height: 120)
            let panel = NSPanel(contentRect: CGRect(x: flipped.midX - size.width / 2, y: flipped.midY - size.height / 2, width: size.width, height: size.height),
                                styleMask: [.nonactivatingPanel, .borderless], backing: .buffered, defer: false)
            panel.isOpaque = false
            panel.backgroundColor = .clear
            panel.ignoresMouseEvents = true
            panel.level = .screenSaver
            panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
            panel.sharingType = .none
            panel.contentView = NSHostingView(rootView:
                Text(name.uppercased()).font(.system(size: 40, weight: .heavy)).tracking(2)
                    .foregroundStyle(.white).padding(.horizontal, 28).padding(.vertical, 18)
                    .background(RoundedRectangle(cornerRadius: 22, style: .continuous).fill(isMain ? Theme.accent : Theme.ai))
                    .frame(maxWidth: .infinity, maxHeight: .infinity))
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

/// The Views card under the main window picker (Record, Run, RL Training): one row per camera view
/// of the model, each with its window.
struct CameraViewsCard: View {
    let app: AppModel
    let model: ModelEntry?
    let targets: [CaptureTarget]
    let main: CaptureTarget?
    var disabled = false

    var body: some View {
        if let model, !model.definition.architecture.extraViews.isEmpty {
            let views = model.definition.architecture.extraViews
            Rows(title: "Camera views", footer: footer(views, model)) {
                ForEach(views) { v in
                    let t = app.cameraViews.target(for: v, model: model.id, in: targets)
                    Row(title: v.name, detail: t == nil ? (app.cameraViews.ref(v, model: model.id) == nil ? "Not chosen: the model sees this camera as missing" : "Its window isn't open") : "\(v.size) × \(v.size)") {
                        Menu {
                            ForEach(targets.filter { !$0.isDisplay && $0.id != main?.id }) { w in
                                Button(label(w)) { app.cameraViews.assign(w, view: v, model: model.id) }
                            }
                            Divider()
                            Button("None") { app.cameraViews.assign(nil, view: v, model: model.id) }
                        } label: {
                            Text(t.map(label) ?? "Choose window").lineLimit(1).frame(maxWidth: 260, alignment: .trailing)
                        }
                        .menuStyle(.button).fixedSize()
                        .foregroundStyle(t == nil ? Theme.warning : Theme.text2)
                    }
                }
                HStack {
                    Button {
                        let pairs = views.compactMap { v in app.cameraViews.target(for: v, model: model.id, in: targets).map { (name: v.name, target: $0) } }
                        app.cameraViews.identify(pairs, main: main)
                    } label: { Label("Identify windows", systemImage: "eye") }
                        .buttonStyle(.atSmall)
                    Spacer()
                }
            }
            .disabled(disabled)
        }
    }

    private func label(_ t: CaptureTarget) -> String {
        let pos = "(\(Int(t.frame.minX)), \(Int(t.frame.minY)))"
        return "\(t.name) \(pos)"
    }

    private func footer(_ views: [ExtraView], _ m: ModelEntry) -> String {
        let assigned = views.filter { app.cameraViews.target(for: $0, model: m.id, in: targets) != nil }.count
        let base = "\(m.definition.name) watches these windows besides the main one. They can sit behind other windows but must stay open (not minimised)."
        return assigned == views.count ? base : base + " \(views.count - assigned) without a window count as missing."
    }
}
