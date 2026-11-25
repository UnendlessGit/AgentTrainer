import ATCore
import SwiftUI

/// Library › Good and bad: the recording's marked moments. Paint while watching (G for good, B for
/// bad: press once where it starts, again where it ends), fix times, or remove marks.
struct FeedbackEditor: View {
    @Binding var annotations: RecordingAnnotations
    let currentTime: Double
    let duration: Double
    let seek: (Double) -> Void
    var onAutoMark: (() -> Void)?
    /// Painting: the kind and where it started (nil = not painting).
    @State private var painting: (kind: FeedbackMark.Kind, start: Double)?
    @State private var expanded = false

    var body: some View {
        let totals = annotations.feedbackSeconds
        let marks = annotations.feedback
        Panel {
            VStack(alignment: .leading, spacing: 12) {
                HStack(spacing: 8) {
                    Text("Good and bad").font(Theme.font(14, .semibold))
                    if !marks.isEmpty {
                        Text("\(marks.filter { $0.kind == .good }.count) good · \(marks.filter { $0.kind == .bad }.count) bad")
                            .font(Theme.font(12)).foregroundStyle(Theme.muted).monospacedDigit()
                    }
                    Spacer()
                    if marks.contains(where: { $0.source == .auto }) {
                        Button("Clear automatic") { withAnimation(Theme.spring) { annotations.feedback.removeAll { $0.source == .auto } } }
                            .buttonStyle(.atQuiet).help("Remove the marks Auto Label made. Yours stay.")
                    }
                    if let onAutoMark {
                        Button { onAutoMark() } label: { Label("Auto", systemImage: "sparkles") }
                            .buttonStyle(.atSmall).help("Let the local AI mark good and bad moments from rules you write")
                    }
                }
                if marks.isEmpty && painting == nil {
                    Text("Mark what the Judge should reward or punish. Press G (good) or B (bad) where a moment starts and again where it ends, or use the reward and punish shortcuts while recording.")
                        .font(Theme.font(12.5)).foregroundStyle(Theme.muted).fixedSize(horizontal: false, vertical: true)
                }
                paintControls
                if !marks.isEmpty {
                    SecondsBar(good: totals.good, bad: totals.bad, total: duration)
                    VStack(spacing: 2) {
                        ForEach(expanded ? marks : Array(marks.prefix(6))) { m in
                            FeedbackRow(mark: m, current: m.contains(currentTime), seek: seek,
                                        update: { new in if let i = annotations.feedback.firstIndex(where: { $0.id == m.id }) { annotations.feedback[i] = new } },
                                        remove: { withAnimation(Theme.spring) { annotations.feedback.removeAll { $0.id == m.id } } })
                        }
                    }
                    if marks.count > 6 {
                        Button(expanded ? "Show fewer" : "Show all \(marks.count)") { withAnimation(Theme.spring) { expanded.toggle() } }
                            .buttonStyle(.atQuiet)
                    }
                }
            }
        }
        .animation(Theme.spring, value: marks.count)
    }

    @ViewBuilder private var paintControls: some View {
        if let p = painting {
            let color = p.kind == .good ? Theme.good : Theme.bad
            HStack(spacing: 8) {
                Image(systemName: p.kind == .good ? "hand.thumbsup.fill" : "hand.thumbsdown.fill").foregroundStyle(color)
                Text("\(p.kind == .good ? "Good" : "Bad") \(min(p.start, currentTime).durationText) → \(max(p.start, currentTime).durationText)")
                    .font(Theme.font(13, .medium)).monospacedDigit()
                Spacer()
                Button("Cancel") { painting = nil }.buttonStyle(.atSmall).keyboardShortcut(.escape, modifiers: [])
                Button("Done") { finish() }.buttonStyle(.atSmallPrimary)
            }
            .padding(10)
            .background(color.opacity(0.12), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: 10, style: .continuous).strokeBorder(color.opacity(0.4)))
            .transition(.opacity.combined(with: .move(edge: .top)))
            // the same key ends it; the other kind ends it and starts its own
            .background { keyButtons }
        } else {
            HStack(spacing: 8) {
                Button { start(.good) } label: { Label("Good", systemImage: "hand.thumbsup.fill").fixedSize() }
                    .buttonStyle(TintedButtonStyle(color: Theme.good))
                    .help("Start marking good at \(currentTime.durationText); press G again where it ends")
                Button { start(.bad) } label: { Label("Bad", systemImage: "hand.thumbsdown.fill").fixedSize() }
                    .buttonStyle(TintedButtonStyle(color: Theme.bad))
                    .help("Start marking bad at \(currentTime.durationText); press B again where it ends")
                if annotations.feedback(at: currentTime) != nil {
                    Button { withAnimation(Theme.spring) { clearAround() } } label: { Image(systemName: "eraser") }
                        .buttonStyle(.atQuiet).help("Remove the mark under the playhead")
                }
                Spacer(minLength: 4)
                Text("G · B").font(Theme.font(11.5)).foregroundStyle(Theme.faint).fixedSize()
                    .help("Keys: G starts and ends a good stretch, B a bad one")
            }
            .background { keyButtons }
        }
    }

    /// Invisible buttons for the G and B keys.
    private var keyButtons: some View {
        ZStack {
            Button("") { press(.good) }.keyboardShortcut("g", modifiers: [])
            Button("") { press(.bad) }.keyboardShortcut("b", modifiers: [])
        }
        .opacity(0).allowsHitTesting(false).accessibilityHidden(true)
    }

    private func press(_ kind: FeedbackMark.Kind) {
        if let p = painting {
            finish()
            if p.kind != kind { start(kind) }
        } else {
            start(kind)
        }
    }

    private func start(_ kind: FeedbackMark.Kind) { withAnimation(Theme.snappy) { painting = (kind, currentTime) } }

    private func finish() {
        guard let p = painting else { return }
        var a = min(p.start, currentTime), b = max(p.start, currentTime)
        // a press without moving marks a short moment around the playhead
        if b - a < 0.2 { a = max(0, a - 0.5); b = min(duration, b + 0.5) }
        withAnimation(Theme.spring) {
            annotations.addFeedback(FeedbackMark(start: a, end: b, kind: p.kind, source: .painted))
            painting = nil
        }
    }

    private func clearAround() {
        guard let m = annotations.feedback.last(where: { $0.contains(currentTime) }) else { return }
        annotations.feedback.removeAll { $0.id == m.id }
    }
}

/// One mark: what it is, where, who made it; click to jump to it.
private struct FeedbackRow: View {
    let mark: FeedbackMark
    let current: Bool
    let seek: (Double) -> Void
    let update: (FeedbackMark) -> Void
    let remove: () -> Void
    @State private var hover = false

    var body: some View {
        let color = mark.kind == .good ? Theme.good : Theme.bad
        VStack(alignment: .leading, spacing: 3) {
            HStack(spacing: 8) {
                Image(systemName: mark.kind == .good ? "hand.thumbsup.fill" : "hand.thumbsdown.fill")
                    .font(.system(size: 11, weight: .semibold)).foregroundStyle(color).frame(width: 16)
                TimeField(value: Binding(get: { mark.start }, set: { var m = mark; m.start = max(0, min($0, m.end - 0.1)); update(m) })).frame(width: 52)
                Text("–").foregroundStyle(Theme.muted)
                TimeField(value: Binding(get: { mark.end }, set: { var m = mark; m.end = max($0, m.start + 0.1); update(m) })).frame(width: 52)
                Image(systemName: Self.icon(mark.source)).font(.system(size: 11)).foregroundStyle(mark.source == .auto ? Theme.ai : Theme.faint)
                    .help(Self.source(mark.source))
                Spacer(minLength: 4)
                Button { seek(mark.start) } label: { Image(systemName: "arrow.right.circle").font(.system(size: 12)) }
                    .buttonStyle(.atQuiet).help("Jump to it").opacity(hover || current ? 1 : 0.5)
                Button(action: remove) { Image(systemName: "xmark").font(.system(size: 10, weight: .bold)) }
                    .buttonStyle(.atQuiet).help("Remove")
            }
            if let n = mark.note, !n.isEmpty {
                Label { Text(n) } icon: { Image(systemName: "eye") }
                    .font(Theme.font(11.5)).foregroundStyle(Theme.muted).fixedSize(horizontal: false, vertical: true).padding(.leading, 24)
            }
        }
        .padding(.horizontal, 6).padding(.vertical, 4)
        .background(current ? color.opacity(0.1) : hover ? Theme.raised.opacity(0.6) : .clear, in: RoundedRectangle(cornerRadius: 8, style: .continuous))
        .onHover { hover = $0 }
    }

    static func source(_ s: FeedbackMark.Source) -> String {
        switch s {
        case .key: "Marked with the reward / punish shortcut while recording"
        case .painted: "Marked in the Library"
        case .auto: "Marked by Auto from your rules"
        }
    }

    static func icon(_ s: FeedbackMark.Source) -> String {
        switch s {
        case .key: "keyboard"
        case .painted: "paintbrush.pointed"
        case .auto: "sparkles"
        }
    }
}

/// How much of the recording is marked good and bad.
private struct SecondsBar: View {
    let good: Double, bad: Double, total: Double
    var body: some View {
        VStack(alignment: .leading, spacing: 5) {
            GeometryReader { g in
                let w = g.size.width, t = max(total, 0.01)
                HStack(spacing: 0) {
                    Rectangle().fill(Theme.good).frame(width: w * min(1, good / t))
                    Rectangle().fill(Theme.bad).frame(width: w * min(1, bad / t))
                    Rectangle().fill(Theme.track)
                }
                .clipShape(Capsule())
            }
            .frame(height: 5)
            Text("\(good.durationText) good · \(bad.durationText) bad · \(max(0, total - good - bad).durationText) unmarked")
                .font(Theme.font(11.5)).foregroundStyle(Theme.muted).monospacedDigit()
        }
    }
}

/// A small button tinted with a colour (Good / Bad).
struct TintedButtonStyle: ButtonStyle {
    let color: Color
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(Theme.font(13, .semibold))
            .foregroundStyle(color)
            .padding(.horizontal, 12).frame(height: 30)
            .background(color.opacity(configuration.isPressed ? 0.26 : 0.14), in: RoundedRectangle(cornerRadius: 9, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: 9, style: .continuous).strokeBorder(color.opacity(0.35)))
            .contentShape(Rectangle())
    }
}
