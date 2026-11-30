import ATCore
import SwiftUI

/// Record and Run › Trim while recording: what the Trim shortcut leaves out of training.
struct TrimRows: View {
    @Bindable var settings: AppSettings
    /// Where it applies, for the footer.
    var running = false

    var body: some View {
        let st = settings.stored
        Rows(title: "Trim while recording", footer: running
             ? "While the AI is recorded (\(st.recordAIHotkey.display)), each press leaves those seconds out of training. Corrections are never trimmed. Change or remove trims later in the Library (Left out of training)."
             : "Each press leaves those seconds out of training, e.g. a mistake you just made. Nothing is cut from the video: change or remove trims later in the Library (Left out of training).") {
            Row(title: "Shortcut") {
                ShortcutChip(icon: "scissors", color: Theme.warning, text: "Trim \(st.trimHotkey.display)")
            }
            Row(title: "A press trims", detail: "The \(st.trimWindow.description) around the moment you press.") {
                Segmented(options: TrimWindow.Mode.allCases.map { ($0, $0.label) }, selection: $settings.stored.trimWindow.mode, compact: true).fixedSize()
            }
            if st.trimWindow.mode != .after {
                LabeledSlider(title: "Seconds before", value: $settings.stored.trimWindow.secondsBefore, range: 0.5 ... 10, step: 0.5, format: RecordingsView.trimText)
            }
            if st.trimWindow.mode != .before {
                LabeledSlider(title: "Seconds after", value: $settings.stored.trimWindow.secondsAfter, range: 0.5 ... 10, step: 0.5, format: RecordingsView.trimText)
            }
        }
        .animation(Theme.snappy, value: st.trimWindow.mode)
    }
}

/// Record and Run › Split long recordings.
struct SplitRows: View {
    @Bindable var settings: AppSettings
    var running = false

    var body: some View {
        let o = settings.stored.split
        Rows(title: "Split long recordings", footer: footer(o)) {
            Toggle(isOn: $settings.stored.split.enabled.animation(Theme.snappy)) {
                Row(title: "Cut into parts", detail: running ? "Recordings of the AI become several shorter recordings." : "A long recording becomes several shorter ones.")
            }
            if o.enabled {
                Row(title: "Each part about") {
                    Segmented(options: [(1.0, "1"), (2.0, "2"), (3.0, "3"), (5.0, "5"), (10.0, "10 min")], selection: $settings.stored.split.minutes, compact: true).fixedSize()
                }
                Toggle(isOn: $settings.stored.split.atQuietMoments) {
                    Row(title: "Cut at quiet moments", detail: "Each cut moves to a calm second nearby (no keys changing, the mouse still), so no action is split in two.")
                }
            }
        }
        .toggleStyle(.oled)
    }

    private func footer(_ o: SplitOptions) -> String {
        guard o.enabled else { return "Shorter recordings are easier to label, check and pick for training." }
        let ten = o.parts(forSeconds: 600)
        let part = 600 / Double(ten)
        return "For example, 10 minutes becomes \(ten) part\(ten == 1 ? "" : "s") of \(part.durationText). Shorter than \(String(format: "%g", o.minutes * 1.5)) min stays whole. Cuts land on video keyframes, so nothing is re-encoded; the original goes to the Trash once the parts are saved."
    }
}

/// A shortcut with its icon, e.g. ✂ Trim ⌘9.
struct ShortcutChip: View {
    let icon: String
    let color: Color
    let text: String
    var body: some View {
        HStack(spacing: 5) {
            Image(systemName: icon).font(.system(size: 10.5, weight: .semibold)).foregroundStyle(color)
            Text(text).font(Theme.font(12, .medium)).foregroundStyle(Theme.text2)
        }
        .padding(.horizontal, 8).frame(height: 24)
        .background(color.opacity(0.12), in: Capsule())
    }
}

/// Live Trim count with the shortcut, under the record button (Record) or in Run.
struct TrimStrip: View {
    let count: Int
    let settings: StoredSettings
    /// Whether presses count right now (recording).
    let active: Bool
    var inactiveHint = "Trim while recording"

    var body: some View {
        HStack(spacing: 14) {
            HStack(spacing: 6) {
                Image(systemName: "scissors").font(.system(size: 12, weight: .semibold)).foregroundStyle(active ? Theme.warning : Theme.faint)
                    .symbolEffect(.bounce, value: count)
                Text("\(count)").font(Theme.font(14, .semibold)).monospacedDigit().contentTransition(.numericText())
                    .foregroundStyle(count > 0 ? Theme.text : Theme.muted)
                Text(settings.trimHotkey.display).font(Theme.font(11)).foregroundStyle(Theme.faint)
            }
            Text(active ? "Each press trims \(settings.trimWindow.description)" : inactiveHint)
                .font(Theme.font(12)).foregroundStyle(Theme.muted).lineLimit(1)
        }
        .animation(Theme.snappy, value: count)
    }
}
