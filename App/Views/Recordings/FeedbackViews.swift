import ATCore
import SwiftUI

/// Record and Run › Good and bad: what the reward / punish shortcuts mark while recording.
struct FeedbackRows: View {
    @Bindable var settings: AppSettings
    /// Where it applies, for the footer ("this recording" / "the AI's recording").
    var running = false

    var body: some View {
        let st = settings.stored
        Rows(title: "Good and bad", footer: running
             ? "While the AI is recorded (\(st.recordAIHotkey.display)), each press marks those seconds in the recording. Corrections are never marked. The Judge learns from marks, and Behaviour Training leaves bad moments out."
             : "Each press marks those seconds of the recording good or bad. Change or remove marks later in the Library. The Judge learns from them, and Behaviour Training leaves bad moments out.") {
            Row(title: "Shortcuts") {
                HStack(spacing: 8) {
                    ShortcutChip(icon: "hand.thumbsup.fill", color: Theme.good, text: "Reward \(st.rewardHotkey.display)")
                    ShortcutChip(icon: "hand.thumbsdown.fill", color: Theme.bad, text: "Punish \(st.punishHotkey.display)")
                }
            }
            Row(title: "A press covers", detail: "The \(st.feedbackWindow.description) around the moment you press.") {
                Segmented(options: FeedbackWindow.Mode.allCases.map { ($0, $0.label) }, selection: $settings.stored.feedbackWindow.mode, compact: true).fixedSize()
            }
            if st.feedbackWindow.mode != .after {
                LabeledSlider(title: "Seconds before", value: $settings.stored.feedbackWindow.secondsBefore, range: 0.5 ... 10, step: 0.5, format: RecordingsView.trimText)
            }
            if st.feedbackWindow.mode != .before {
                LabeledSlider(title: "Seconds after", value: $settings.stored.feedbackWindow.secondsAfter, range: 0.5 ... 10, step: 0.5, format: RecordingsView.trimText)
            }
        }
        .animation(Theme.snappy, value: st.feedbackWindow.mode)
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

/// A shortcut with its icon, e.g. 👍 Reward ⌘9.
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

/// Live good / bad counts with the shortcuts, under the record button (Record) or in Run.
struct FeedbackStrip: View {
    let good: Int
    let bad: Int
    let settings: StoredSettings
    /// Whether presses count right now (recording).
    let active: Bool
    var inactiveHint = "Reward and punish while recording"

    var body: some View {
        HStack(spacing: 14) {
            count(good, icon: "hand.thumbsup.fill", color: Theme.good, key: settings.rewardHotkey.display)
            count(bad, icon: "hand.thumbsdown.fill", color: Theme.bad, key: settings.punishHotkey.display)
            Text(active ? "Each press marks \(settings.feedbackWindow.description)" : inactiveHint)
                .font(Theme.font(12)).foregroundStyle(Theme.muted).lineLimit(1)
        }
        .animation(Theme.snappy, value: good)
        .animation(Theme.snappy, value: bad)
    }

    private func count(_ n: Int, icon: String, color: Color, key: String) -> some View {
        HStack(spacing: 6) {
            Image(systemName: icon).font(.system(size: 12, weight: .semibold)).foregroundStyle(active ? color : Theme.faint)
                .symbolEffect(.bounce, value: n)
            Text("\(n)").font(Theme.font(14, .semibold)).monospacedDigit().contentTransition(.numericText())
                .foregroundStyle(n > 0 ? Theme.text : Theme.muted)
            Text(key).font(Theme.font(11)).foregroundStyle(Theme.faint)
        }
    }
}
