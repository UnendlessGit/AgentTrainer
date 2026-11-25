import ATCore
import SwiftUI

/// Auto › Good and bad: the local AI watches the recordings clip by clip and marks the moments
/// your rules call good or bad. Your own marks are never changed.
struct FeedbackLabelSheet: View {
    let app: AppModel
    let target: AutoLabelTarget
    @Environment(\.dismiss) private var dismiss
    @State private var rules: String = ""

    private var labels: LabelController { app.labels }
    private var recordings: [LibraryRecording] { app.library.all.filter { target.recordings.contains($0.url) } }
    private var thisRun: Bool { labels.markingFeedback && !labels.recordings.isEmpty && Set(labels.recordings) == Set(target.recordings) }

    static let example = """
    Bad: crashing into walls or other cars, leaving the road, spinning out, driving the wrong way, standing still.
    Good: overtaking a car, a clean fast corner, reaching a checkpoint.
    """

    var body: some View {
        let recs = recordings
        VStack(alignment: .leading, spacing: 0) {
            HStack(alignment: .firstTextBaseline) {
                VStack(alignment: .leading, spacing: 6) {
                    Text("Mark good and bad").displayStyle(30)
                    Text(recs.count == 1 ? "\(recs[0].meta.name) · \(recs[0].meta.duration.durationText)"
                         : "\(recs.count) recordings · \(recs.reduce(0) { $0 + $1.meta.duration }.durationText) of footage")
                        .font(Theme.font(13)).foregroundStyle(Theme.muted).lineLimit(1).truncationMode(.middle)
                }
                Spacer()
            }
            .padding(.horizontal, 28).padding(.top, 26).padding(.bottom, 18)
            HStack(alignment: .top, spacing: 18) {
                rulesPanel.frame(maxWidth: .infinity, maxHeight: .infinity)
                marksPanel.frame(width: 356).frame(maxHeight: .infinity)
            }
            .padding(.horizontal, 28)
            .frame(maxHeight: .infinity)
            footer(recs).padding(.horizontal, 28).padding(.vertical, 20)
        }
        .frame(width: 900, height: 640)
        .background(Theme.ground)
        .preferredColorScheme(.dark)
        .onAppear { rules = app.settings.stored.feedbackRules }
        .onChange(of: rules) { _, r in app.settings.stored.feedbackRules = r }
        .animation(Theme.spring, value: labels.running)
    }

    private var rulesPanel: some View {
        Panel {
            VStack(alignment: .leading, spacing: 12) {
                Text("Your rules").font(Theme.font(14, .semibold))
                Text("Say what counts as good and what counts as bad in this game, in plain words. The local AI watches each 5-second clip and marks a moment only when a rule clearly applies; everything else stays neutral.")
                    .font(Theme.font(12.5)).foregroundStyle(Theme.muted).fixedSize(horizontal: false, vertical: true)
                ZStack(alignment: .topLeading) {
                    if rules.isEmpty {
                        Text(Self.example).font(Theme.font(14)).foregroundStyle(Theme.faint).padding(.horizontal, 5).padding(.vertical, 8)
                            .allowsHitTesting(false)
                    }
                    TextEditor(text: $rules)
                        .font(Theme.font(14)).scrollContentBackground(.hidden)
                        .padding(.vertical, 8)
                }
                .padding(.horizontal, 10)
                .frame(maxHeight: .infinity)
                .background(Theme.raised, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                .disabled(labels.running)
                HStack(spacing: 10) {
                    if rules.isEmpty { Button("Use the example") { rules = Self.example }.buttonStyle(.atSmall) }
                    Toggle("Replace earlier automatic marks", isOn: Bindable(app.settings).stored.labelOptions.replaceAutomatic).toggleStyle(.checkbox)
                        .font(Theme.font(12.5)).foregroundStyle(Theme.text2)
                    Spacer()
                }
                Label("Your own marks are never changed. Automatic marks show paler in the Library, with what the AI saw; check them before training the Judge.", systemImage: "info.circle")
                    .font(Theme.font(12)).foregroundStyle(Theme.muted).fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private var marksPanel: some View {
        Panel(padding: 0) {
            VStack(alignment: .leading, spacing: 0) {
                HStack {
                    Text(thisRun && labels.running ? "Marking" : "Marks").font(Theme.font(14, .semibold))
                    if thisRun && labels.running { LiveDot(color: Theme.ai, size: 6) }
                    Spacer()
                    if thisRun {
                        let g = labels.recentMarks.filter { $0.mark.kind == .good }.count, b = labels.recentMarks.count - labels.recentMarks.filter { $0.mark.kind == .good }.count
                        Text("\(g) good · \(b) bad").font(Theme.font(12)).foregroundStyle(Theme.muted).monospacedDigit()
                    }
                }
                .padding(.horizontal, 18).padding(.top, 16).padding(.bottom, 10)
                ScrollViewReader { proxy in
                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: 10) {
                            if !thisRun || labels.recentMarks.isEmpty {
                                Text(thisRun && labels.running ? "Watching the first clips…" : "Marks appear here as they're made.")
                                    .font(Theme.font(12.5)).foregroundStyle(Theme.muted)
                            } else {
                                ForEach(Array(labels.recentMarks.enumerated()), id: \.offset) { i, r in
                                    markRow(r.recording, r.mark).id(i)
                                }
                            }
                        }
                        .padding(.horizontal, 18).padding(.bottom, 16)
                    }
                    .onChange(of: labels.recentMarks.count) { _, n in withAnimation { proxy.scrollTo(n - 1, anchor: .bottom) } }
                }
            }
        }
    }

    private func markRow(_ url: URL, _ m: FeedbackMark) -> some View {
        let color = m.kind == .good ? Theme.good : Theme.bad
        return VStack(alignment: .leading, spacing: 3) {
            HStack(spacing: 6) {
                Image(systemName: m.kind == .good ? "hand.thumbsup.fill" : "hand.thumbsdown.fill").font(.system(size: 11)).foregroundStyle(color)
                Text("\(m.start.durationText)–\(m.end.durationText)").font(Theme.font(12.5, .medium)).monospacedDigit()
                if recordings.count > 1 { Text(url.deletingPathExtension().lastPathComponent).font(Theme.font(11.5)).foregroundStyle(Theme.muted).lineLimit(1) }
            }
            if let n = m.note { Text(n).font(Theme.font(12)).foregroundStyle(Theme.text2).fixedSize(horizontal: false, vertical: true) }
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(color.opacity(0.08), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
    }

    @ViewBuilder private func footer(_ recs: [LibraryRecording]) -> some View {
        HStack(spacing: 12) {
            if labels.running && thisRun {
                LabelProgressLine(labels: labels)
                Spacer(minLength: 12)
                Button("Close") { dismiss() }.buttonStyle(.atSecondary).help("Marking keeps going in the background.")
                Button("Stop") { labels.stop() }.buttonStyle(.atDestructive)
            } else {
                if let e = labels.lastError, thisRun { InlineError(message: e) } else if labels.running {
                    Text("Another Auto Label run is going. Wait for it or stop it first.").font(Theme.font(12.5)).foregroundStyle(Theme.warning)
                } else if !labels.modelReady {
                    Text("Download a labelling model first (Settings › Downloads).").font(Theme.font(12.5)).foregroundStyle(Theme.warning)
                } else if thisRun {
                    Label("Made \(labels.recentMarks.count) mark\(labels.recentMarks.count == 1 ? "" : "s"). \(labels.progress.status)", systemImage: "checkmark.circle.fill")
                        .font(Theme.font(13)).foregroundStyle(Theme.text2)
                }
                Spacer(minLength: 12)
                Button(thisRun ? "Done" : "Cancel") { dismiss() }.buttonStyle(.atSecondary).keyboardShortcut(.cancelAction)
                Button { labels.markFeedback(target.recordings, rules: rules) } label: {
                    Label(thisRun ? "Mark again" : recs.count == 1 ? "Mark recording" : "Mark \(recs.count) recordings", systemImage: "sparkles")
                }
                .buttonStyle(.atPrimary)
                .disabled(!labels.modelReady || labels.running || recs.isEmpty || app.training.isActive || rules.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
        }
    }
}
