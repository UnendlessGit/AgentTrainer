import ATCore
import ATRuntime
import SwiftUI

/// Models › Judge: a second AI that learns what's good and bad from your marked recordings, then
/// rewards the model during RL Training in any game.
struct JudgeSection: View {
    let app: AppModel
    let entry: ModelEntry
    @Binding var def: ModelDefinition

    private var judges: JudgeController { app.judges }
    private var info: JudgeInfo? { judges.info(for: entry) }
    private var busy: Bool { judges.training == entry.id }
    private var summary: JudgeController.Summary? { judges.summaries[entry.id] }

    var body: some View {
        VStack(alignment: .leading, spacing: 18) {
            overview
            HStack(alignment: .top, spacing: 18) {
                VStack(alignment: .leading, spacing: 18) {
                    howToMark
                    folders
                }
                VStack(alignment: .leading, spacing: 18) {
                    sees
                    useIt
                    if let i = info { details(i) }
                }
            }
        }
        .onAppear { judges.refreshSummary(entry, definition: def) }
        .onChange(of: def.judge) { _, _ in judges.refreshSummary(entry, definition: def) }
        .onChange(of: def.dataFolders) { _, _ in judges.refreshSummary(entry, definition: def) }
        .onChange(of: app.library.all.count) { _, _ in judges.refreshSummary(entry, definition: def) }
    }

    // MARK: Overview

    private var overview: some View {
        Panel {
            VStack(alignment: .leading, spacing: 16) {
                HStack(alignment: .top, spacing: 16) {
                    ZStack {
                        Circle().fill(Theme.good.opacity(0.14)).frame(width: 46, height: 46)
                        Image(systemName: "checkmark.seal.fill").font(.system(size: 20)).foregroundStyle(Theme.good)
                    }
                    VStack(alignment: .leading, spacing: 6) {
                        HStack(spacing: 8) {
                            Text("Judge").font(Theme.font(16, .semibold))
                            Pill(text: busy ? "Training now" : info == nil ? "Not trained" : "Ready", color: busy ? Theme.ai : info == nil ? Theme.muted : Theme.good)
                        }
                        Text("A second, small AI that watches the game and scores each moment good, bad or neutral. It learns from the moments you mark, then rewards \(def.name) during RL Training, in any game, without changing the game.")
                            .font(Theme.font(13)).foregroundStyle(Theme.muted).fixedSize(horizontal: false, vertical: true)
                    }
                    Spacer(minLength: 8)
                    trainButton
                }
                if busy {
                    VStack(alignment: .leading, spacing: 6) {
                        HStack(spacing: 10) {
                            ProgressView(value: judges.progress).tint(Theme.good)
                            Button("Stop") { judges.cancel() }.buttonStyle(.atSmall)
                        }
                        Text(judges.status).font(Theme.font(12)).foregroundStyle(Theme.muted).lineLimit(1)
                    }
                    .transition(.opacity)
                }
                if let e = judges.errorMessage { Text(e).font(Theme.font(12.5)).foregroundStyle(Theme.warning).fixedSize(horizontal: false, vertical: true) }
                HStack(alignment: .top, spacing: 32) {
                    BigStat(value: summary.map { "\($0.marked)" } ?? "–", caption: "marked recordings", size: 28)
                    BigStat(value: summary.map { $0.good.durationText } ?? "–", caption: "good", size: 28, color: (summary?.good ?? 0) > 0 ? Theme.good : Theme.text)
                    BigStat(value: summary.map { $0.bad.durationText } ?? "–", caption: "bad", size: 28, color: (summary?.bad ?? 0) > 0 ? Theme.bad : Theme.text)
                    BigStat(value: info?.score.map { "\(Int(($0 * 100).rounded()))%" } ?? "–", caption: info == nil ? "check score" : "check score on held-out moments", size: 28)
                }
                if let s = summary, s.marked > 0, s.good + s.bad < 20 {
                    Label("A few more marks will help: aim for at least 20 seconds of good and bad together, from different situations.", systemImage: "lightbulb")
                        .font(Theme.font(12.5)).foregroundStyle(Theme.text2).fixedSize(horizontal: false, vertical: true)
                }
            }
        }
        .animation(Theme.spring, value: busy)
    }

    @ViewBuilder private var trainButton: some View {
        let canTrain = !entry.checkpoints.isEmpty && (summary?.marked ?? 0) > 0
        Button(info == nil ? "Train the Judge" : "Train again") { judges.train(entry) }
            .buttonStyle(.atSmallPrimary)
            .disabled(busy || judges.training != nil || !canTrain)
            .help(entry.checkpoints.isEmpty ? "Train \(def.name) first: the Judge sees through the model's trained eye."
                  : (summary?.marked ?? 0) == 0 ? "Mark good and bad moments in some recordings first." : "Takes about a minute. The model itself isn't changed.")
    }

    // MARK: Marking

    private var howToMark: some View {
        let st = app.settings.stored
        return Rows(title: "Teach it", footer: "Unmarked moments count as neutral. Mark clear examples: crashes, falls and getting stuck as bad; the things you want more of as good. Corrections are never marked for you.") {
            step("record.circle", "While you record", "Press \(st.rewardHotkey.display) to reward and \(st.punishHotkey.display) to punish. Each press marks \(st.feedbackWindow.description).")
            step("play.circle", "While the AI plays", "Record it in Run with \(st.recordAIHotkey.display), then reward and punish what it does. The best examples: its own mistakes.")
            step("paintbrush.pointed", "In the Library", "Press G or B where a moment starts and again where it ends, or let Auto mark it from rules you write.")
        }
    }

    private func step(_ icon: String, _ title: String, _ detail: String) -> some View {
        HStack(alignment: .top, spacing: 12) {
            Image(systemName: icon).font(.system(size: 15)).foregroundStyle(Theme.text2).frame(width: 22).padding(.top, 1)
            VStack(alignment: .leading, spacing: 3) {
                Text(title).font(Theme.font(14, .medium))
                Text(detail).font(Theme.font(12.5)).foregroundStyle(Theme.muted).fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 0)
        }
    }

    // MARK: Folders

    private var folders: some View {
        let own = def.judge?.folders != nil
        let lib = app.library
        return Rows(title: "Learns from", footer: own ? "Marked recordings in the folders ticked here." : "The marked recordings in \(def.name)'s training folders (Models › Data).") {
            Toggle(isOn: Binding(get: { !own }, set: { same in
                var j = def.judge ?? JudgeSettings()
                j.folders = same ? nil : (def.dataFolders ?? [])
                def.judge = j
            }).animation(Theme.snappy)) {
                Row(title: "Same folders as Behaviour Training")
            }
            .toggleStyle(.oled)
            if own {
                ForEach(lib.flatFolders, id: \.url) { f in
                    if let key = lib.folderKey(f.url) {
                        let on = def.judge?.folders?.contains(key) == true
                        Button {
                            var j = def.judge ?? JudgeSettings()
                            var list = Set(j.folders ?? [])
                            if on { list.remove(key) } else { list.insert(key) }
                            j.folders = list.sorted()
                            def.judge = j
                        } label: {
                            HStack(spacing: 10) {
                                Image(systemName: on ? "checkmark.circle.fill" : "circle").foregroundStyle(on ? Theme.good : Theme.faint)
                                Text(f.name).font(Theme.font(13.5)).lineLimit(1)
                                Spacer()
                            }
                            .padding(.leading, CGFloat(f.depth) * 16)
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                    }
                }
            }
        }
    }

    // MARK: What it sees

    private var sees: some View {
        let on = def.judge?.seesActions ?? false
        let trainedWith = info.map { ($0.actionFeatures ?? 0) > 0 }
        return Rows(title: "What it sees", footer: trainedWith != nil && trainedWith != on ? "Train it again for this to take effect: the Judge learns with or without the AI's actions." : nil) {
            Row(title: "The game", detail: "The last \(String(format: "%.1f", Double(JudgeTrainer.context) / 10)) seconds of the picture, through \(def.name)'s own eye.") {
                Image(systemName: "checkmark").foregroundStyle(Theme.muted)
            }
            Toggle(isOn: Binding(get: { on }, set: { v in
                var j = def.judge ?? JudgeSettings()
                j.seesActions = v
                def.judge = j
            })) {
                Row(title: "The AI's actions too", detail: "Also what was pressed over those seconds and the action just chosen (keys, buttons, mouse), so it can tell what the AI is trying to do, not just how things look. It learns this from the input in your recordings, then sees the AI's own actions in RL Training.")
            }
            .toggleStyle(.oled)
        }
    }

    // MARK: Using it

    private var useIt: some View {
        let r = def.reinforcement?.rewards ?? RewardSettings()
        return Rows(title: "Use it", footer: "The Judge is used in RL Training once you choose it as a reward source. A Judge can be fooled: if the AI finds a trick that looks good to it, mark that trick bad and train it again.") {
            Row(title: "RL Training rewards", detail: r.source == .game ? "From the game's data bar only." : r.source == .judge ? "From the Judge." : "From the game and the Judge.") {
                Button("Choose") {
                    app.modelSection = .rl
                }
                .buttonStyle(.atSmall)
            }
            Row(title: "Check it on a recording", detail: "In the Library, open a recording and press Judge: its verdict is drawn under your marks.") {
                Button("Library") { app.tab = .library }.buttonStyle(.atSmall)
            }
        }
    }

    private func details(_ i: JudgeInfo) -> some View {
        Rows(title: "Last trained") {
            Row(title: "When") { value(i.trainedAt.formatted(.relative(presentation: .named))) }
            Row(title: "From") { value("\(i.recordings) recording\(i.recordings == 1 ? "" : "s") · \(i.goodSeconds.durationText) good · \(i.badSeconds.durationText) bad") }
            Row(title: "Catches good moments") { value(percent(i.goodRecall)) }
            Row(title: "Catches bad moments") { value(percent(i.badRecall)) }
            Row(title: "False alarms", detail: "Neutral moments it called good or bad.") { value(percent(i.falseAlarms)) }
            Row(title: "Sees") { value("\(i.frameSize)×\(i.frameSize) · the last \(String(format: "%.1f", Double(i.context) / i.rateHz)) s\((i.actionFeatures ?? 0) > 0 ? " · with the AI's actions" : "")") }
        }
    }

    private func percent(_ v: Double?) -> String { v.map { "\(Int(($0 * 100).rounded()))%" } ?? "not enough held out" }
    private func value(_ s: String) -> some View { Text(s).font(Theme.font(13)).foregroundStyle(Theme.text2).lineLimit(1) }
}
