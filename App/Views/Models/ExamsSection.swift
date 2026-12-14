import ATCapture
import ATCore
import SwiftUI

/// Models › Exams: score a model the same way every time and see how it ranks against your other
/// models. Closed-loop exams play (Test Arena here, games with a data bar from Run); offline exams
/// only read held-out Library recordings.
struct ExamsSection: View {
    let app: AppModel
    let entry: ModelEntry
    private var exams: ExamController { app.exams }

    var body: some View {
        VStack(alignment: .leading, spacing: 18) {
            overview
            HStack(alignment: .top, spacing: 18) {
                arenaPanel
                VStack(alignment: .leading, spacing: 18) {
                    recordingsPanel
                    gamePanel
                }
            }
            results
        }
    }

    // MARK: Overview

    private var overview: some View {
        Panel {
            VStack(alignment: .leading, spacing: 14) {
                HStack(alignment: .top, spacing: 16) {
                    VStack(alignment: .leading, spacing: 6) {
                        HStack(spacing: 8) {
                            Text("Exams").font(Theme.font(16, .semibold))
                            if exams.running?.modelID == entry.id { Pill(text: "Running", color: Theme.accentLine) }
                        }
                        Text("The same test every time, so you can tell whether a change really helped. Playing exams count what the model achieves on its own; recordings exams score how well it predicts what you did on recordings it never trained on (they are only read, never changed).")
                            .font(Theme.font(13)).foregroundStyle(Theme.muted).fixedSize(horizontal: false, vertical: true)
                    }
                    Spacer(minLength: 8)
                    VStack(alignment: .trailing, spacing: 6) {
                        Text("Checkpoint").font(Theme.font(12)).foregroundStyle(Theme.muted)
                        Picker("", selection: checkpointBinding) {
                            Text("Run's (\(entry.definition.activeCheckpoint ?? entry.checkpoints.last ?? "none"))").tag(String?.none)
                            ForEach(entry.checkpoints.reversed(), id: \.self) { Text($0).tag(Optional($0)) }
                        }
                        .labelsHidden().fixedSize()
                    }
                }
                if let r = exams.running {
                    HStack(spacing: 12) {
                        ProgressView().controlSize(.small)
                        Text(r.title + (exams.progress.map { " · \($0)" } ?? "")).font(Theme.font(13)).foregroundStyle(Theme.text2)
                        Spacer()
                        Button("Stop") { exams.cancel() }.buttonStyle(.atSmall)
                    }
                }
                if let e = exams.errorMessage {
                    Text(e).font(Theme.font(12)).foregroundStyle(Theme.dangerText).fixedSize(horizontal: false, vertical: true)
                }
                if entry.checkpoints.isEmpty {
                    Text("Train this model first: exams score a trained checkpoint.").font(Theme.font(12)).foregroundStyle(Theme.warning)
                }
            }
        }
    }

    // MARK: Test Arena

    private var arenaPanel: some View {
        Rows(title: "Test Arena", footer: "Plays fixed games (the same seeds for every model) and compares each episode with the scripted expert and with random input: 0% = random, 100% = expert. Runs as fast as your Mac allows, not in real time.") {
            Row(title: "Game") {
                Picker("", selection: Bindable(exams).arenaMode) { ForEach(ArenaGame.Mode.allCases) { Text($0.title).tag($0) } }.labelsHidden().fixedSize()
            }
            Row(title: "Episodes", detail: "More episodes give a steadier score (the ± shrinks).") { NumberStepper(value: Bindable(exams).arenaSettings.episodes, range: 1 ... 50) }
            LabeledSlider(title: "Episode length", value: Bindable(exams).arenaSettings.seconds, range: 10 ... 300, step: 10, format: { "\(Int($0)) s" })
            LabeledSlider(title: "Temperature", value: Bindable(exams).arenaSettings.temperature, range: 0 ... 1.5, step: 0.05, format: { String(format: "%.2f", $0) })
            Row(title: "Past actions", detail: "Feed the model its own past actions. Starts as Run's “Feed the model its own past actions” setting.") {
                Toggle("", isOn: Bindable(exams).arenaSettings.useActionHistory).toggleStyle(.oled).labelsHidden()
            }
            HStack {
                Spacer()
                Button("Run exam") { exams.runArena(entry) }.buttonStyle(.atSmallPrimary).disabled(exams.isRunning || entry.checkpoints.isEmpty)
            }
        }
    }

    // MARK: Recordings

    private var allFolders: [(key: String, count: Int)] {
        let lib = app.library
        var counts: [String: Int] = [:]
        for r in lib.all { if let k = lib.folderKey(r.folder) { counts[k, default: 0] += 1 } }
        return counts.map { ($0.key, $0.value) }.sorted { $0.key.localizedStandardCompare($1.key) == .orderedAscending }
    }

    private var recordingsPanel: some View {
        let chosen = exams.folders(for: entry)
        let parts = exams.heldOut(for: entry, folders: chosen)
        let scored = parts.reduce(0) { $0 + $1.scored.count }
        return Rows(title: "Recordings", footer: "Scores the recordings this model's training held out (for folders it trained on) or the folder's usual held-out share (for folders it didn't). Recordings are only read.") {
            Row(title: "Folders", detail: chosen.isEmpty ? "None chosen" : parts.map { "\($0.folder.isEmpty ? "Library" : $0.folder): \($0.scored.count) of \($0.all.count)\($0.trained ? "" : " (never trained on)")" }.joined(separator: " · ")) {
                Menu("Choose") {
                    ForEach(allFolders, id: \.key) { f in
                        Toggle("\(f.key.isEmpty ? "Library" : f.key) (\(f.count))", isOn: Binding(
                            get: { chosen.contains(f.key) },
                            set: { on in
                                var c = chosen
                                if on { c.append(f.key) } else { c.removeAll { $0 == f.key } }
                                exams.recordingFolders[entry.id] = c.sorted()
                            }))
                    }
                    Divider()
                    Button("This model's training folders") { exams.recordingFolders[entry.id] = nil }
                }
                .menuStyle(.button).fixedSize()
            }
            Row(title: "Clips scored", detail: "Spread evenly over the held-out recordings, each one memory long.") {
                NumberStepper(value: Bindable(exams).recordingSettings.maxClips, range: 8 ... 256, step: 8)
            }
            HStack {
                Text("\(scored) recording\(scored == 1 ? "" : "s") will be scored").font(Theme.font(12)).foregroundStyle(Theme.muted)
                Spacer()
                Button("Score recordings") { exams.runRecordings(entry) }.buttonStyle(.atSmallPrimary).disabled(exams.isRunning || entry.checkpoints.isEmpty || scored == 0)
            }
        }
    }

    private var gamePanel: some View {
        Rows(title: "Games", footer: "A game that shows AgentTrainer's data bar is an exam too: turn on Exam in Run, and the model plays that many episodes from the start (it presses the go key), then the episodes' rewards and endings are saved here.") {
            HStack {
                Spacer()
                Button("Open Run") { app.selectedModelID = entry.id; app.runner.selectedModelID = entry.id; app.tab = .run }.buttonStyle(.atSmall)
            }
        }
    }

    // MARK: Results

    private var results: some View {
        let mine = exams.records(for: entry)
        let kinds = Array(Set(mine.map(\.kind.key))).sorted()
        return VStack(alignment: .leading, spacing: 18) {
            if mine.isEmpty {
                Panel { Text("No exams yet. Results appear here, ranked against your other models that took the same exam.").font(Theme.font(13)).foregroundStyle(Theme.muted) }
            }
            ForEach(kinds, id: \.self) { key in
                let board = exams.leaderboard(key)
                if let kind = board.first?.record.kind {
                    Rows(title: ExamText.title(kind), footer: ExamText.footer(kind)) {
                        ForEach(Array(board.prefix(12).enumerated()), id: \.element.record.id) { i, item in
                            leaderRow(rank: i + 1, item.entry, item.record)
                        }
                    }
                }
            }
        }
    }

    private func leaderRow(rank: Int, _ e: ModelEntry, _ r: ExamRecord) -> some View {
        let isMine = e.id == entry.id
        return HStack(alignment: .firstTextBaseline, spacing: 12) {
            Text("\(rank)").font(Theme.font(13, .semibold)).monospacedDigit().foregroundStyle(Theme.faint).frame(width: 22, alignment: .trailing)
            VStack(alignment: .leading, spacing: 2) {
                Text(r.modelName).font(Theme.font(14, isMine ? .semibold : .regular)).foregroundStyle(isMine ? Theme.accentLine : Theme.text)
                Text("\(r.checkpoint) · \(e.definition.architecture.stepRateHz) decisions/s · \(r.date.formatted(date: .abbreviated, time: .shortened))\(r.note.map { " · \($0)" } ?? "")")
                    .font(Theme.font(11.5)).foregroundStyle(Theme.muted)
            }
            Spacer(minLength: 8)
            Text(ExamText.headline(r)).font(Theme.font(13, .medium)).monospacedDigit().foregroundStyle(Theme.text2).multilineTextAlignment(.trailing)
        }
        .contextMenu {
            Button("Delete this result", role: .destructive) { exams.delete(r, model: e.url) }
        }
    }

    private var checkpointBinding: Binding<String?> {
        Binding(get: { exams.checkpoint[entry.id] }, set: { exams.checkpoint[entry.id] = $0 })
    }
}

/// How exam results are described in the app.
enum ExamText {
    static func title(_ k: ExamKind) -> String {
        switch k {
        case .arena(let m, let v): "Test Arena · \(ArenaGame.Mode(rawValue: m)?.title ?? m)" + ((v ?? 1) > 1 ? " · rules v\(v ?? 1)" : "")
        case .game(let n): "Game · \(n)"
        case .recordings(let f): "Recordings · " + (f.isEmpty ? "–" : f.map { $0.isEmpty ? "Library" : $0 }.joined(separator: " + "))
        }
    }

    static func footer(_ k: ExamKind) -> String {
        switch k {
        case .arena(let m, _):
            let fail = ArenaGame.Mode(rawValue: m)?.failurePlural.map { " Also shows \($0) per episode." } ?? ""
            return "Ranked by share of the expert's score (0% random, 100% expert), ± standard error." + fail
        case .game: return "Ranked by mean reward per episode, ± standard error."
        case .recordings: return "Ranked by held-out loss (lower is better, averaged with past actions hidden as in training's “best”). Losses only compare fairly between models with the same decisions per second. Timing: how far predicted presses are from yours; causality: how much the model's choice changes with what it sees (near 0: it barely looks; very high: it may have overfit)."
        }
    }

    static func headline(_ r: ExamRecord) -> String {
        switch r.kind {
        case .arena(let m, _):
            var s = r.relativeToExpert.map { String(format: "%.0f%% ± %.0f%% of expert", $0 * 100, (r.relativeStandardError ?? 0) * 100) }
                ?? String(format: "score %.1f", r.meanScore)
            if let f = ArenaGame.Mode(rawValue: m)?.failurePlural { s += String(format: "\n%.1f %@ · %d episodes", r.meanFailures, f, r.episodes.count) }
            else { s += "\n\(r.episodes.count) episodes" }
            return s
        case .game:
            var s = String(format: "reward %.2f ± %.2f", r.meanScore, r.scoreStandardError)
            if let sr = r.successRate { s += String(format: " · %.0f%% success", sr * 100) }
            return s + "\n\(r.episodes.count) episodes"
        case .recordings:
            guard let m = r.offline else { return "–" }
            var top = String(format: "loss %.3f · key F1 %.2f · causality %.2f", m.loss ?? 0, m.keyF1, m.causality ?? 0)
            var bottom: [String] = []
            if let v = m.onsetErrorMs { bottom.append(String(format: "presses ±%.0f ms", v)) }
            if let v = m.missedPresses { bottom.append(String(format: "%.0f%% missed", v * 100)) }
            if let v = m.holdErrorMs { bottom.append(String(format: "holds ±%.0f ms", v)) }
            if let v = m.mouseErrorPointsPerSecond { bottom.append(String(format: "mouse ±%.0f pt/s", v)) }
            if let v = m.mouseJerkRatio { bottom.append(String(format: "jerk ×%.1f", v)) }
            if m.historyReliance != nil { top += String(format: " · history +%.3f", m.historyReliance ?? 0) }
            return top + (bottom.isEmpty ? "" : "\n" + bottom.joined(separator: " · "))
        }
    }
}
