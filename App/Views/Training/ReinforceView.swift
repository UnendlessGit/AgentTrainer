import AppKit
import ATCore
import ATRuntime
import Charts
import SwiftUI

/// Training tab › RL Training: reinforcement learning in a game that shows AgentTrainerEnv's data bar.
struct ReinforceView: View {
    @Bindable var app: AppModel
    let entry: ModelEntry
    @State private var chart = 0
    private var rl: ReinforceController { app.reinforce }
    private var mine: Bool { rl.isActive && rl.modelID == entry.id }
    /// This model's current or last session (kept after stopping).
    private var session: Bool { rl.showsSession(of: entry) }

    var body: some View {
        VStack(alignment: .leading, spacing: 24) {
            header.riseIn()
            if let e = rl.errorMessage { InlineError(message: e) }
            chatKeyWarning
            // Fixed height, so the space below goes to the chart row and its scrolling side column.
            stats.fixedSize(horizontal: false, vertical: true).riseIn(0.05)
            HStack(alignment: .top, spacing: 24) {
                // Both columns scroll on their own (the window picker can be long).
                ScrollView {
                    VStack(spacing: 24) {
                        chartPanel
                        GameConnectionPanel(app: app, active: mine, model: entry)
                    }
                    .padding(.bottom, 32)
                }
                .scrollIndicators(.never)
                .scrollBounceBehavior(.basedOnSize)
                ScrollView {
                    VStack(spacing: 16) {
                        RewardSettingsRows(app: app, entry: entry, rewards: rewardsBinding, locked: rl.isActive)
                        CheckpointsCard(app: app, entry: entry, rl: true)
                        RLLearningCard(app: app, entry: entry)
                        resources
                        if session, !rl.logs.isEmpty { logPanel }
                    }
                    .padding(.bottom, 32)
                }
                .scrollIndicators(.never)
                .scrollBounceBehavior(.basedOnSize)
                .frame(width: 350)
            }
            .frame(maxHeight: .infinity, alignment: .top)
            .riseIn(0.1)
        }
        .onAppear { if !rl.isActive { rl.loadHistory(for: entry) } }
        .onChange(of: entry.id) { _, _ in if !rl.isActive { rl.loadHistory(for: entry) } }
        .animation(Theme.spring, value: rl.phase)
    }

    /// Keys that open a game's chat (Roblox: / and Return): the model would type into it instead of playing.
    @ViewBuilder
    private var chatKeyWarning: some View {
        let risky = ["slash", "return"].filter { entry.definition.actions.keys.contains($0) && !app.runner.prefs.permissions.blockedKeys.contains($0) }
        if !risky.isEmpty {
            HStack(spacing: 12) {
                Image(systemName: "exclamationmark.bubble").foregroundStyle(Theme.warning)
                Text("This model can press \(risky.map { $0 == "slash" ? "/" : "Return" }.joined(separator: " and ")), which opens chat in Roblox: its key presses would go into the chat box instead of the game.")
                    .font(Theme.font(13)).foregroundStyle(Theme.text2).fixedSize(horizontal: false, vertical: true)
                Spacer(minLength: 8)
                Button("Block \(risky.count == 1 ? "it" : "them")") {
                    var p = app.runner.prefs
                    p.permissions.blockedKeys.formUnion(risky)
                    app.runner.prefs = p
                }
                .buttonStyle(.atSmall)
            }
            .padding(.horizontal, 16).padding(.vertical, 12)
            .background(Theme.warning.opacity(0.1), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        }
    }

    /// The model's reward settings, saved with it as they change.
    private var rewardsBinding: Binding<RewardSettings> {
        Binding(get: { entry.definition.reinforcement?.rewards ?? RewardSettings() },
                set: { v in
                    var def = entry.definition
                    var r = def.reinforcement ?? ReinforcementSettings()
                    r.rewards = v
                    def.reinforcement = r
                    app.models.saveEdits(def)
                })
    }

    // MARK: Header

    private var header: some View {
        HStack(alignment: .bottom, spacing: 16) {
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 8) {
                    if mine { LiveDot(color: rl.phase == .updating ? Theme.warning : Theme.ai) }
                    SectionLabel(mine ? rl.statusLine : rl.isActive ? "Another model is in RL Training" : stateLabel)
                }
                Menu {
                    ForEach(app.models.models) { m in Button(m.definition.name) { app.selectedModelID = m.id } }
                } label: {
                    HStack(alignment: .firstTextBaseline, spacing: 10) {
                        Text(entry.definition.name).displayStyle(42).lineLimit(1)
                        Image(systemName: "chevron.down").font(.system(size: 14, weight: .semibold)).foregroundStyle(Theme.muted)
                    }
                }
                .menuStyle(.button).buttonStyle(.plain).fixedSize()
                .disabled(rl.isActive)
                Text(subtitle).font(Theme.font(13)).foregroundStyle(Theme.muted)
            }
            Spacer()
            if mine {
                Button { rl.stop() } label: { Label(rl.phase == .stopping ? "Saving…" : "Stop and save", systemImage: "stop.fill") }
                    .buttonStyle(.atDestructive)
                    .disabled(rl.phase == .stopping)
                    .help("Stops playing, finishes the update in progress and saves (\(app.settings.stored.rlHotkey.display))")
            } else {
                Button { Task { await rl.start(model: entry) } } label: { Label("Start RL Training", systemImage: "play.fill") }
                    .buttonStyle(.atPrimary)
                    .disabled(rl.isActive || app.training.isActive || app.runner.isRunning || !canStart)
                    .help(startHelp)
            }
        }
    }

    private var canStart: Bool { entry.definition.initialization == .blank || !entry.checkpoints.isEmpty || app.downloads.isReady(entry.definition.initialization) }

    private var startHelp: String {
        if app.training.isActive { return "A model is training on recordings. Wait for it or stop it first." }
        if app.runner.isRunning { return "Stop the AI in the Run tab first: training plays in the same window." }
        if !canStart { return "Download the Pixel2Play weights in Models first." }
        return "Plays in the Run tab's window and learns from the game's rewards (\(app.settings.stored.rlHotkey.display))"
    }

    private var stateLabel: String {
        guard let r = entry.definition.reinforcement, r.updates > 0 else { return entry.definition.isTrained ? "Trained on recordings · not yet in a game" : "Not trained yet" }
        return "\(r.updates) update\(r.updates == 1 ? "" : "s") · \(r.episodes) episodes in games"
    }

    private var subtitle: String {
        let target = app.runner.selectedTarget.map { "Plays in \($0.info.appName ?? $0.info.title ?? "the selected window")" } ?? "Choose the game's window in the Run tab"
        let start = entry.definition.activeCheckpoint.map { "starts from \(CheckpointsCard.label($0, url: entry.url))" } ?? (entry.checkpoints.isEmpty ? "starts from \(entry.definition.initialization == .blank ? "scratch" : "Pixel2Play")" : "starts from the newest checkpoint")
        return "\(target) · \(start)"
    }

    // MARK: Stats

    private var stats: some View {
        let r = entry.definition.reinforcement
        let best = session ? rl.bestEpisode : nil
        return HStack(spacing: 0) {
            BigStat(value: session ? "\(rl.episodes.count)" : "–", caption: mine ? "episodes this session" : session ? "episodes last session" : "episodes this session", size: 38)
                .padding(22).frame(maxWidth: .infinity, alignment: .leading)
            divider
            BigStat(value: session ? rl.recentAverage.map(RLHUDView.signed) ?? "–" : "–", caption: "average reward, last 20", size: 38)
                .padding(22).frame(maxWidth: .infinity, alignment: .leading)
            divider
            BigStat(value: best.map { RLHUDView.signed($0.reward) } ?? "–", caption: best.map { "best episode · #\($0.index)\(mine ? "" : " last session")" } ?? "best episode", size: 38,
                    color: best == nil ? Theme.text : Theme.live)
                .padding(22).frame(maxWidth: .infinity, alignment: .leading)
            divider
            BigStat(value: "\(r?.updates ?? 0)", caption: r?.bestUpdate.map { "updates · best model at \($0)" } ?? "updates", size: 38)
                .padding(22).frame(maxWidth: .infinity, alignment: .leading)
        }
        .background(Theme.surface, in: RoundedRectangle(cornerRadius: 18, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 18, style: .continuous).strokeBorder(Theme.hairline))
        .animation(Theme.spring, value: rl.episodes.count)
    }

    private var divider: some View { Rectangle().fill(Color.white.opacity(0.06)).frame(width: 1).padding(.vertical, 18) }

    // MARK: Chart

    private var chartPanel: some View {
        Panel(padding: 20) {
            VStack(alignment: .leading, spacing: 16) {
                HStack {
                    Segmented(options: [(0, "Episodes"), (1, "Updates"), (2, "Learning")], selection: $chart, compact: true)
                    Spacer()
                    legend
                }
                Group {
                    switch chart {
                    case 0: episodeChart
                    case 1: updateChart
                    default: learningChart
                    }
                }
                .frame(height: 280)
            }
        }
    }

    @ViewBuilder
    private var legend: some View {
        HStack(spacing: 14) {
            switch chart {
            case 0: legendItem(Color.white.opacity(0.35), "Episode reward"); legendItem(Theme.ai, "Running average")
            case 1: legendItem(Theme.ai, "Average reward per update")
            default: legendItem(Theme.live, "Value explains"); legendItem(Theme.warning, "Policy change ×10")
            }
        }
    }

    private func legendItem(_ c: Color, _ s: String) -> some View {
        HStack(spacing: 7) { Capsule().fill(c).frame(width: 14, height: 2); Text(s).font(Theme.font(12)).foregroundStyle(Theme.text2) }
    }

    @ViewBuilder
    private var episodeChart: some View {
        let eps = session ? rl.episodes : []
        if eps.count < 2 {
            empty(mine ? "Episode rewards appear here as episodes finish." : "Start RL Training to see each episode's reward.")
        } else {
            let avg = running(eps.map(\.reward))
            Chart {
                ForEach(eps, id: \.index) { e in
                    PointMark(x: .value("Episode", e.index), y: .value("Reward", e.reward)).foregroundStyle(Color.white.opacity(0.35)).symbolSize(14)
                }
                ForEach(Array(avg.enumerated()), id: \.offset) { i, v in
                    LineMark(x: .value("Episode", eps[i].index), y: .value("Average", v)).foregroundStyle(Theme.ai).lineStyle(StrokeStyle(lineWidth: 2.2))
                }
            }
            .chartXAxisLabel("Episode").chartYAxisLabel("Reward")
        }
    }

    @ViewBuilder
    private var updateChart: some View {
        let ups = rl.updates.filter { !$0.valueWarmup }
        if ups.isEmpty {
            empty("The average reward of each update's episodes, across all sessions.")
        } else {
            Chart(ups, id: \.update) { u in
                LineMark(x: .value("Update", u.update), y: .value("Reward", u.meanReward)).foregroundStyle(Theme.ai).lineStyle(StrokeStyle(lineWidth: 2.2))
                if u.isBest { PointMark(x: .value("Update", u.update), y: .value("Reward", u.meanReward)).foregroundStyle(Theme.live) }
            }
            .chartXAxisLabel("Update").chartYAxisLabel("Average reward")
        }
    }

    @ViewBuilder
    private var learningChart: some View {
        let ups = rl.updates
        if ups.isEmpty {
            empty("How well the model predicts rewards, and how much each update changes it.")
        } else {
            Chart(ups, id: \.update) { u in
                LineMark(x: .value("Update", u.update), y: .value("Value", u.explainedVariance), series: .value("s", "ev")).foregroundStyle(Theme.live)
                LineMark(x: .value("Update", u.update), y: .value("Value", min(1, u.kl * 10)), series: .value("s", "kl")).foregroundStyle(Theme.warning)
            }
            .chartYScale(domain: -0.5 ... 1)
            .chartXAxisLabel("Update")
        }
    }

    private func running(_ v: [Double]) -> [Double] {
        var out: [Double] = [], acc: Double?
        for x in v { acc = acc.map { $0 * 0.85 + x * 0.15 } ?? x; out.append(acc!) }
        return out
    }

    private func empty(_ s: String) -> some View {
        Text(s).font(Theme.font(13)).foregroundStyle(Theme.muted).frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    // MARK: Side column

    /// The same "This Mac" card as Behaviour Training, plus how fast the model is deciding.
    private var resources: some View {
        let tc = app.training
        return Rows(title: "This Mac") {
            Row(title: "GPU") { value(tc.gpuUtilization.map { "\(Int($0))%" } ?? "–") }
            Row(title: "Decisions") { value(mine && rl.decisionsPerSecond > 0 ? String(format: "%.1f / s", rl.decisionsPerSecond) : "–") }
            Row(title: "Last update") { value(rl.updates.last.map { String(format: "%.0f s · %d decisions", $0.seconds, $0.steps) } ?? "–") }
            Row(title: "Thermals") { value(thermalText(tc.thermal)).foregroundStyle(tc.thermal.rawValue >= 2 ? Theme.warning : Theme.text2) }
        }
    }

    private func value(_ s: String) -> some View { Text(s).font(Theme.font(13)).monospacedDigit().foregroundStyle(Theme.text2) }

    private func thermalText(_ t: ProcessInfo.ThermalState) -> String {
        switch t {
        case .nominal: "Normal"
        case .fair: "Warm"
        case .serious: "Hot · throttling"
        case .critical: "Critical"
        @unknown default: "–"
        }
    }

    private var logPanel: some View {
        Panel(padding: 16) {
            VStack(alignment: .leading, spacing: 6) {
                Text("Engine log").font(Theme.font(14, .semibold)).padding(.bottom, 4)
                ForEach(Array(rl.logs.suffix(8).enumerated()), id: \.offset) {
                    Text($0.element).font(.system(size: 11, design: .monospaced)).foregroundStyle(Theme.muted).fixedSize(horizontal: false, vertical: true)
                }
            }
        }
    }
}

// MARK: Game connection

/// Which window the model plays in, whether the game's data bar is seen, and its inputs live.
struct GameConnectionPanel: View {
    let app: AppModel
    let active: Bool
    var model: ModelEntry? = nil

    var body: some View {
        let env = app.reinforce.env
        let judgeOnly = (model?.definition.reinforcement?.rewards.source ?? .game) == .judge
        return Panel {
            VStack(alignment: .leading, spacing: 12) {
                HStack {
                    Text("Game").font(Theme.font(14, .semibold))
                    Spacer()
                    Button("Change window") { app.tab = .run }.buttonStyle(.atQuiet)
                        .help("RL Training plays in the window chosen in the Run tab (and watches its numbered extra windows)")
                }
                HStack(spacing: 10) {
                    WindowNumberBadge(label: "MAIN", isMain: true, size: 20)
                    Text(app.runner.selectedTarget.map { $0.info.appName ?? $0.info.title ?? "Window" } ?? "No window chosen in the Run tab")
                        .font(Theme.font(13.5, .medium)).lineLimit(1)
                        .foregroundStyle(app.runner.selectedTarget == nil ? Theme.warning : Theme.text)
                }
                // the extra windows this model watches (numbers given in the Run tab)
                ForEach(model?.definition.architecture.extraViews ?? []) { v in
                    let t = app.windows.target(number: v.number)
                    HStack(spacing: 10) {
                        WindowNumberBadge(label: "\(v.number)", size: 20, warning: t == nil)
                        Text(t.map { "\(v.name) · \($0.name)" } ?? "\(v.name) · no window has number \(v.number): right-click one in the Run tab")
                            .font(Theme.font(13)).lineLimit(1).foregroundStyle(t == nil ? Theme.warning : Theme.text2)
                    }
                }
                if judgeOnly {
                    Text(active ? "Judge only: no data bar needed. Episodes run on a timer\(model?.definition.reinforcement?.rewards.resetKey != nil ? ", with the reset key between them" : "")."
                         : "Judge only: works in any game, no data bar needed. The Judge rewards what it learned is good from your marked recordings.")
                        .font(Theme.font(12.5)).foregroundStyle(Theme.muted).fixedSize(horizontal: false, vertical: true)
                } else if active {
                    HStack(spacing: 8) {
                        Circle().fill(env.phase == .searching ? Theme.warning : Theme.live).frame(width: 7, height: 7)
                        Text(connection(env)).font(Theme.font(12.5)).foregroundStyle(Theme.text2)
                    }
                    if let schema = env.schema {
                        VStack(alignment: .leading, spacing: 7) {
                            Text("\(schema.inputs.count) input\(schema.inputs.count == 1 ? "" : "s") from the game").font(Theme.font(12)).foregroundStyle(Theme.muted)
                            ForEach(Array(schema.inputs.enumerated()), id: \.offset) { i, spec in
                                InputRow(spec: spec, scaled: i < env.values.count ? env.values[i] : nil)
                            }
                        }
                    }
                } else {
                    Text("The game needs AgentTrainer's data bar. The AI skill sets it up for you: tell Claude or Codex what the AI should be rewarded and punished for. Once training starts, the game's inputs show here with their live values.")
                        .font(Theme.font(12.5)).foregroundStyle(Theme.muted).fixedSize(horizontal: false, vertical: true)
                    Button { app.settingsSection = .skill; app.tab = .settings } label: { Label("Get the AI skill", systemImage: "sparkles") }
                        .buttonStyle(.atSmall)
                }
            }
        }
        .task { if app.windows.targets.isEmpty { await app.windows.refresh() } }
    }

    func connection(_ s: RLCollector.Status) -> String {
        switch s.phase {
        case .searching: "Looking for the data bar at the bottom of the game"
        case .readingInputs: String(format: "Reading the game's inputs · %.0f%%", s.schemaProgress * 100)
        case .waiting, .holding, .playing: "Connected · episode \(s.environmentEpisode)" + (s.timeLimit.map { String(format: " · %.0f s limit", $0) } ?? "")
        }
    }
}

private struct InputRow: View {
    let spec: RLInputSpec
    let scaled: Float?
    var body: some View {
        let v = scaled ?? 0
        let clipped = abs(v) > 0.995
        HStack(spacing: 10) {
            Text(spec.name).font(Theme.font(12.5)).foregroundStyle(Theme.text).lineLimit(1).frame(maxWidth: .infinity, alignment: .leading)
            GeometryReader { g in
                ZStack(alignment: .leading) {
                    Capsule().fill(Theme.track)
                    Rectangle().fill(Color.white.opacity(0.25)).frame(width: 1).offset(x: g.size.width / 2)
                    Circle().fill(clipped ? Theme.warning : Theme.ai).frame(width: 7, height: 7)
                        .offset(x: CGFloat((v + 1) / 2) * (g.size.width - 7))
                }
            }
            .frame(width: 70, height: 7)
            Text(scaled.map { String(format: "%.2f", spec.value($0)) } ?? "–").font(Theme.font(12)).monospacedDigit()
                .foregroundStyle(clipped ? Theme.warning : Theme.text2).frame(width: 58, alignment: .trailing)
        }
        .help(clipped ? "\(spec.name) is at the edge of its range (\(spec.min)…\(spec.max)): widen the range in the game so the AI can tell values apart." : "\(spec.name): range \(spec.min)…\(spec.max)")
    }
}

// MARK: Learning settings

/// A summary of the model's RL Training settings; they're changed in Models › RL Training.
struct RLLearningCard: View {
    let app: AppModel
    let entry: ModelEntry

    var body: some View {
        let def = entry.definition
        let isNew = !def.isTrained && def.initialization == .blank
        let hp = def.reinforcement?.hyperparameters ?? (isNew ? .forNewModel : RLHyperparameters())
        Rows(title: "Learning", footer: "Set per model in Models › RL Training, each with a description. Changes apply the next time RL Training starts.") {
            Row(title: "Decisions per update") { value(hp.stepsPerUpdate >= 1024 ? "\(hp.stepsPerUpdate / 1024)k" : "\(hp.stepsPerUpdate)") }
            Row(title: "Learning speed") { value(String(format: "%.0e", hp.learningRate)) }
            Row(title: "Reward horizon") { value(String(format: "%.1f s", hp.rewardHalfLifeSeconds)) }
            Row(title: "Exploration · stay near start") { value(String(format: "%.3f · %@", hp.entropyCoefficient, hp.stayCloseCoefficient == 0 ? "off" : String(format: "%.2f", hp.stayCloseCoefficient))) }
            Button {
                app.selectedModelID = entry.id
                app.modelSection = .rl
                app.tab = .models
            } label: { Label("Change in Models", systemImage: "slider.horizontal.3") }
                .buttonStyle(.atSmall)
        }
    }

    private func value(_ s: String) -> some View { Text(s).font(Theme.font(13)).monospacedDigit().foregroundStyle(Theme.text2) }
}
