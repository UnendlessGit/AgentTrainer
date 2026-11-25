import ATCore
import SwiftUI

/// Where RL Training's rewards come from (the game's data bar, the Judge, or both) and, for the
/// Judge alone, how episodes work without a game to start and end them.
struct RewardSettingsRows: View {
    let app: AppModel
    let entry: ModelEntry
    @Binding var rewards: RewardSettings
    var locked = false

    private var judge: JudgeInfo? { app.judges.info(for: entry) }

    var body: some View {
        VStack(alignment: .leading, spacing: 18) {
            Rows(title: "Rewards", footer: footer) {
                Row(title: "Reward from") {
                    Segmented(options: RewardSettings.Source.allCases.map { ($0, $0.label) }, selection: $rewards.source.animation(Theme.spring), compact: true).fixedSize()
                }
                Text(sourceDetail).font(Theme.font(12.5)).foregroundStyle(Theme.muted).fixedSize(horizontal: false, vertical: true)
                if rewards.source.usesJudge {
                    judgeStatus
                    LabeledSlider(title: "Judge strength", value: $rewards.judgeStrength, range: 0.1 ... 5, step: 0.1,
                                  format: { String(format: "%.1f / s", $0) })
                    Text("Reward per second when the Judge is sure a moment is good (the same, negative, when it's sure it's bad).\(rewards.source == .both ? " Weigh it against the game's own rewards." : "")")
                        .font(Theme.font(12)).foregroundStyle(Theme.muted).fixedSize(horizontal: false, vertical: true)
                }
            }
            if rewards.source == .judge {
                Rows(title: "Episodes", footer: "With no data bar, nothing tells AgentTrainer when the game starts or ends a round, so episodes run on a timer. A reset key (e.g. R to respawn) gives each one a fresh start.") {
                    LabeledSlider(title: "Episode length", value: $rewards.episodeSeconds, range: 5 ... 180, step: 5, format: { "\(Int($0)) s" })
                    Row(title: "Reset key", detail: rewards.resetKey == nil ? "None: the next episode carries on from where the last one ended." : "Pressed between episodes.") {
                        ResetKeyMenu(key: $rewards.resetKey)
                    }
                    if rewards.resetKey != nil {
                        LabeledSlider(title: "Wait after reset", value: $rewards.resetWaitSeconds, range: 0 ... 10, step: 0.5, format: { String(format: "%.1f s", $0) })
                        Toggle(isOn: $rewards.endOnBad.animation(Theme.snappy)) {
                            Row(title: "End when it's clearly bad", detail: "Ends the episode (and resets) when the Judge is sure something bad is happening, e.g. a crash, instead of playing on stuck.")
                        }
                        .toggleStyle(.oled)
                        if rewards.endOnBad {
                            LabeledSlider(title: "Sure enough", value: $rewards.badThreshold, range: 0.5 ... 0.99, step: 0.01, format: { "\(Int(($0 * 100).rounded()))%" })
                            LabeledSlider(title: "For at least", value: $rewards.badHoldSeconds, range: 0.1 ... 3, step: 0.1, format: { String(format: "%.1f s", $0) })
                        }
                    }
                }
                .transition(.opacity.combined(with: .move(edge: .top)))
            }
        }
        .disabled(locked)
    }

    private var sourceDetail: String {
        switch rewards.source {
        case .game: "The game's data bar gives exact rewards and starts and ends episodes. Needs AgentTrainerEnv in the game (the AI skill sets it up)."
        case .judge: "The Judge watches and rewards good moments and punishes bad ones. Works in any game, with no changes to the game."
        case .both: "The game's rewards and episodes, plus the Judge's opinion of each moment on top."
        }
    }

    @ViewBuilder private var judgeStatus: some View {
        if let j = judge {
            HStack(spacing: 8) {
                Image(systemName: "checkmark.seal.fill").foregroundStyle(Theme.good)
                Text("Judge ready · trained \(j.trainedAt.formatted(.relative(presentation: .named)))\(j.score.map { " · \(Int(($0 * 100).rounded()))% check score" } ?? "")")
                    .font(Theme.font(12.5)).foregroundStyle(Theme.text2).lineLimit(1)
                Spacer()
                Button("Judge") { app.selectedModelID = entry.id; app.modelSection = .judge; app.tab = .models }.buttonStyle(.atQuiet)
            }
        } else {
            HStack(spacing: 8) {
                Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(Theme.warning)
                Text("No Judge yet: mark good and bad moments, then train it.").font(Theme.font(12.5)).foregroundStyle(Theme.text2)
                Spacer()
                Button("Set it up") { app.selectedModelID = entry.id; app.modelSection = .judge; app.tab = .models }.buttonStyle(.atSmallPrimary)
            }
        }
    }

    private var footer: String {
        rewards.source == .game ? "Changes apply the next time RL Training starts."
            : "A Judge can be fooled. If the AI starts doing something odd that the Judge likes, mark it bad in a recording and train the Judge again. Stay near start (Behaviour) also helps."
    }
}

/// Picks the reset key for Judge-only episodes.
struct ResetKeyMenu: View {
    @Binding var key: String?
    private let common = ["r", "return", "space", "escape", "backspace", "e", "f", "q", "f5"]

    var body: some View {
        Menu {
            Button("None") { key = nil }
            Divider()
            ForEach(common.filter { KeyCatalog.info($0) != nil }, id: \.self) { k in Button(label(k)) { key = k } }
            Menu("Letters") { ForEach(KeyCatalog.all.filter { $0.category == .letter }) { k in Button(k.label.uppercased()) { key = k.id } } }
            Menu("Numbers") { ForEach(KeyCatalog.all.filter { $0.category == .digit }) { k in Button(k.label) { key = k.id } } }
            Menu("Function keys") { ForEach(KeyCatalog.all.filter { $0.category == .function }) { k in Button(k.label.uppercased()) { key = k.id } } }
        } label: {
            Text(key.map(label) ?? "None").font(Theme.font(13, .medium))
        }
        .menuStyle(.button).buttonStyle(.atSmall).fixedSize()
    }

    private func label(_ id: String) -> String { KeyCatalog.info(id).map { $0.label.count == 1 ? $0.label.uppercased() : $0.label.capitalized } ?? id }
}
