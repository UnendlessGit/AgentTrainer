import ATCore
import SwiftUI

/// Models › RL Training: how this model learns from a game's rewards, every setting explained.
/// Changes apply the next time RL Training starts.
struct RLTrainingSection: View {
    let app: AppModel
    let entry: ModelEntry
    @Binding var def: ModelDefinition

    /// A model that hasn't learned anything yet gets bolder defaults (no recordings to stay close to).
    private var isNew: Bool { !def.isTrained && def.initialization == .blank }
    private var defaults: RLHyperparameters { isNew ? .forNewModel : RLHyperparameters() }
    private var hp: RLHyperparameters { def.reinforcement?.hyperparameters ?? defaults }
    /// Progress as the engine last wrote it (the editor's copy can be older).
    private var progress: ReinforcementSettings? { app.models.entry(entry.id)?.definition.reinforcement ?? def.reinforcement }
    private var training: Bool { app.reinforce.isActive && app.reinforce.modelID == entry.id }

    var body: some View {
        VStack(alignment: .leading, spacing: 18) {
            overview
            methodPanel
            HStack(alignment: .top, spacing: 18) {
                VStack(alignment: .leading, spacing: 18) {
                    Rows(title: "Each update", footer: "The model plays whole episodes, then pauses the game to learn from them. Updates happen between episodes, never in the middle of one.") {
                        Row(title: "Decisions per update", detail: "How much play is collected before the model learns from it. More is steadier but reacts more slowly. At 30 decisions a second, 2k is about a minute.") {
                            Segmented(options: [(512, "512"), (1024, "1k"), (2048, "2k"), (4096, "4k")], selection: bind(\.stepsPerUpdate), compact: true)
                        }
                        Row(title: "Learning speed", detail: "How big a step the model takes each time it learns. Fast learns sooner but can unlearn good habits; Careful is safest for a model trained on recordings.") {
                            VStack(alignment: .trailing, spacing: 6) {
                                Segmented(options: [(0, "Careful"), (1, "Normal"), (2, "Fast")], selection: speedBinding, compact: true)
                                TextField("", value: bind(\.learningRate), format: .number.notation(.scientific)).textFieldStyle(.plain)
                                    .font(Theme.font(12)).foregroundStyle(Theme.muted).multilineTextAlignment(.trailing).frame(width: 90)
                            }
                        }
                        Row(title: "Passes per update", detail: "How many times each batch of play is studied. More squeezes out more learning but can overshoot.") {
                            NumberStepper(value: bind(\.epochs), range: 1 ... 10)
                        }
                        Row(title: "Save a checkpoint every", detail: "\(hp.saveEveryUpdates) update\(hp.saveEveryUpdates == 1 ? "" : "s"). The best update is always kept as “RL best”.") {
                            NumberStepper(value: bind(\.saveEveryUpdates), range: 1 ... 50)
                        }
                    }
                    Rows(title: "Rewards") {
                        slider("Reward horizon", detail: "How far ahead the model plans. A reward this many seconds away counts half as much as one right now. Raise it when rewards come long after the actions that earned them.",
                               value: bind(\.rewardHalfLifeSeconds), range: 1 ... 30, step: 0.5, format: { String(format: "%.1f s", $0) })
                        slider("Credit horizon", detail: "How long the model goes by what really happened, rather than its own guess of what's to come, when working out which actions earned a reward. Longer is more honest but noisier; around a second suits most games.",
                               value: creditBinding, range: 0.1 ... 5, step: 0.1, format: { String(format: "%.1f s", $0) })
                    }
                }
                VStack(alignment: .leading, spacing: 18) {
                    Rows(title: "Behaviour") {
                        slider("Exploration", detail: "Keeps the model trying different things. Raise it if it gets stuck doing the same thing; lower it once it plays well." + (goodMoves ? " (PPO only.)" : ""),
                               value: bind(\.entropyCoefficient), range: 0 ... 0.03, step: 0.001, format: { String(format: "%.3f", $0) })
                            .disabled(goodMoves)
                        slider("Stay near start", detail: isNew ? "Keeps the model close to where it started. Off suits a new model: there is nothing learned to keep yet." : "Keeps the model close to what it learned from recordings, so chasing rewards doesn't make it forget how to play.",
                               value: bind(\.stayCloseCoefficient), range: 0 ... 0.2, step: 0.01, format: { $0 == 0 ? "off" : String(format: "%.2f", $0) })
                        slider("Change limit", detail: "The most a single update may change how likely any action is. Smaller is safer and slower." + (goodMoves ? " (PPO only.)" : ""),
                               value: bind(\.clip), range: 0.05 ... 0.4, step: 0.01, format: { "\(Int(($0 * 100).rounded()))%" })
                            .disabled(goodMoves)
                    }
                    Rows(title: "Advanced") {
                        Row(title: "Reward-guess warm-up", detail: "Updates at the start where only the part that predicts rewards learns, so the first real updates aren't led by random guesses.") {
                            NumberStepper(value: bind(\.valueWarmupUpdates), range: 0 ... 10)
                        }
                        slider("Reward-guess weight", detail: "How much predicting rewards counts next to choosing actions.",
                               value: bind(\.valueCoefficient), range: 0.1 ... 1, step: 0.05, format: { String(format: "%.2f", $0) })
                        slider("Safety stop", detail: "Ends an update early if the model is changing too much at once. A safety net only; the change limit does the everyday work.",
                               value: bind(\.targetKL), range: 0.02 ... 0.5, step: 0.01, format: { String(format: "%.2f", $0) })
                        slider("Gradient clip", detail: "Caps how hard a single unlucky batch can push the model.",
                               value: bind(\.gradientClip), range: 0.25 ... 5, step: 0.25, format: { String(format: "%.2f", $0) })
                        Row(title: "Clips per step", detail: "Stretches of play learned from together. More is smoother and uses more memory.") {
                            NumberStepper(value: bind(\.minibatchClips), range: 1 ... 16)
                        }
                        Row(title: "Clip length", detail: (hp.clipLength == 0 ? "Decisions learned from per clip: the model's memory length (\(def.architecture.contextSteps))." : "Decisions learned from per clip. 0 uses the model's memory length.") + " Each also gets the full memory before it, as when it played.") {
                            NumberStepper(value: bind(\.clipLength), range: 0 ... 512, step: 8)
                        }
                    }
                }
            }
        }
    }

    private var goodMoves: Bool { def.rlMethod == .goodMoves }

    // MARK: Method

    private var methodPanel: some View {
        Rows(title: "Method", footer: goodMoves
             ? "Every update learns from all recent play, not just the newest episodes: the reward-guessing part scores each decision, the ones that did better than expected become “good”, and the model learns to tell good moves from bad. When it plays (here and in Run) it asks for good moves. Uses failures too, so it needs less play than PPO. It sharpens what the model already sometimes does, so start from a model trained on your recordings: it can't discover a move it never makes."
             : "PPO learns from the newest episodes only, nudging the model toward what earned more reward than expected, a little at a time. The standard choice; needs more play, but can find moves the model never made.") {
            Row(title: "How it learns from rewards") {
                Segmented(options: RLMethod.allCases.map { ($0, $0.label) },
                          selection: Binding(get: { def.rlMethod }, set: { m in var h = hp; h.method = m; set(h) }), compact: true)
                    .disabled(def.architecture.usesPlans)
                    .help(def.architecture.usesPlans ? "Plan models learn with Good moves (PPO needs Classic hands)" : "")
            }
            if goodMoves {
                slider("Good share", detail: "How many decisions count as good: the best ones by how much better than expected they did. Fewer is pickier.",
                       value: bind(\.goodShare), range: 0.1 ... 0.6, step: 0.05, format: { "\(Int(($0 * 100).rounded()))%" })
                slider("Learn without the label", detail: "Share of play studied without saying good or bad. The reward guess learns from these, and the model still plays sensibly when not asked.",
                       value: bind(\.labelDropout), range: 0.1 ... 0.6, step: 0.05, format: { "\(Int(($0 * 100).rounded()))%" })
                slider("Play remembered", detail: "How much of the most recent play (all RL sessions of this model) every update learns from. More reuses more of the past; each update takes longer.",
                       value: bind(\.episodeMemoryMinutes), range: 5 ... 120, step: 5, format: { "\(Int($0)) min" })
            }
        }
    }

    // MARK: Overview

    private var overview: some View {
        Panel {
            VStack(alignment: .leading, spacing: 16) {
                HStack(alignment: .top, spacing: 16) {
                    VStack(alignment: .leading, spacing: 6) {
                        HStack(spacing: 8) {
                            Text("RL Training").font(Theme.font(16, .semibold))
                            if training { Pill(text: "Training now", color: Theme.ai) }
                        }
                        Text("The model plays a game that shows AgentTrainer's data bar and learns from the rewards the game gives it. \(isNew ? "This model hasn't learned anything yet, so it starts from bolder settings." : "It keeps what it learned from recordings and improves from there.") Changes apply the next time RL Training starts.")
                            .font(Theme.font(13)).foregroundStyle(Theme.muted).fixedSize(horizontal: false, vertical: true)
                    }
                    Spacer(minLength: 8)
                    VStack(alignment: .trailing, spacing: 8) {
                        Button("Open RL Training") {
                            app.selectedModelID = entry.id
                            app.trainingMode = .rl
                            app.tab = .training
                        }
                        .buttonStyle(.atSmallPrimary)
                        Button("Reset to defaults") { withAnimation(Theme.snappy) { set(defaults) } }
                            .buttonStyle(.atSmall)
                            .disabled(hp == defaults)
                    }
                }
                HStack(alignment: .top, spacing: 32) {
                    BigStat(value: "\(progress?.updates ?? 0)", caption: "Updates", size: 28)
                    BigStat(value: "\(progress?.episodes ?? 0)", caption: "Episodes played", size: 28)
                    BigStat(value: progress?.bestReward.map(RLHUDView.signed) ?? "–",
                            caption: progress?.bestUpdate.map { "Best reward · update \($0)" } ?? "Best reward", size: 28,
                            color: progress?.bestReward == nil ? Theme.text : Theme.live)
                    BigStat(value: "\(progress?.inputNames.filter { !$0.isEmpty }.count ?? 0)", caption: "Game inputs seen", size: 28)
                }
                if let names = progress?.inputNames.filter({ !$0.isEmpty }), !names.isEmpty {
                    Text(names.prefix(24).joined(separator: " · ") + (names.count > 24 ? " · +\(names.count - 24) more" : ""))
                        .font(.system(size: 11.5, design: .monospaced)).foregroundStyle(Theme.text2)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
        }
    }

    // MARK: Bindings

    private func slider(_ title: String, detail: String, value: Binding<Double>, range: ClosedRange<Double>, step: Double, format: @escaping (Double) -> String) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            LabeledSlider(title: title, value: value, range: range, step: step, format: format)
            Text(detail).font(Theme.font(12)).foregroundStyle(Theme.muted).fixedSize(horizontal: false, vertical: true)
        }
    }

    private func set(_ h: RLHyperparameters) {
        var r = def.reinforcement ?? ReinforcementSettings()
        r.hyperparameters = h
        def.reinforcement = r
    }

    private func bind<T>(_ key: WritableKeyPath<RLHyperparameters, T>) -> Binding<T> {
        Binding(get: { hp[keyPath: key] }, set: { v in var h = hp; h[keyPath: key] = v; set(h) })
    }

    /// The credit horizon in seconds (a λ set before the horizon existed shows as its horizon).
    private var creditBinding: Binding<Double> {
        let rate = Double(def.architecture.stepRateHz)
        return Binding(get: {
            hp.creditHalfLifeSeconds ?? (hp.gaeLambda < 1 ? log(0.5) / log(max(hp.gaeLambda, 1e-6)) / rate : 5)
        }, set: { v in var h = hp; h.creditHalfLifeSeconds = v; set(h) })
    }

    /// Careful / Normal / Fast; ten times higher for a new model.
    private var speeds: [Double] { [3e-6, 1e-5, 3e-5].map { $0 * (isNew ? 10 : 1) } }

    private var speedBinding: Binding<Int> {
        Binding(get: {
            speeds.indices.min { abs(log10(speeds[$0]) - log10(max(hp.learningRate, 1e-9))) < abs(log10(speeds[$1]) - log10(max(hp.learningRate, 1e-9))) } ?? 1
        }, set: { i in var h = hp; h.learningRate = speeds[i]; set(h) })
    }
}
