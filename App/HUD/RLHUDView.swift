import ATCore
import SwiftUI

/// The HUD during RL Training: what's happening, the current episode, how rewards are going and the
/// best so far, above the keys and mouse the model is using (the same ones the Run HUD shows).
struct RLHUDView: View {
    @Bindable var model: HUDModel
    let right: Bool
    private var s: CGFloat { model.options.scale }

    var body: some View {
        let st = model.rl ?? RLHUDStats(status: "Starting", update: 0, episode: 0, rate: 0, episodeReward: 0, timeLeft: nil, average: nil,
                                     rewards: [], best: nil, bestEpisode: nil, bestCheckpoint: nil, note: nil, updating: false, active: false)
        VStack(alignment: right ? .trailing : .leading, spacing: 12 * s) {
            stats(st)
            if model.options.keyboard || model.options.mouse || (model.options.vision && !model.views.isEmpty) { inputs }
        }
        .animation(Theme.snappy, value: st.status)
    }

    /// The model's keys and mouse, exactly as in Run, in the RL colour.
    private var inputs: some View {
        HStack(alignment: .bottom, spacing: 16 * s) {
            if model.options.vision, !model.views.isEmpty { ViewThumbs(views: model.views, scale: s) }
            if model.options.keyboard {
                KeyboardHUD(seen: model.seen, pressed: model.snapshot.keys, unit: 22 * s, fill: Theme.ai, ink: .white,
                            anchor: right ? .bottomTrailing : .bottomLeading,
                            emptyText: "Keys appear as the model uses them")
            }
            if model.options.mouse {
                MouseHUD(velocity: model.snapshot.velocity, buttons: model.snapshot.buttons, scroll: model.snapshot.scroll, fill: Theme.ai, scale: s)
            }
        }
    }

    private func stats(_ st: RLHUDStats) -> some View {
        VStack(alignment: .leading, spacing: 10 * s) {
            HStack(spacing: 8 * s) {
                LiveDot(color: st.updating ? Theme.warning : Theme.ai, size: 7 * s, pulsing: st.active || st.updating)
                Text("RL TRAINING").font(Theme.font(12 * s, .bold)).tracking(0.8).foregroundStyle(Theme.ai)
                Text("update \(st.update) · episode \(st.episode)\(st.rate > 0 ? String(format: " · %.0f/s", st.rate) : "")")
                    .font(.system(size: 12 * s, design: .monospaced)).monospacedDigit().foregroundStyle(Theme.muted).lineLimit(1)
            }
            HStack(alignment: .firstTextBaseline, spacing: 22 * s) {
                metric("This episode", Self.signed(st.episodeReward), color: st.episodeReward >= 0 ? Theme.text : Theme.dangerText)
                metric("Time left", st.timeLeft.map { $0.durationText } ?? "–")
                metric("Average (20)", st.average.map(Self.signed) ?? "–")
            }
            if st.judgeOn { JudgeMeter(verdict: st.judge, scale: s).frame(width: 330 * s) }
            RewardSparkline(rewards: st.rewards, scale: s)
                .frame(width: 330 * s, height: 54 * s)
            HStack(spacing: 6 * s) {
                if let b = st.best {
                    Text("Best").foregroundStyle(Theme.muted)
                    Text(Self.signed(b)).foregroundStyle(Theme.live).fontWeight(.semibold)
                    if let e = st.bestEpisode { Text("· episode \(e)").foregroundStyle(Theme.muted) }
                } else {
                    Text("No episodes yet").foregroundStyle(Theme.muted)
                }
                Spacer(minLength: 12 * s)
                if let c = st.bestCheckpoint { Text("Best model · update \(c)").foregroundStyle(Theme.text2) }
            }
            .font(Theme.font(12 * s)).monospacedDigit()
            .frame(width: 330 * s)
            Text(st.note ?? st.status)
                .font(Theme.font(12 * s, st.note == nil ? .regular : .medium))
                .foregroundStyle(st.note == nil ? Theme.muted : Theme.warning)
                .lineLimit(1).frame(width: 330 * s, alignment: .leading)
        }
    }

    private func metric(_ label: String, _ value: String, color: Color = Theme.text) -> some View {
        VStack(alignment: .leading, spacing: 2 * s) {
            Text(label).font(Theme.font(11 * s)).foregroundStyle(Theme.muted)
            Text(value).font(Theme.font(21 * s, .semibold)).monospacedDigit().foregroundStyle(color)
                .contentTransition(.numericText())
        }
    }

    static func signed(_ v: Double) -> String {
        let a = abs(v)
        let body = a >= 100 ? String(format: "%.0f", a) : a >= 10 ? String(format: "%.1f", a) : String(format: "%.2f", a)
        return (v < 0 ? "−" : v > 0 ? "+" : "") + body
    }
}

/// Episode rewards (faint) and their running average (bold), best marked in green.
struct RewardSparkline: View {
    let rewards: [Double]
    var scale: CGFloat = 1

    var body: some View {
        Canvas { ctx, size in
            guard rewards.count > 1 else {
                ctx.draw(Text("The curve fills in as episodes finish").font(Theme.font(11 * scale)).foregroundStyle(Theme.faint),
                         at: CGPoint(x: size.width / 2, y: size.height / 2))
                return
            }
            let lo = rewards.min()!, hi = rewards.max()!
            let span = max(hi - lo, 1e-6)
            func p(_ i: Int, _ v: Double) -> CGPoint {
                CGPoint(x: size.width * CGFloat(i) / CGFloat(rewards.count - 1), y: size.height - 4 - (size.height - 8) * CGFloat((v - lo) / span))
            }
            if lo < 0, hi > 0 {
                let y = p(0, 0).y
                ctx.stroke(Path { $0.move(to: CGPoint(x: 0, y: y)); $0.addLine(to: CGPoint(x: size.width, y: y)) },
                           with: .color(Color.white.opacity(0.12)), style: StrokeStyle(lineWidth: 0.5, dash: [3, 3]))
            }
            var raw = Path()
            for (i, v) in rewards.enumerated() { i == 0 ? raw.move(to: p(i, v)) : raw.addLine(to: p(i, v)) }
            ctx.stroke(raw, with: .color(Color.white.opacity(0.22)), lineWidth: 1)
            var avg = Path(), acc: Double?
            for (i, v) in rewards.enumerated() {
                acc = acc.map { $0 * 0.85 + v * 0.15 } ?? v
                i == 0 ? avg.move(to: p(i, acc!)) : avg.addLine(to: p(i, acc!))
            }
            ctx.stroke(avg, with: .color(Theme.ai), style: StrokeStyle(lineWidth: 2 * scale, lineCap: .round, lineJoin: .round))
            if let best = rewards.indices.max(by: { rewards[$0] < rewards[$1] }) {
                let c = p(best, rewards[best])
                ctx.fill(Path(ellipseIn: CGRect(x: c.x - 3 * scale, y: c.y - 3 * scale, width: 6 * scale, height: 6 * scale)), with: .color(Theme.live))
            }
        }
    }
}

/// The Judge's verdict right now: a bar that leans green (good) or red (bad) from the middle.
struct JudgeMeter: View {
    let verdict: JudgeVerdict?
    var scale: CGFloat = 1

    var body: some View {
        let s = scale
        let v = CGFloat(verdict?.score ?? 0)
        let word = verdict.map { $0.good > max($0.bad, $0.neutral) ? "Good" : $0.bad > max($0.good, $0.neutral) ? "Bad" : "Neutral" } ?? "Watching…"
        let color = v > 0.05 ? Theme.good : v < -0.05 ? Theme.bad : Theme.muted
        HStack(spacing: 10 * s) {
            Image(systemName: "checkmark.seal.fill").font(.system(size: 12 * s)).foregroundStyle(color)
            Text("Judge").font(Theme.font(12 * s, .semibold)).foregroundStyle(Theme.text2)
            GeometryReader { g in
                let w = g.size.width, mid = w / 2
                ZStack(alignment: .leading) {
                    Capsule().fill(Color.white.opacity(0.08))
                    Rectangle().fill(color)
                        .frame(width: abs(v) * mid, height: g.size.height)
                        .offset(x: v >= 0 ? mid : mid - abs(v) * mid)
                    Rectangle().fill(Color.white.opacity(0.35)).frame(width: 1.5 * s).offset(x: mid - 0.75 * s)
                }
                .clipShape(Capsule())
            }
            .frame(height: 8 * s)
            Text(word).font(Theme.font(12 * s, .semibold)).foregroundStyle(color).frame(width: 64 * s, alignment: .trailing)
        }
        .animation(.easeOut(duration: 0.15), value: verdict?.score)
    }
}
