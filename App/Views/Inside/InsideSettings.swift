import ATCore
import SwiftUI

/// Run tab › Inside the model: what the model is thinking, shown in the Run HUD.
struct InsideSettingsRows: View {
    let app: AppModel
    @Binding var options: InsideOptions
    let model: ModelEntry?
    let running: Bool
    let costMs: Double

    var body: some View {
        Rows(title: "Inside the model", footer: footer) {
            Toggle(isOn: $options.enabled.animation(Theme.spring)) {
                Row(title: "Show what it's thinking", detail: "In the HUD, next to what the model sees: where it looks, what it's about to do, what it remembers.")
            }
            if options.enabled {
                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Text("Heatmap").font(Theme.font(14))
                        Spacer()
                        Segmented(options: [(InsightHeatmapMode.decision, "Decision"), (.perAction, "Per action"), (.encoding, "Encoding"), (.off, "Off")],
                                  selection: $options.heatmap, compact: true)
                            .fixedSize()
                    }
                    Text(heatmapDetail).font(Theme.font(12)).foregroundStyle(Theme.muted).fixedSize(horizontal: false, vertical: true)
                }
                if options.heatmap != .off {
                    LabeledSlider(title: "Heatmap strength", value: $options.heatOpacity, range: 0.2 ... 1, step: 0.05, format: { "\(Int($0 * 100))%" })
                }
                Toggle(isOn: $options.intents) {
                    Row(title: "About to do", detail: "Its likely keys and clicks with their odds, where it means to move the mouse (the glow shows how unsure), and how confident it is.")
                }
                Toggle(isOn: $options.memory) {
                    Row(title: "Memory", detail: "Which moments of the last seconds this decision draws on, and a snapshot of the one it leans on most.")
                }
                Toggle(isOn: $options.mindMap) {
                    Row(title: "Mind map", detail: "Its sense of what kind of situation it's in: a dot moving over clouds of situations from its training recordings.")
                }
                if options.mindMap, let m = model { mindMapRow(m) }
                Row(title: "Updates", detail: "How often the inside view refreshes. Faster costs more GPU time.") {
                    Segmented(options: InsideOptions.Rate.allCases.map { ($0, $0.label) }, selection: $options.rate, compact: true).fixedSize()
                }
            }
        }
        .toggleStyle(.oled)
    }

    private var heatmapDetail: String {
        switch options.heatmap {
        case .decision: "Glows where the picture pushed it toward what it just did. The most telling view. Each update re-runs the decision backwards: a few ms on small models, about 30 ms on Pixel2Play-size ones (use Calm there)."
        case .perAction: "A colour per likely action, e.g. red where it's pushed to press D, blue for A. Each update refreshes one action's map in turn, so it costs the same as Decision."
        case .encoding: "Glows where its eye picks things up, whatever it decides. Costs almost nothing."
        case .off: "No heatmap: just what it sees."
        }
    }

    private var footer: String {
        var s = "The grid is \(model.map { "\($0.definition.architecture.frameSize / 16)×\($0.definition.architecture.frameSize / 16)" } ?? "12×12") cells, so it shows regions, not outlines. Heatmaps are a guide to what matters to the model, not proof."
        if running, options.enabled, costMs > 0 {
            s = String(format: "Now: %.1f ms per update%@. ", costMs, costMs > 20 ? " (enough to delay that decision a little: try Calm or Encoding)" : "") + s
        }
        return s
    }

    @ViewBuilder private func mindMapRow(_ m: ModelEntry) -> some View {
        let mm = app.mindMaps
        let map = mm.map(for: m)
        VStack(alignment: .leading, spacing: 8) {
            if mm.building == m.id {
                HStack(spacing: 10) {
                    ProgressView(value: mm.progress).tint(Theme.ai)
                    Button("Stop") { mm.cancel() }.buttonStyle(.atSmall)
                }
                Text(mm.status).font(Theme.font(12)).foregroundStyle(Theme.muted).lineLimit(1)
            } else {
                HStack(spacing: 10) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(map == nil ? "No mind map for \(m.definition.name) yet" : mm.isStale(m) ? "Out of date: the model trained since" : "Mind map ready")
                            .font(Theme.font(13, .medium)).foregroundStyle(map == nil || mm.isStale(m) ? Theme.warning : Theme.text)
                        Text(map.map { "\($0.states) moments from \($0.recordings) recording\($0.recordings == 1 ? "" : "s") · \($0.builtAt.formatted(.relative(presentation: .named)))" }
                             ?? "Made from its training recordings in about a minute.")
                            .font(Theme.font(12)).foregroundStyle(Theme.muted).lineLimit(2)
                    }
                    Spacer(minLength: 8)
                    Button(map == nil ? "Build" : "Rebuild") { mm.build(m) }
                        .buttonStyle(map == nil || mm.isStale(m) ? .atSmallPrimary : .atSmall)
                        .disabled(mm.building != nil)
                }
            }
            if let e = mm.errorMessage { Text(e).font(Theme.font(12)).foregroundStyle(Theme.warning).fixedSize(horizontal: false, vertical: true) }
        }
    }
}
