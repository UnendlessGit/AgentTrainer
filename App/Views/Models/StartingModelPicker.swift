import ATCore
import SwiftUI

/// Models › Overview › Starting point › Another model: a new model starts from the brain of one you
/// already trained (whatever matches is copied in when training starts, keys matched by name), then
/// learns from its own recordings.
struct StartingModelPicker: View {
    @Binding var def: ModelDefinition
    let models: [ModelEntry]
    let locked: Bool

    private var candidates: [ModelEntry] { models.filter { $0.id != def.id && !$0.checkpoints.isEmpty } }
    private var on: Bool { def.startFrom != nil }
    private var source: ModelEntry? { def.startFrom.flatMap { s in models.first { $0.id == s.modelID } } }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Button {
                guard let first = candidates.first else { return }
                withAnimation(Theme.snappy) {
                    def.initialization = .blank
                    def.startFrom = StartingModel(modelID: first.id, name: first.definition.name)
                }
            } label: {
                HStack(alignment: .top, spacing: 12) {
                    Circle().strokeBorder(on ? Theme.text : Theme.faint, lineWidth: on ? 5 : 1.5).frame(width: 16, height: 16).padding(.top, 2)
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Another model").font(Theme.font(14, .semibold))
                        Text(candidates.isEmpty ? "Start from the brain of a model you trained. None has a checkpoint yet."
                             : "Start from the brain of a model you trained, then learn from this model's recordings. Handy for a game like one you already have a model for.")
                            .font(Theme.font(12)).foregroundStyle(Theme.muted).fixedSize(horizontal: false, vertical: true)
                    }
                    Spacer(minLength: 0)
                }
                .padding(12)
            }
            .buttonStyle(RowButtonStyle(selected: on, radius: 12))
            .disabled(locked || candidates.isEmpty)

            if let s = def.startFrom {
                VStack(alignment: .leading, spacing: 8) {
                    HStack(spacing: 10) {
                        Menu {
                            ForEach(candidates) { m in
                                Button(m.definition.name) { def.startFrom = StartingModel(modelID: m.id, name: m.definition.name) }
                            }
                        } label: { Text(source?.definition.name ?? "\(s.name) (gone)") }
                            .fixedSize()
                        if let src = source {
                            Menu {
                                Button("The one it runs with") { def.startFrom?.checkpoint = nil }
                                Divider()
                                ForEach(src.checkpoints.reversed(), id: \.self) { c in Button(c) { def.startFrom?.checkpoint = c } }
                            } label: { Text(s.checkpoint ?? "Its active checkpoint") }
                                .fixedSize()
                        }
                    }
                    .disabled(locked)
                    if let src = source {
                        let diff = differences(src.definition)
                        Text(diff.isEmpty
                             ? "Same shape: the whole brain carries over. Keys both models use keep what they learned; new keys start fresh."
                             : "Different \(diff.joined(separator: ", ")): only the parts that match carry over.")
                            .font(Theme.font(12)).foregroundStyle(diff.isEmpty ? Theme.muted : Theme.warning)
                            .fixedSize(horizontal: false, vertical: true)
                        if !diff.isEmpty && !locked {
                            Button("Use its shape") { withAnimation(Theme.snappy) { def.architecture = src.definition.architecture } }
                                .buttonStyle(.atSmall)
                                .help("Copies its size, eyes, image detail, hands and memory into this model, so its whole brain carries over")
                        }
                    }
                }
                .padding(.leading, 40)
            }
        }
    }

    /// What differs in a way that changes the weights' shapes.
    private func differences(_ o: ModelDefinition) -> [String] {
        let a = def.architecture, b = o.architecture
        var d: [String] = []
        if a.width != b.width || a.layers != b.layers || a.heads != b.heads || a.kvHeads != b.kvHeads
            || a.decoderLayers != b.decoderLayers || a.decoderHeads != b.decoderHeads || a.thinkingTokens != b.thinkingTokens { d.append("size") }
        if a.resolvedEncoder != b.resolvedEncoder || a.frameWidth != b.frameWidth || a.frameHeight != b.frameHeight { d.append("eyes or picture size") }
        if a.imageTokenCount != b.imageTokenCount || a.resolvedImageTokenizer != b.resolvedImageTokenizer { d.append("image detail") }
        if a.resolvedHands != b.resolvedHands || (a.usesPlans && a.planSteps != b.planSteps) { d.append("hands") }
        if a.resolvedPastActions != b.resolvedPastActions { d.append("past actions") }
        return d
    }
}
