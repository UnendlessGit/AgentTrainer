import ATCore
import ATLanguage
import ATModel
import MLX
import SwiftUI
import UniformTypeIdentifiers

struct ModelsView: View {
    @Bindable var app: AppModel
    @State private var showingNew = false
    @State private var duplicating: ModelEntry?
    /// The model being dragged to a new place in the list.
    @State private var dragging: UUID?

    var body: some View {
        HStack(spacing: 0) {
            modelList.frame(width: 300).riseIn()
            Rectangle().fill(Theme.hairline).frame(width: 1)
            ZStack {
                if let e = app.models.entry(app.selectedModelID) {
                    ModelEditor(app: app, entry: e).id(e.id).transition(.identity)
                } else {
                    VStack(spacing: 12) {
                        Image(systemName: "brain").font(.system(size: 36, weight: .light)).foregroundStyle(Theme.faint)
                        Text("No model selected").font(Theme.font(17, .semibold))
                        Text("Create a model to train on your recordings.").font(Theme.font(13)).foregroundStyle(Theme.muted)
                        Button("New Model…") { showingNew = true }.buttonStyle(.atPrimary).padding(.top, 6)
                    }
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            // Plays once when the tab opens; picking another model swaps the editor without a fade.
            .riseIn(0.06)
        }
        .sheet(isPresented: $showingNew) { NewModelSheet(app: app) }
        .onAppear { if app.selectedModelID == nil { app.selectedModelID = app.models.models.first?.id } }
        .duplicateModelDialog(app: app, request: $duplicating)
        .alert(app.models.lastError ?? "", isPresented: Binding(get: { app.models.lastError != nil }, set: { if !$0 { app.models.lastError = nil } })) {
            Button("OK", role: .cancel) {}
        }
    }

    private var modelList: some View {
        VStack(spacing: 0) {
            ScrollView {
                LazyVStack(spacing: 2) {
                    ForEach(app.models.models) { m in
                        let on = app.selectedModelID == m.id
                        Button { withAnimation(Theme.snappy) { app.selectedModelID = m.id } } label: {
                            HStack(spacing: 10) {
                                VStack(alignment: .leading, spacing: 3) {
                                    Text(m.definition.name).font(Theme.font(14, .semibold)).lineLimit(1)
                                    HStack(spacing: 6) {
                                        if app.training.isActive && app.training.jobModelID == m.id { LiveDot(size: 5) }
                                        Text(subtitle(m)).font(Theme.font(12)).foregroundStyle(Theme.muted).lineLimit(1)
                                    }
                                }
                                Spacer(minLength: 4)
                                Text(String(format: "%.0fM", Double(m.definition.parameterCount) / 1e6)).font(Theme.font(12)).monospacedDigit().foregroundStyle(Theme.muted)
                            }
                            .padding(.horizontal, 14).padding(.vertical, 11)
                        }
                        .buttonStyle(RowButtonStyle(selected: on, radius: 12))
                        .contextMenu {
                            Button("Duplicate") { DuplicateModel.start(m, app: app, ask: $duplicating) }
                            Button("Show in Finder") { NSWorkspace.shared.activateFileViewerSelecting([m.url]) }
                            Divider()
                            Button("Move to Trash", role: .destructive) { app.models.trash(m) }
                        }
                        .onDrag {
                            dragging = m.id
                            return NSItemProvider(object: m.id.uuidString as NSString)
                        }
                        .onDrop(of: [.text], delegate: ModelRowDrop(target: m.id, dragging: $dragging, store: app.models))
                    }
                }
                .padding(10)
                // Dropping outside a row (or cancelling) ends the drag too.
                .onDrop(of: [.text], isTargeted: nil) { _ in dragging = nil; return true }
            }
            .scrollIndicators(.never)
            Rectangle().fill(Theme.hairline).frame(height: 1)
            Button { showingNew = true } label: { Label("New Model", systemImage: "plus").frame(maxWidth: .infinity) }
                .buttonStyle(.atPrimary)
                .padding(14)
        }
    }

    func subtitle(_ m: ModelEntry) -> String {
        if m.checkpoints.contains("best"), let st = ModelPackage.checkpointState(m.url, name: "best") { return "\(m.definition.trainedSteps) steps · best \(st.step)" }
        if m.definition.isTrained { return "\(m.definition.trainedSteps) steps trained" }
        if let s = m.definition.startFrom { return "Starts from \(s.name) · not trained" }
        return m.definition.initialization == .blank ? "Not trained" : "Pretrained · not trained"
    }
}

// MARK: New model

struct NewModelSheet: View {
    let app: AppModel
    @Environment(\.dismiss) private var dismiss
    @State private var name = "My Agent"
    @State private var preset = ModelDefinition.Preset.gameP2P150

    var body: some View {
        VStack(alignment: .leading, spacing: 18) {
            Text("New model").displayStyle(30)
            TextField("Name", text: $name).textFieldStyle(DarkFieldStyle())
            ScrollView {
                VStack(spacing: 8) {
                    ForEach(ModelDefinition.Preset.allCases) { p in
                        let on = preset == p
                        Button { withAnimation(Theme.snappy) { preset = p } } label: {
                            HStack(alignment: .top, spacing: 12) {
                                ZStack {
                                    Circle().strokeBorder(on ? Theme.text : Theme.faint, lineWidth: on ? 5 : 1.5).frame(width: 18, height: 18)
                                }
                                .padding(.top, 2)
                                VStack(alignment: .leading, spacing: 3) {
                                    Text(p.title).font(Theme.font(14, .semibold))
                                    Text(p.subtitle).font(Theme.font(12.5)).foregroundStyle(Theme.muted).fixedSize(horizontal: false, vertical: true).multilineTextAlignment(.leading)
                                }
                                Spacer(minLength: 0)
                            }
                            .padding(14)
                        }
                        .buttonStyle(RowButtonStyle(selected: on, radius: 12))
                    }
                }
            }
            .frame(maxHeight: 420)
            HStack {
                Spacer()
                Button("Cancel") { dismiss() }.buttonStyle(.atSecondary).keyboardShortcut(.cancelAction)
                Button("Create") {
                    if let e = app.models.create(ModelDefinition.make(preset, name: name)) { app.selectedModelID = e.id }
                    dismiss()
                }
                .buttonStyle(.atPrimary)
                .keyboardShortcut(.defaultAction)
                .disabled(name.trimmingCharacters(in: .whitespaces).isEmpty)
            }
        }
        .padding(28)
        .frame(width: 540)
        .background(Theme.surface)
        .preferredColorScheme(.dark)
    }
}

// MARK: Editor

enum ModelSection: String, CaseIterable { case general = "General", data = "Data", network = "Network", visionLanguage = "Vision & language", actions = "Actions", training = "Behaviour Training", rl = "RL Training", exams = "Exams" }

struct ModelEditor: View {
    let app: AppModel
    let entry: ModelEntry
    @State private var def: ModelDefinition
    @State private var bench: String?
    @State private var benchmarking = false
    @State private var confirmReset = false
    @State private var duplicating: ModelEntry?

    init(app: AppModel, entry: ModelEntry) {
        self.app = app
        self.entry = entry
        _def = State(initialValue: entry.definition)
    }

    private var locked: Bool { def.architectureLocked }
    private var shapeLocked: Bool { locked || def.initialization != .blank }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            header.padding(.horizontal, 40).padding(.top, 28)
            Segmented(options: ModelSection.allCases.map { ($0, $0.rawValue) }, selection: Bindable(app).modelSection)
                .padding(.horizontal, 40).padding(.top, 22).padding(.bottom, 4)
            ScrollView {
                Group {
                    switch app.modelSection {
                    case .general: general
                    case .data: TrainingDataSection(app: app, folders: $def.dataFolders, validationFraction: def.training.validationFraction)
                    case .network: network
                    case .visionLanguage: visionLanguage
                    case .actions: actionsSection
                    case .training: TrainingPanels(training: $def.training, pastActions: def.architecture.resolvedPastActions, usesPlans: def.architecture.usesPlans)
                    case .rl: RLTrainingSection(app: app, entry: entry, def: $def)
                    case .exams: ExamsSection(app: app, entry: app.models.entry(entry.id) ?? entry)
                    }
                }
                .id(app.modelSection)
                .transition(.opacity.combined(with: .offset(y: 8)))
                .padding(.horizontal, 40).padding(.top, 18).padding(.bottom, 40)
            }
            .scrollIndicators(.never)
            .animation(Theme.spring, value: app.modelSection)
        }
        .onChange(of: def) { _, d in app.models.saveEdits(d) }
        .confirmationDialog("Reset \(def.name)'s brain?", isPresented: $confirmReset) {
            Button("Reset Brain", role: .destructive) { resetBrain() }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text("Everything it learned (\(def.trainedSteps) steps, \(entry.checkpoints.count) checkpoint\(entry.checkpoints.count == 1 ? "" : "s")) goes to the Trash, and every setting becomes editable again. Its settings and training folders stay.")
        }
        .duplicateModelDialog(app: app, request: $duplicating)
    }

    private var header: some View {
        HStack(alignment: .bottom, spacing: 16) {
            VStack(alignment: .leading, spacing: 10) {
                Text(def.name.isEmpty ? "Untitled" : def.name).displayStyle(42).lineLimit(1)
                HStack(spacing: 14) {
                    Text(String(format: "%.0fM parameters", Double(def.parameterCount) / 1e6))
                    Text(def.isTrained ? "\(def.trainedSteps) steps trained" : "Not trained yet")
                    if let st = ModelPackage.checkpointState(entry.url, name: "best") { Pill(text: "Best · step \(st.step)") }
                }
                .font(Theme.font(13)).foregroundStyle(Theme.muted)
            }
            Spacer()
            Button { confirmReset = true } label: { Label("Reset Brain", systemImage: "arrow.counterclockwise") }
                .buttonStyle(.atSmall)
                .disabled(!canReset)
                .help(resetHelp)
            Button("Duplicate") { DuplicateModel.start(entry, app: app, ask: $duplicating) }.buttonStyle(.atSmall)
            Button { app.selectedModelID = entry.id; app.tab = .training } label: { Label("Train", systemImage: "play.fill") }.buttonStyle(.atSmallPrimary)
        }
    }

    // MARK: Reset Brain

    private var busy: Bool {
        (app.training.isActive && app.training.jobModelID == entry.id) || (app.runner.isRunning && app.runner.selectedModelID == entry.id)
    }
    private var canReset: Bool { !busy && (def.architectureLocked || def.isTrained || !entry.checkpoints.isEmpty) }
    private var resetHelp: String {
        if busy { return "Stop training or running this model first." }
        return canReset ? "Forget what the model learned so every setting can be changed again." : "Nothing learned yet."
    }

    private func resetBrain() {
        guard !busy, let d = app.models.resetBrain(entry) else { return }
        withAnimation(Theme.spring) { def = d }
        if let e = app.models.entry(entry.id) { app.training.loadHistory(for: e) }
    }

    // MARK: General

    private var general: some View {
        VStack(alignment: .leading, spacing: 18) {
            if locked {
                HStack(spacing: 10) {
                    Image(systemName: "lock.fill")
                    Text("Network, vision, memory and actions are fixed once training starts. Reset Brain to change them (a duplicate keeps the brain, so it stays fixed too).")
                }
                .font(Theme.font(13)).foregroundStyle(Theme.warning)
                .padding(.horizontal, 16).padding(.vertical, 12)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(Theme.warning.opacity(0.1), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
            }
            HStack(alignment: .top, spacing: 18) {
                Panel {
                    VStack(alignment: .leading, spacing: 12) {
                        Text("Starting point").font(Theme.font(14, .semibold))
                        ForEach(ModelInitialization.allCases, id: \.self) { i in
                            let on = def.initialization == i && def.startFrom == nil
                            Button {
                                withAnimation(Theme.snappy) { def.initialization = i; def.startFrom = nil; applyInitialization(i) }
                            } label: {
                                HStack(alignment: .top, spacing: 12) {
                                    Circle().strokeBorder(on ? Theme.text : Theme.faint, lineWidth: on ? 5 : 1.5).frame(width: 16, height: 16).padding(.top, 2)
                                    VStack(alignment: .leading, spacing: 2) {
                                        Text(title(i)).font(Theme.font(14, .semibold))
                                        Text(detail(i)).font(Theme.font(12)).foregroundStyle(Theme.muted).fixedSize(horizontal: false, vertical: true)
                                    }
                                    Spacer(minLength: 0)
                                }
                                .padding(12)
                            }
                            .buttonStyle(RowButtonStyle(selected: on, radius: 12))
                            .disabled(locked)
                        }
                        StartingModelPicker(def: $def, models: app.models.models, locked: locked)
                        if def.initialization != .blank { PretrainedStatus(app: app, initialization: def.initialization).padding(.top, 4) }
                    }
                }
                Panel {
                    VStack(alignment: .leading, spacing: 12) {
                        Text("About").font(Theme.font(14, .semibold))
                        VStack(alignment: .leading, spacing: 6) {
                            Text("Name").font(Theme.font(12)).foregroundStyle(Theme.muted)
                            TextField("Name", text: $def.name).textFieldStyle(DarkFieldStyle())
                        }
                        VStack(alignment: .leading, spacing: 6) {
                            Text("Notes").font(Theme.font(12)).foregroundStyle(Theme.muted)
                            TextField("What is this model for?", text: $def.notes, axis: .vertical).textFieldStyle(DarkFieldStyle()).lineLimit(3 ... 6)
                        }
                        HStack(spacing: 28) {
                            BigStat(value: String(format: "%.0f", Double(def.parameterCount) / 1e6), unit: "M", caption: "parameters", size: 30)
                            BigStat(value: "\(entry.checkpoints.count)", caption: "checkpoints", size: 30)
                        }
                        .padding(.top, 6)
                    }
                }
            }
        }
    }

    func title(_ i: ModelInitialization) -> String {
        switch i { case .blank: "Blank"; case .p2p150M: "Pixel2Play 150M"; case .p2p300M: "Pixel2Play 300M" }
    }

    func detail(_ i: ModelInitialization) -> String {
        switch i {
        case .blank: "Vision stem from Pixel2Play, the rest learned from your recordings."
        case .p2p150M: "Pretrained on 8,300 h of gameplay. 183M parameters."
        case .p2p300M: "Pretrained, twice as deep. 309M parameters, slower to train."
        }
    }

    // MARK: Network

    private var network: some View {
        VStack(alignment: .leading, spacing: 18) {
            VStack(alignment: .leading, spacing: 12) {
                SectionLabel("Size")
                HStack(spacing: 10) {
                    ForEach(Array(sizes.enumerated()), id: \.offset) { _, s in
                        let on = def.architecture.width == s.arch.width && def.architecture.layers == s.arch.layers
                        Button { withAnimation(Theme.snappy) { applySize(s.arch) } } label: {
                            VStack(alignment: .leading, spacing: 8) {
                                Text(s.size).displayStyle(28)
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(s.name).font(Theme.font(13, .semibold))
                                    Text("\(s.arch.width) × \(s.arch.layers)").font(Theme.font(12)).foregroundStyle(Theme.muted)
                                }
                            }
                            .padding(16)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .background(on ? Theme.raised : Theme.surface, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                            .overlay(RoundedRectangle(cornerRadius: 14, style: .continuous).strokeBorder(on ? Theme.text : Theme.hairline, lineWidth: on ? 1.5 : 1))
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .disabled(shapeLocked)
                        .opacity(shapeLocked && !on ? 0.45 : 1)
                    }
                }
                if def.initialization != .blank {
                    Text("Pretrained models keep Pixel2Play's shape (\(def.initialization == .p2p300M ? 20 : 10) layers × 1024).").font(Theme.font(12)).foregroundStyle(Theme.muted)
                }
            }
            Rows(title: "Shape") {
                Row(title: "Transformer layers") { NumberStepper(value: $def.architecture.layers, range: 2 ... 32) }
                Row(title: "Width") {
                    Picker("", selection: $def.architecture.width) { ForEach([128, 192, 256, 384, 512, 768, 1024, 1536, 2048], id: \.self) { Text("\($0)").tag($0) } }
                        .labelsHidden().fixedSize()
                        .onChange(of: def.architecture.width) { _, w in def.architecture.heads = w / 64; def.architecture.kvHeads = w / 64; def.architecture.decoderHeads = max(1, w / 128) }
                }
                Row(title: "Action decoder layers") { NumberStepper(value: $def.architecture.decoderLayers, range: 1 ... 6) }
                LabeledSlider(title: "Dropout", value: $def.architecture.dropout, range: 0 ... 0.3, step: 0.01)
            }
            .disabled(shapeLocked)
            Rows(title: "Past actions", footer: pastActionsFooter) {
                Row(title: "What it sees of its earlier actions") {
                    Segmented(options: PastActions.allCases.map { ($0, $0.label) }, selection: pastActionsBinding, compact: true)
                }
            }
            .disabled(locked)
            Rows(title: "Memory", footer: "\(def.architecture.contextSteps) timesteps · \(def.architecture.contextSteps * def.architecture.tokensPerStep(slots: def.actions.slotCount)) tokens in memory. Each decision only processes the new frame.") {
                Row(title: "Act rate", detail: "Actions sent per second\(def.architecture.usesPlans ? " (the model looks \(def.architecture.lookRate)× a second, see Actions › Hands)" : "").") {
                    Picker("", selection: $def.architecture.stepRateHz) {
                        ForEach([5, 6, 10, 12, 15, 20, 24, 30, 40, 45, 48, 60], id: \.self) { Text("\($0) / s").tag($0) }
                    }
                    .labelsHidden().fixedSize()
                }
                LabeledSlider(title: "Memory", value: $def.architecture.memorySeconds, range: 5 ... 30, step: 1, format: { "\(Int($0)) s" })
            }
            .disabled(locked)
            Rows(title: "Speed on this Mac", footer: "One real-time step with a full memory window, random weights, bf16.") {
                Row(title: bench ?? "Not measured yet") {
                    Button(benchmarking ? "Measuring…" : "Run benchmark") { Task { await benchmark() } }.buttonStyle(.atSmall).disabled(benchmarking)
                }
            }
        }
    }

    /// Eyes: Pixel2Play's stem (trained with the model) or a frozen pretrained encoder.
    @ViewBuilder private var eyesRow: some View {
        let a = def.architecture
        let hub = LanguageModels.visionEncoders[a.resolvedEncoder]
        let missing = hub.map { !app.hub.state($0).done } ?? false
        Row(title: "Eyes", detail: a.usesViT
            ? "\(a.resolvedEncoder.label), pretrained. Its image tokens: the whole picture, or 4 or 16 regions with the whole picture added.\(missing ? " Not downloaded yet: Settings › Downloads." : "")"
            : "Pixel2Play's EfficientNet stem, trained along with the model.") {
            Picker("", selection: Binding(get: { a.resolvedEncoder }, set: { k in
                def.architecture.encoder = k == .p2pStem ? nil : k
                if !k.frameSizes.contains(def.architecture.frameSize) { def.architecture.frameSize = k.frameSizes.contains(224) ? 224 : k.frameSizes[0] }
                if k.isViT, def.architecture.imageTokenCount == 9 { def.architecture.imageTokens = 4 }
            })) {
                ForEach(VisionEncoderKind.allCases, id: \.self) { Text($0.label).tag($0) }
            }
            .labelsHidden().fixedSize()
            .disabled(shapeLocked)
        }
        if missing, let hub {
            HStack {
                Spacer()
                Button("Download \(hub.approximateBytes.bytesText)") { app.hub.start(hub) }.buttonStyle(.atSmallPrimary)
            }
        }
        if a.usesViT {
            Row(title: "Eyes training", detail: a.finetunesEyes
                ? "Fine-tuned: the eyes learn too, slowly, from the frames themselves. Slower to train and uses more memory; may notice game-specific details frozen eyes miss."
                : "Frozen: each recording is encoded once into the training cache, so training is fast. The eyes never change.") {
                Segmented(options: EyesTraining.allCases.map { ($0, $0.label) },
                          selection: Binding(get: { a.eyesTraining ?? .frozen }, set: { def.architecture.eyesTraining = $0 == .frozen ? nil : $0 }), compact: true)
                    .disabled(shapeLocked)
            }
            if a.finetunesEyes {
                LabeledSlider(title: "Eyes learning rate", value: Binding(get: { a.eyesLearningRateScale ?? 0.1 }, set: { def.architecture.eyesLearningRateScale = $0 }),
                              range: 0.01 ... 1, step: 0.01, format: { String(format: "%.2f× the rest", $0) })
                    .disabled(locked)
            }
        }
    }

    private var imageTokensBinding: Binding<Int> {
        Binding(get: { def.architecture.imageTokenCount }, set: { def.architecture.imageTokens = $0 == 1 ? nil : $0 })
    }

    // MARK: Hands

    private var handsPanel: some View {
        let a = def.architecture
        let languageExtras = a.screenText || a.literalTyping
        return Rows(title: "Hands", footer: a.usesPlans
            ? "Every time it looks, the model plans the next \(String(format: "%.2f", Double(a.planSteps) / Double(a.stepRateHz))) s (\(a.planSteps) actions at \(a.stepRateHz) a second): held or not for each key and button, and smooth mouse movement. Run plays the plan and makes a new one at every look. RL Training learns with Good moves for plans (PPO needs Classic hands)."
            : "Pixel2Play's way: one action per act step, each key, button and mouse step chosen in turn (mouse in steps of a fixed size).") {
            Row(title: "How actions are chosen", detail: languageExtras ? "Plans don't read on-screen text or type yet (Vision & language)." : nil) {
                Segmented(options: Hands.allCases.map { ($0, $0.label) },
                          selection: Binding(get: { a.resolvedHands }, set: { def.architecture.hands = $0 }), compact: true)
                    .disabled(locked || languageExtras)
            }
            if a.usesPlans {
                Row(title: "Look rate", detail: "Frames the model looks at per second. Fewer looks leave more time for each one; actions still go out at the act rate.") {
                    Picker("", selection: Binding(get: { a.lookRate }, set: { def.architecture.lookRateHz = $0 })) {
                        ForEach(PolicyArchitecture.lookRates(act: a.stepRateHz).filter { $0 >= 2 || $0 == a.lookRate }, id: \.self) { Text("\($0) / s").tag($0) }
                    }
                    .labelsHidden().fixedSize()
                    .disabled(locked)
                }
                LabeledSlider(title: "Plan length", value: Binding(get: { a.planSeconds ?? 0.25 }, set: { def.architecture.planSeconds = $0 }),
                              range: 0.1 ... 1, step: 0.05, format: { String(format: "%.2f s", $0) })
                    .disabled(locked)
                if def.actions.movesMouse {
                    Row(title: "Mouse path", detail: (a.mouseHead ?? .smooth) == .flow
                        ? "Flow: draws a path from everything it learned you might do (8 small steps from noise), so two different moves stay two moves instead of averaging into one. Best for aiming and camera games (Test Arena Aim: about 3× the hits of Smooth); a little slower."
                        : "Smooth: one best guess of the path. Fast and steady; where you might go either left or right, it averages. For aiming and camera games, Flow did about 3× better in the Test Arena.") {
                        Segmented(options: MouseHead.allCases.map { ($0, $0.label) },
                                  selection: Binding(get: { a.mouseHead ?? .smooth }, set: { def.architecture.mouseHead = $0 == .smooth ? nil : $0 }), compact: true)
                            .disabled(locked)
                    }
                }
                VStack(alignment: .leading, spacing: 4) {
                    LabeledSlider(title: "Labeller", value: Binding(get: { a.labelDelaySeconds ?? 0 }, set: { def.architecture.labelDelaySeconds = $0 == 0 ? nil : $0 }),
                                  range: 0 ... 0.5, step: 0.05, format: { $0 == 0 ? "off" : String(format: "sees %.2f s ahead", $0) })
                        .disabled(locked)
                    Text(a.isLabeller
                         ? "This model doesn't play: it learns what was pressed from a moment of what followed, so it can guess the inputs of videos that have none (Library › Import Videos, then Guess Inputs). Train it on recordings of the same game; past actions stay off."
                         : "Off: a normal model. On, the model becomes a labeller for imported videos instead of a player.")
                        .font(Theme.font(12)).foregroundStyle(Theme.muted).fixedSize(horizontal: false, vertical: true)
                }
                .onChange(of: a.isLabeller) { _, on in if on { def.architecture.pastActions = .off } }
            }
        }
    }

    private var pastActionsBinding: Binding<PastActions> {
        Binding(get: { def.architecture.resolvedPastActions }, set: { def.architecture.pastActions = $0 })
    }

    private var pastActionsFooter: String {
        let s = def.actions.slotCount
        if def.architecture.usesPlans {
            return def.architecture.resolvedPastActions == .off
                ? "The model never sees what it did and decides from what it sees and remembers seeing."
                : "Plans: one token per look saying what was pressed and how the mouse moved since the last look (Classic and Summary are the same here)."
        }
        switch def.architecture.resolvedPastActions {
        case .classic: return "Pixel2Play's way: every earlier step's \(s) action slots are tokens in its memory. Most detail, but models trained on little data tend to copy their previous actions instead of looking."
        case .summary: return "One token per earlier step (its action slots added together): the model still knows what it was doing, with \(s - 1) fewer tokens per step, so it trains and runs faster."
        case .off: return "The model never sees its earlier actions and decides from what it sees and remembers seeing. The surest cure for copying itself; the fastest. Behaviour Training's action-history dropout doesn't apply."
        }
    }

    private var sizes: [(size: String, name: String, arch: PolicyArchitecture)] {
        [("5M", "Tiny", .tiny5M), ("10M", "Small", .small10M), ("22M", "Medium", .medium22M), ("60M", "Compact", .compact60M), ("183M", "P2P 150M", .p2p150M)]
    }

    func applySize(_ a: PolicyArchitecture) {
        def.architecture.width = a.width; def.architecture.layers = a.layers; def.architecture.heads = a.heads; def.architecture.kvHeads = a.kvHeads
        def.architecture.decoderLayers = a.decoderLayers; def.architecture.decoderHeads = a.decoderHeads
    }

    // MARK: Vision & language

    private var visionLanguage: some View {
        VStack(alignment: .leading, spacing: 18) {
        HStack(alignment: .top, spacing: 18) {
            Rows(title: "Vision", footer: def.architecture.resolvedAspect == .wide
                 ? "Frames keep a 16:9 widescreen shape, so nothing is squashed and the model sees more across. The same GPU resize is used for training and running."
                 : "Frames are squashed to a square like Pixel2Play; the same GPU resize is used for training and running.") {
                eyesRow
                Row(title: "Picture shape", detail: def.architecture.resolvedAspect == .wide
                    ? "Widescreen: the game's real shape. Costs about \(Int((Double(def.architecture.frameHeight) / Double(def.architecture.frameWidth) * 100).rounded()))% of a square picture's pixels at the same width."
                    : "Square: the whole screen squashed to a square, as Pixel2Play does.") {
                    Segmented(options: FrameAspect.allCases.map { ($0, $0.label) },
                              selection: Binding(get: { def.architecture.resolvedAspect }, set: { def.architecture.frameAspect = $0 == .square ? nil : $0 }), compact: true)
                        .disabled(shapeLocked)
                }
                Row(title: "Input size") {
                    Picker("", selection: $def.architecture.frameSize) {
                        ForEach(def.architecture.resolvedEncoder.frameSizes, id: \.self) { w in
                            Text("\(w) × \(def.architecture.frameHeight(width: w))").tag(w)
                        }
                    }
                    .labelsHidden().fixedSize()
                    .disabled(shapeLocked)
                }
                Row(title: "Image detail", detail: def.architecture.usesResampler
                    ? "\(def.architecture.imageTokenCount) tokens per frame, so the model sees where things are."
                    : "Pixel2Play's single token per frame (the features flattened through one layer).") {
                    Picker("", selection: imageTokensBinding) {
                        Text("1 token").tag(1); Text("4 tokens").tag(4)
                        if !def.architecture.usesViT { Text("9 tokens").tag(9) }
                        Text("16 tokens").tag(16)
                    }
                    .labelsHidden().fixedSize()
                    .disabled(shapeLocked)
                }
                if def.architecture.usesResampler && !def.architecture.usesViT {
                    Row(title: "Made by", detail: def.architecture.resolvedImageTokenizer == .patches
                        ? "Patches: the picture's features cut into a grid of regions, each flattened through one shared layer. Learns quickly from little data."
                        : "Attention: learned queries pick what to look at anywhere in the picture. More flexible, slower to learn.") {
                        Segmented(options: ImageTokenizerKind.allCases.map { ($0, $0.label) },
                                  selection: Binding(get: { def.architecture.resolvedImageTokenizer }, set: { def.architecture.imageTokenizer = $0 }), compact: true)
                            .disabled(shapeLocked)
                    }
                }
                Toggle("Grayscale", isOn: $def.architecture.grayscale).toggleStyle(.oled).disabled(locked)
            }
            Rows(title: "Language", footer: "Instructions and on-screen text are embedded on device with EmbeddingGemma. Typing lets the model copy characters from an instruction like “type hello”.") {
                Toggle("Follow instructions", isOn: $def.usesInstructions.animation(Theme.spring)).toggleStyle(.oled)
                if def.usesInstructions {
                    LabeledSlider(title: "Instruction dropout", value: $def.training.instructionDropout, range: 0 ... 0.6, step: 0.05, format: { "\(Int($0 * 100))%" })
                }
                Toggle("Read on-screen text", isOn: $def.architecture.screenText.animation(Theme.spring)).toggleStyle(.oled).disabled(locked || def.architecture.usesPlans)
                if def.architecture.screenText {
                    Row(title: "Text items per frame") { NumberStepper(value: $def.architecture.screenTextItems, range: 2 ... 16) }.disabled(locked)
                }
                Toggle("Type text from instructions", isOn: $def.architecture.literalTyping).toggleStyle(.oled).disabled(locked || def.architecture.usesPlans)
            }
        }
        // Extra windows stay editable after training (new ones start switched off).
        CameraViewsPanel(views: $def.architecture.views, frameSize: def.architecture.frameWidth, frameHeight: def.architecture.frameHeight, trained: def.isTrained)
        }
    }

    // MARK: Actions

    private var actionsSection: some View {
        VStack(alignment: .leading, spacing: 18) {
            handsPanel
            Panel {
                KeyVocabularyPicker(keys: $def.actions.keys).disabled(locked)
            }
            HStack(alignment: .top, spacing: 18) {
                Panel {
                    PointerVocabularyPicker(events: $def.actions.pointerEvents).disabled(locked)
                }
                Rows(title: "Mouse", footer: def.actions.movesMouse
                     ? "The Run tab can still block any action without retraining."
                     : "The model never moves the mouse: it learns no mouse movement from your recordings and sends none when it runs. Buttons and scrolling are separate.") {
                    Toggle(isOn: $def.actions.movesMouse) {
                        Row(title: "Move the mouse", detail: "Off for games played with the keyboard only.")
                    }
                    .toggleStyle(.oled)
                    if def.actions.movesMouse {
                        Row(title: "Movement") {
                            Segmented(options: [(MouseMode.relative, "Relative"), (MouseMode.absolute, "Pointer")], selection: $def.actions.mouseMode, compact: true)
                        }
                        .disabled(locked)
                    }
                    if def.actions.movesMouse && def.actions.mouseMode == .absolute {
                        Row(title: "Pointer grid", detail: "\(def.actions.absoluteColumns) × \(def.actions.absoluteRows)") {
                            NumberStepper(value: $def.actions.absoluteColumns, range: 32 ... 256, step: 16)
                                .onChange(of: def.actions.absoluteColumns) { _, c in def.actions.absoluteRows = c * 9 / 16 }
                        }
                        .disabled(locked)
                    }
                    if def.actions.movesMouse && !def.architecture.usesPlans {
                        Row(title: "Sampling") {
                            Segmented(options: [(MouseSampling.truncatedNormal, "Smooth"), (MouseSampling.center, "Bin center")], selection: $def.actions.mouseSampling, compact: true)
                        }
                    }
                    Row(title: "Simultaneous keys") { NumberStepper(value: $def.actions.keySlots, range: 1 ... 8) }.disabled(shapeLocked)
                }
            }
        }
    }

    func applyInitialization(_ i: ModelInitialization) {
        // Pixel2Play's weights expect its own eyes and a square picture
        if i != .blank { def.architecture.encoder = nil; def.architecture.frameAspect = nil; def.architecture.eyesTraining = nil }
        switch i {
        case .p2p150M: def.architecture.layers = 10; def.architecture.width = 1024; def.architecture.heads = 16; def.architecture.kvHeads = 16
            def.architecture.decoderLayers = 3; def.architecture.decoderHeads = 8; def.architecture.frameSize = 192; def.actions.keySlots = 4
        case .p2p300M: def.architecture.layers = 20; def.architecture.width = 1024; def.architecture.heads = 16; def.architecture.kvHeads = 16
            def.architecture.decoderLayers = 3; def.architecture.decoderHeads = 8; def.architecture.frameSize = 192; def.actions.keySlots = 4
        case .blank: break
        }
    }

    func benchmark() async {
        benchmarking = true
        defer { benchmarking = false }
        let arch = def.architecture, actions = def.actions
        let ms: Double = await Task.detached(priority: .userInitiated) {
            let model = PolicyModel(architecture: arch, actions: actions)
            model.train(false)
            model.convert(to: .bfloat16)
            let stepper = PolicyStepper(model: model)
            let frames = PolicyModel.randomFrames(2, for: arch)
            for i in 0 ..< arch.contextSteps + 5 { _ = stepper.step(frame: frames[i % 2], text: nil) }
            let t0 = Date()
            for i in 0 ..< 60 { _ = stepper.step(frame: frames[i % 2], text: nil) }
            let r = Date().timeIntervalSince(t0) / 60 * 1000
            MLX.GPU.clearCache()
            return r
        }.value
        // the model runs once per look (plans) or per act step (classic)
        let rate = arch.lookRate, what = arch.usesPlans ? "look" : "decision"
        let budget = 1000 / Double(rate)
        withAnimation(Theme.spring) {
            bench = String(format: "%.1f ms per %@ · up to %.0f per second %@", ms, what, 1000 / ms, ms < budget * 0.8 ? "✓" : "· too slow for \(rate) a second")
        }
    }
}

/// − value + stepper.
struct NumberStepper: View {
    @Binding var value: Int
    let range: ClosedRange<Int>
    var step = 1
    @Environment(\.isEnabled) private var enabled
    var body: some View {
        HStack(spacing: 10) {
            Button { withAnimation(Theme.snappy) { value = max(range.lowerBound, value - step) } } label: { Image(systemName: "minus").font(.system(size: 11, weight: .bold)).frame(width: 28, height: 28) }
                .buttonStyle(ATButtonStyle(kind: .secondary, height: 28)).disabled(value <= range.lowerBound)
            Text("\(value)").font(Theme.font(14, .semibold)).monospacedDigit().frame(minWidth: 30).contentTransition(.numericText())
            Button { withAnimation(Theme.snappy) { value = min(range.upperBound, value + step) } } label: { Image(systemName: "plus").font(.system(size: 11, weight: .bold)).frame(width: 28, height: 28) }
                .buttonStyle(ATButtonStyle(kind: .secondary, height: 28)).disabled(value >= range.upperBound)
        }
        .opacity(enabled ? 1 : 0.5)
    }
}

struct PretrainedStatus: View {
    let app: AppModel
    let initialization: ModelInitialization
    var body: some View {
        if let item = app.downloads.item(for: initialization) {
            HStack(spacing: 10) {
                switch item.state {
                case .done:
                    Image(systemName: "checkmark.circle.fill").foregroundStyle(Theme.live)
                    Text("Weights downloaded").font(Theme.font(13)).foregroundStyle(Theme.live)
                case .downloading:
                    ProgressView(value: item.fraction).tint(Theme.text).frame(width: 140)
                    Text("\(item.received.bytesText) of \(item.expectedBytes.bytesText)").font(Theme.font(12)).monospacedDigit().foregroundStyle(Theme.muted)
                    Button("Pause") { app.downloads.pause(item.id) }.buttonStyle(.atSmall)
                case .paused, .notStarted, .failed:
                    if case .failed(let m) = item.state { Text(m).font(Theme.font(12)).foregroundStyle(Theme.warning) }
                    Button("Download \(item.expectedBytes.bytesText)") { app.downloads.start(item.id) }.buttonStyle(.atSmallPrimary)
                    Text("MIT · elefantai/open-p2p").font(Theme.font(12)).foregroundStyle(Theme.muted)
                }
            }
        }
    }
}

struct KeyVocabularyPicker: View {
    @Binding var keys: [String]
    @Environment(\.isEnabled) private var enabled
    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                VStack(alignment: .leading, spacing: 3) {
                    Text("Keys the model can press").font(Theme.font(14, .semibold))
                    Text("\(keys.count) selected · keys outside this set are never learned or pressed").font(Theme.font(12)).foregroundStyle(Theme.muted).contentTransition(.numericText())
                }
                Spacer()
                Button("Pixel2Play set") { withAnimation(Theme.snappy) { keys = KeyCatalog.p2pKeys } }.buttonStyle(.atSmall)
                Button("Game set") { withAnimation(Theme.snappy) { keys = KeyCatalog.p2pKeys + KeyCatalog.gameExtras } }.buttonStyle(.atSmall)
                Button("Full keyboard") { withAnimation(Theme.snappy) { keys = KeyCatalog.p2pKeys + KeyCatalog.fullKeyboard.filter { !KeyCatalog.p2pKeys.contains($0) } } }.buttonStyle(.atSmall)
            }
            let unit: CGFloat = 40
            ZStack(alignment: .topLeading) {
                ForEach(KeyCatalog.all) { k in
                    let on = keys.contains(k.id)
                    Button {
                        withAnimation(Theme.snappy) { if on { keys.removeAll { $0 == k.id } } else { keys.append(k.id) } }
                    } label: {
                        Text(k.label.count > 3 ? String(k.label.prefix(5)) : k.label.uppercased())
                            .font(Theme.font(k.label.count > 3 ? 9.5 : 12, .semibold))
                            .frame(width: k.width * unit - 5, height: unit - 5)
                            .background(RoundedRectangle(cornerRadius: 7, style: .continuous).fill(on ? Theme.text : Theme.raised))
                            .foregroundStyle(on ? Color.black : Theme.text2)
                            .scaleEffect(on ? 1 : 0.96)
                    }
                    .buttonStyle(.plain)
                    .offset(x: k.x * unit, y: k.y * unit)
                }
            }
            .frame(width: 16.5 * unit, height: 6.6 * unit, alignment: .topLeading)
            .opacity(enabled ? 1 : 0.55)
        }
    }
}

struct PointerVocabularyPicker: View {
    @Binding var events: [PointerEvent]
    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Buttons and scrolling").font(Theme.font(14, .semibold))
            FlowChips(items: PointerEvent.allCases.map { ($0, $0.label) }, isOn: { events.contains($0) }) { e in
                withAnimation(Theme.snappy) {
                    if events.contains(e) { events.removeAll { $0 == e } } else { events.append(e); events = PointerEvent.allCases.filter(events.contains) }
                }
            }
        }
    }
}

/// Wrapping toggle chips.
struct FlowChips<T: Hashable>: View {
    let items: [(T, String)]
    let isOn: (T) -> Bool
    let toggle: (T) -> Void
    var body: some View {
        LazyVGrid(columns: [GridItem(.adaptive(minimum: 120), spacing: 6, alignment: .leading)], alignment: .leading, spacing: 6) {
            ForEach(items, id: \.0) { item, label in
                let on = isOn(item)
                Button { toggle(item) } label: {
                    Text(label).font(Theme.font(12.5, on ? .semibold : .regular)).lineLimit(1)
                        .foregroundStyle(on ? Color.black : Theme.text2)
                        .padding(.horizontal, 12).frame(height: 30)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(on ? Theme.text : Theme.raised, in: RoundedRectangle(cornerRadius: 8, style: .continuous))
                }
                .buttonStyle(.plain)
            }
        }
    }
}

/// Training hyperparameters, grouped.
struct TrainingPanels: View {
    @Binding var training: TrainingHyperparameters
    var pastActions = PastActions.classic
    /// Plan models get the "later plan steps" weight.
    var usesPlans = false
    var body: some View {
        VStack(alignment: .leading, spacing: 18) {
            HStack(alignment: .top, spacing: 18) {
                Rows(title: "Schedule") {
                    Row(title: "Learning rate") {
                        TextField("", value: $training.learningRate, format: .number.notation(.scientific)).textFieldStyle(.plain)
                            .font(Theme.font(14)).multilineTextAlignment(.trailing).frame(width: 90)
                    }
                    Row(title: "Schedule") { Segmented(options: [(LRSchedule.cosine, "Cosine"), (LRSchedule.constant, "Constant")], selection: $training.schedule, compact: true) }
                    Row(title: "Warmup steps") { NumberStepper(value: $training.warmupSteps, range: 0 ... 5000, step: 50) }
                    Row(title: "Total steps") { NumberStepper(value: $training.totalSteps, range: 100 ... 500_000, step: 500) }
                    Row(title: "Clips per step") {
                        Picker("", selection: $training.batchSize) { Text("Automatic").tag(0); ForEach([1, 2, 4, 8], id: \.self) { Text("\($0)").tag($0) } }.labelsHidden().fixedSize()
                    }
                    Row(title: "Gradient accumulation") { NumberStepper(value: $training.gradientAccumulation, range: 1 ... 16) }
                }
                VStack(alignment: .leading, spacing: 18) {
                    Rows(title: "Validation", footer: (training.saveBest || training.earlyStopping) && training.validationFraction == 0 ? "Both need held-out recordings above 0%." : "The best model is saved as “Best” and used by Run unless you pick another checkpoint.") {
                        LabeledSlider(title: "Held-out recordings", value: $training.validationFraction, range: 0 ... 0.4, step: 0.05, format: { "\(Int($0 * 100))%" })
                        Row(title: "Validate every") { NumberStepper(value: $training.validateEverySteps, range: 50 ... 10000, step: 50) }
                        Toggle("Keep the best model", isOn: $training.saveBest).toggleStyle(.oled)
                        Toggle("Early stopping", isOn: $training.earlyStopping.animation(Theme.spring)).toggleStyle(.oled)
                        if training.earlyStopping {
                            Row(title: "Stop after", detail: "\(training.earlyStoppingPatience * training.validateEverySteps) steps without improvement") {
                                NumberStepper(value: $training.earlyStoppingPatience, range: 1 ... 50)
                            }
                        }
                    }
                    Rows(title: "Checkpoints") {
                        LabeledSlider(title: "Save every", value: $training.checkpointEveryMinutes, range: 2 ... 60, step: 1, format: { "\(Int($0)) min" })
                    }
                }
            }
            HStack(alignment: .top, spacing: 18) {
                Rows(title: "Regularisation", footer: pastActions == .off
                     ? "Action-history dropout doesn't apply: this model never sees its past actions (Network › Past actions)."
                     : "History dropout hides past actions so the model acts on what it sees instead of copying itself. Raise it if the model repeats actions in Run.") {
                    LabeledSlider(title: "Action-history dropout", value: $training.historyDropout, range: 0 ... 0.9, step: 0.05, format: { "\(Int($0 * 100))%" })
                        .disabled(pastActions == .off)
                        .opacity(pastActions == .off ? 0.45 : 1)
                    Row(title: "Weight decay") {
                        TextField("", value: $training.weightDecay, format: .number.notation(.scientific)).textFieldStyle(.plain)
                            .font(Theme.font(14)).multilineTextAlignment(.trailing).frame(width: 90)
                    }
                    LabeledSlider(title: "Gradient clip", value: $training.gradientClip, range: 0 ... 5, step: 0.25)
                    Toggle("bf16 mixed precision", isOn: $training.bf16).toggleStyle(.oled)
                }
                Panel {
                    VStack(alignment: .leading, spacing: 12) {
                        Text("Augmentations").font(Theme.font(14, .semibold))
                        Text("The same for every frame of a clip, as in Pixel2Play.").font(Theme.font(12)).foregroundStyle(Theme.muted)
                        FlowChips(items: Augmentation.allCases.map { ($0, $0.label) }, isOn: { training.augmentations.contains($0) }) { a in
                            withAnimation(Theme.snappy) {
                                if training.augmentations.contains(a) { training.augmentations.removeAll { $0 == a } } else { training.augmentations.append(a) }
                            }
                        }
                        LabeledSlider(title: "Strength", value: $training.augmentationStrength, range: 0 ... 2, step: 0.1)
                    }
                }
            }
            HStack(alignment: .top, spacing: 18) {
                Rows(title: "Learning focus", footer: "Where training puts its effort. Each is off at its far end; held-out scores and exams still count every step the same way.") {
                    focusSlider("Key changes count", detail: "Steps where a key or button goes down or up count this many times as much. They are rare next to holds, so a model can look good by only copying holds.",
                                value: $training.changeWeight, range: 1 ... 5, step: 0.25, format: { $0 == 1 ? "off" : String(format: "%.2g×", $0) })
                    focusSlider("Repeats fade", detail: "Each step that repeats exactly the action before it counts this share of the one before (down to 5%), so long holds don't drown everything else.",
                                value: $training.repeatDecay, range: 0.3 ... 1, step: 0.05, format: { $0 == 1 ? "off" : "\(Int(($0 * 100).rounded()))%" })
                    focusSlider("Skip idle stretches over", detail: "Leaves out of training what follows the first half second of a stretch with no input at all that lasts longer than this (menus, waiting, away).",
                                value: $training.idleSeconds, range: 0 ... 30, step: 1, format: { $0 == 0 ? "off" : "\(Int($0)) s" })
                    if usesPlans {
                        focusSlider("Later plan steps count", detail: "A plan reaches past the next look, but only its first steps are played before the model looks again. Lower puts the learning where the actions are.",
                                    value: $training.planLaterWeight, range: 0.1 ... 1, step: 0.05, format: { $0 >= 1 ? "all the same" : String(format: "%.2g×", $0) })
                    }
                    focusSlider("Corrections count", detail: "Correction recordings (your fixes while the AI ran, and Test Arena corrections) are trained this many times per pass. They're short and aimed exactly at the model's mistakes.",
                                value: Binding(get: { Double(training.correctionRepeats) }, set: { training.correctionRepeats = Int($0) }),
                                range: 1 ... 5, step: 1, format: { $0 == 1 ? "off" : "\(Int($0))×" })
                }
                Rows(title: "Extra goal", footer: "Trained alongside the main goal and dropped when the model runs, so it costs nothing in Run.") {
                    focusSlider("Predict what was just done", detail: pastActions == .off
                                ? "From the frames, also guess the action taken a moment ago. Teaches the model to see what its inputs do to the game."
                                : "From the frames, also guess the action taken a moment ago, on steps where it's hidden (action-history dropout). Teaches the model to see what its inputs do.",
                                value: $training.inverseDynamicsWeight, range: 0 ... 1, step: 0.05, format: { $0 == 0 ? "off" : String(format: "%.2f", $0) })
                }
            }
        }
    }

    private func focusSlider(_ title: String, detail: String, value: Binding<Double>, range: ClosedRange<Double>, step: Double, format: @escaping (Double) -> String) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            LabeledSlider(title: title, value: value, range: range, step: step, format: format)
            Text(detail).font(Theme.font(12)).foregroundStyle(Theme.muted).fixedSize(horizontal: false, vertical: true)
        }
    }
}

/// Kept for compatibility with older call sites.
struct TrainingSettingsSection: View {
    @Binding var training: TrainingHyperparameters
    var body: some View { TrainingPanels(training: $training) }
}

/// Duplicate: an exact copy of a model under a new name. When it has older autosaved checkpoints,
/// asks whether to bring those too (the brain, history and settings always come along).
@MainActor
enum DuplicateModel {
    static func start(_ e: ModelEntry, app: AppModel, ask: Binding<ModelEntry?>) {
        if app.models.extraAutosaves(e).isEmpty { run(e, all: false, app: app) } else { ask.wrappedValue = e }
    }

    static func run(_ e: ModelEntry, all: Bool, app: AppModel) {
        Task { if let copy = await app.models.duplicate(e, allCheckpoints: all) { app.selectedModelID = copy.id } }
    }
}

extension View {
    func duplicateModelDialog(app: AppModel, request: Binding<ModelEntry?>) -> some View {
        let extra = request.wrappedValue.map { app.models.extraAutosaves($0).count } ?? 0
        return confirmationDialog("Duplicate \(request.wrappedValue?.definition.name ?? "model")?",
                                  isPresented: Binding(get: { request.wrappedValue != nil }, set: { if !$0 { request.wrappedValue = nil } }),
                                  titleVisibility: .visible, presenting: request.wrappedValue) { e in
            Button("Duplicate") { DuplicateModel.run(e, all: false, app: app) }
            Button("Duplicate with All \(extra) Autosaves") { DuplicateModel.run(e, all: true, app: app) }
            Button("Cancel", role: .cancel) {}
        } message: { _ in
            Text("The copy is the same model under a new name: same brain, training history, RL progress and settings, and training continues from the same point. Also copy the \(extra) older autosaved checkpoint\(extra == 1 ? "" : "s"), to go back to an earlier step later?")
        }
    }
}

/// Drag to reorder: the dragged model moves into a row's place as it passes over it.
struct ModelRowDrop: DropDelegate {
    let target: UUID
    @Binding var dragging: UUID?
    let store: ModelStore

    func dropEntered(info: DropInfo) {
        guard let d = dragging, d != target else { return }
        withAnimation(Theme.snappy) { store.move(d, to: target) }
    }

    func dropUpdated(info: DropInfo) -> DropProposal? { DropProposal(operation: .move) }

    func performDrop(info: DropInfo) -> Bool {
        dragging = nil
        return true
    }
}
