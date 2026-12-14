import ATCore
import SwiftUI

/// Models › Vision & language › Extra windows: numbered windows the model watches besides the main
/// one (the main window gets its keyboard and mouse). Each view watches the window that has its
/// number (given with a right-click in the window picker). Stays editable after training.
struct CameraViewsPanel: View {
    @Binding var views: ViewsConfig?
    /// Main picture width and height.
    let frameSize: Int
    var frameHeight: Int? = nil
    let trained: Bool

    private var height: Int { frameHeight ?? frameSize }

    private var config: ViewsConfig { views ?? ViewsConfig() }

    var body: some View {
        Rows(title: "Extra windows", footer: footer) {
            HStack(spacing: 12) {
                WindowNumberBadge(label: "MAIN", isMain: true, size: 22)
                Row(title: "Main window", detail: "The window the AI controls, chosen in Record, Run and RL Training. The RL data bar goes here.")
            }
            if !config.extras.isEmpty {
                Row(title: "How the model sees them") {
                    Segmented(options: [(ViewsConfig.Mode.tokens, "Separately"), (ViewsConfig.Mode.tiled, "Tiled")], selection: binding(\.mode), compact: true)
                }
                .help("Separately: each camera is its own input at its own resolution (best detail). Tiled: cameras are drawn as small tiles along the bottom of the main picture (no extra cost, but they cover part of it).")
            }
            ForEach(Array(config.extras.enumerated()), id: \.element.id) { i, v in
                HStack(spacing: 12) {
                    Menu {
                        ForEach(1 ... ViewsConfig.maxExtras, id: \.self) { n in
                            let taken = config.extras.contains { $0.number == n && $0.id != v.id }
                            Button("Extra window \(n)\(taken ? " (used by another view)" : "")") { setNumber(i, n) }.disabled(taken)
                        }
                    } label: {
                        WindowNumberBadge(label: "\(v.number)", size: 26)
                    }
                    .menuStyle(.button).buttonStyle(.plain).fixedSize()
                    .help("This view watches extra window \(v.number): the window you give number \(v.number) with a right-click in Record, Run or RL Training")
                    TextField("Name", text: nameBinding(i)).textFieldStyle(.plain).font(Theme.font(14))
                        .frame(maxWidth: 220, alignment: .leading)
                    Spacer(minLength: 8)
                    Picker("", selection: sizeBinding(i)) {
                        ForEach(sizes, id: \.self) { Text("\($0) × \($0)").tag($0) }
                    }
                    .labelsHidden().fixedSize()
                    .help("Resolution the model sees this camera at")
                    Button { remove(i) } label: { Image(systemName: "minus.circle") }.buttonStyle(.atQuiet).help("Remove this view")
                }
            }
            if config.extras.count < ViewsConfig.maxExtras {
                Button { add() } label: { Label(config.extras.isEmpty ? "Watch an extra window" : "Add another", systemImage: "plus") }
                    .buttonStyle(.atSmall)
            }
        }
    }

    private var sizes: [Int] { config.mode == .tiled ? ViewsConfig.sizes.filter { $0 <= height / 2 } : ViewsConfig.sizes }

    private var footer: String {
        if config.extras.isEmpty {
            return "Let the AI watch other windows too, e.g. Roblox clients whose cameras follow your car from behind and the sides. Give windows numbers with a right-click in Record, Run or RL Training; each view here watches the window with its number. Up to \(ViewsConfig.maxExtras); they can sit behind other windows but must stay open."
        }
        var s: String
        if config.mode == .tokens {
            s = "Each view watches the window with its number. Each adds about 2–3 ms per decision; a new one starts switched off and fades in as the model learns to use it."
        } else {
            let used = config.extras.reduce(0) { $0 + min($1.size, frameSize) }
            s = used > frameSize ? "These tiles don't all fit along the bottom of the \(frameSize)-pixel picture: the last ones are left out. Use smaller tiles." : "Tiles go along the bottom right of the main picture, covering that part of it."
        }
        if trained { s += " This model is already trained: after changing views, train it a little more (recordings or RL) so it adjusts." }
        return s
    }

    private func update(_ f: (inout ViewsConfig) -> Void) {
        var c = config
        f(&c)
        withAnimation(Theme.snappy) { views = c.extras.isEmpty ? nil : c }
    }

    private func binding<T>(_ key: WritableKeyPath<ViewsConfig, T>) -> Binding<T> {
        Binding(get: { config[keyPath: key] }, set: { v in
            update { c in
                c[keyPath: key] = v
                // tiles must fit: shrink oversized ones when switching to tiled
                if c.mode == .tiled { for i in c.extras.indices where c.extras[i].size > height / 2 { c.extras[i].size = max(16, height / 2 / 16 * 16) } }
            }
        })
    }

    private func nameBinding(_ i: Int) -> Binding<String> {
        Binding(get: { i < config.extras.count ? config.extras[i].name : "" }, set: { n in update { if i < $0.extras.count { $0.extras[i].name = n } } })
    }

    private func sizeBinding(_ i: Int) -> Binding<Int> {
        Binding(get: { i < config.extras.count ? config.extras[i].size : 128 }, set: { s in update { if i < $0.extras.count { $0.extras[i].size = s } } })
    }

    private func add() {
        let names = ["Rear", "Left", "Right", "Front", "Top"]
        let taken = Set(config.extras.map { $0.name.lowercased() })
        let name = names.first { !taken.contains($0.lowercased()) } ?? "View \(config.extras.count + 1)"
        update { $0.extras.append(ExtraView(name: name, size: $0.mode == .tiled ? 64 : 128, number: $0.nextFreeNumber(after: $0.extras))) }
    }

    private func setNumber(_ i: Int, _ n: Int) { update { if i < $0.extras.count { $0.extras[i].number = n } } }

    private func remove(_ i: Int) { update { if i < $0.extras.count { $0.extras.remove(at: i) } } }
}
