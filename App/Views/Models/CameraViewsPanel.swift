import ATCore
import SwiftUI

/// Models › Vision & language › Camera views: extra windows the model watches besides the main
/// one (the main window gets its keyboard and mouse). Stays editable after training.
struct CameraViewsPanel: View {
    @Binding var views: ViewsConfig?
    let frameSize: Int
    let trained: Bool

    private var config: ViewsConfig { views ?? ViewsConfig() }

    var body: some View {
        Rows(title: "Camera views", footer: footer) {
            Row(title: "Main view", detail: "The window the AI controls. You pick it in Record, Run and RL Training; the RL data bar goes here.") {
                Text("Always on").font(Theme.font(13)).foregroundStyle(Theme.text2)
            }
            if !config.extras.isEmpty {
                Row(title: "How the model sees them") {
                    Segmented(options: [(ViewsConfig.Mode.tokens, "Separately"), (ViewsConfig.Mode.tiled, "Tiled")], selection: binding(\.mode), compact: true)
                }
                .help("Separately: each camera is its own input at its own resolution (best detail). Tiled: cameras are drawn as small tiles along the bottom of the main picture (no extra cost, but they cover part of it).")
            }
            ForEach(Array(config.extras.enumerated()), id: \.element.id) { i, v in
                HStack(spacing: 12) {
                    Image(systemName: "video").foregroundStyle(Theme.text2).frame(width: 18)
                    TextField("Name", text: nameBinding(i)).textFieldStyle(.plain).font(Theme.font(14))
                        .frame(maxWidth: 220, alignment: .leading)
                    Spacer(minLength: 8)
                    Picker("", selection: sizeBinding(i)) {
                        ForEach(sizes, id: \.self) { Text("\($0) × \($0)").tag($0) }
                    }
                    .labelsHidden().fixedSize()
                    .help("Resolution the model sees this camera at")
                    Button { remove(i) } label: { Image(systemName: "minus.circle") }.buttonStyle(.atQuiet).help("Remove this camera")
                }
            }
            if config.extras.count < ViewsConfig.maxExtras {
                Button { add() } label: { Label(config.extras.isEmpty ? "Add a camera view" : "Add another", systemImage: "plus") }
                    .buttonStyle(.atSmall)
            }
        }
    }

    private var sizes: [Int] { config.mode == .tiled ? ViewsConfig.sizes.filter { $0 <= frameSize / 2 } : ViewsConfig.sizes }

    private var footer: String {
        if config.extras.isEmpty {
            return "Let the AI watch other windows too, e.g. Roblox clients whose cameras follow your car from behind and the sides. Up to \(ViewsConfig.maxExtras) cameras; their windows can sit behind others but must stay open."
        }
        var s: String
        if config.mode == .tokens {
            s = "Each camera adds about 2–3 ms per decision. A new camera starts switched off and fades in as the model learns to use it."
        } else {
            let used = config.extras.reduce(0) { $0 + min($1.size, frameSize) }
            s = used > frameSize ? "These tiles don't all fit along the bottom of the \(frameSize)-pixel picture: the last ones are left out. Use smaller tiles." : "Tiles go along the bottom right of the main picture, covering that part of it."
        }
        if trained { s += " This model is already trained: after changing cameras, train it a little more (recordings or RL) so it adjusts." }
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
                if c.mode == .tiled { for i in c.extras.indices where c.extras[i].size > frameSize / 2 { c.extras[i].size = frameSize / 2 / 16 * 16 } }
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
        let name = names.first { !taken.contains($0.lowercased()) } ?? "Camera \(config.extras.count + 1)"
        update { $0.extras.append(ExtraView(name: name, size: $0.mode == .tiled ? 64 : 128)) }
    }

    private func remove(_ i: Int) { update { if i < $0.extras.count { $0.extras.remove(at: i) } } }
}
