import ATCore
import AVKit
import SwiftUI

/// Plays a recording's main video and its extra windows together, in sync (each extra video is
/// offset by when its first frame was captured, on the shared clock). Viewing only: nothing in the
/// recording changes. Grid (all visible views, equal size) or one view large.
@MainActor @Observable
final class MultiViewPlayback {
    struct Track: Identifiable {
        let id: String
        /// 0 = main, 1…4 = extra window number.
        let number: Int
        let title: String
        let player: AVPlayer
        /// Seconds this video starts after the main one.
        let offset: Double
        let aspect: CGFloat
    }

    enum Layout: String { case grid, single }

    let main: AVPlayer
    private(set) var tracks: [Track] = []
    var layout = Layout.grid
    var focused = "main"
    var hidden: Set<String> = []
    var playing = false
    private var timer: Timer?

    init(main: AVPlayer, recording: LibraryRecording) {
        self.main = main
        let meta = recording.meta
        let mainStart = (try? RecordingIO.readFrames(recording.url))?.first?.hostNs
        tracks.append(Track(id: "main", number: 0, title: meta.target.displayName, player: main, offset: 0,
                            aspect: CGFloat(meta.captureWidth) / CGFloat(max(meta.captureHeight, 1))))
        for (i, v) in (meta.views ?? []).sorted(by: { ($0.number ?? 99) < ($1.number ?? 99) }).enumerated() {
            let pkg = RecordingPackage.view(recording.url, id: v.id)
            guard let vm = try? RecordingIO.readMeta(pkg) else { continue }
            let start = (try? RecordingIO.readFrames(pkg))?.first?.hostNs
            let offset = mainStart.flatMap { m in start.map { (Double($0) - Double(m)) / 1e9 } } ?? 0
            let p = AVPlayer(url: pkg.appendingPathComponent(RecordingPackage.video))
            p.isMuted = true
            p.automaticallyWaitsToMinimizeStalling = false
            tracks.append(Track(id: v.id, number: v.number ?? i + 1, title: v.target.displayName, player: p, offset: offset,
                                aspect: CGFloat(vm.captureWidth) / CGFloat(max(vm.captureHeight, 1))))
        }
    }

    var extras: [Track] { tracks.filter { $0.id != "main" } }
    var visible: [Track] { tracks.filter { !hidden.contains($0.id) } }

    func start() {
        timer?.invalidate()
        timer = Timer.scheduledTimer(withTimeInterval: 0.1, repeats: true) { [weak self] _ in MainActor.assumeIsolated { self?.sync() } }
        sync(force: true)
    }

    func stop() {
        timer?.invalidate(); timer = nil
        for t in tracks { t.player.pause() }
        playing = false
    }

    func togglePlay() {
        if main.rate != 0 { main.pause() } else {
            if let d = main.currentItem?.duration.seconds, d.isFinite, main.currentTime().seconds >= d - 0.05 { main.seek(to: .zero) }
            main.play()
        }
        sync(force: true)
    }

    func seek(_ seconds: Double) {
        main.seek(to: CMTime(seconds: seconds, preferredTimescale: 600), toleranceBefore: .zero, toleranceAfter: .zero)
        sync(force: true, at: seconds)
    }

    /// Keeps every extra video at the main video's time (minus its offset) and at its rate.
    func sync(force: Bool = false, at time: Double? = nil) {
        let t = time ?? main.currentTime().seconds
        let rate = main.rate
        playing = rate != 0
        for tr in extras {
            let target = t - tr.offset
            let p = tr.player
            if target < 0 {
                if p.rate != 0 { p.pause() }
                if force || p.currentTime().seconds > 0.05 { p.seek(to: .zero, toleranceBefore: .zero, toleranceAfter: .zero) }
                continue
            }
            let drift = abs(p.currentTime().seconds - target)
            if force || drift > 0.1 { p.seek(to: CMTime(seconds: target, preferredTimescale: 600), toleranceBefore: .zero, toleranceAfter: .zero) }
            if p.rate != rate { p.rate = rate }
        }
    }
}

struct MultiViewPlayer: View {
    @Bindable var playback: MultiViewPlayback
    let currentTime: Double
    let duration: Double

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            content
                .background(Theme.surface)
                .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
                .overlay(RoundedRectangle(cornerRadius: 16, style: .continuous).strokeBorder(Theme.hairline))
            controls
        }
        .onAppear { playback.start() }
        .onDisappear { playback.stop() }
    }

    @ViewBuilder private var content: some View {
        let shown = playback.visible
        if playback.layout == .single, let t = playback.tracks.first(where: { $0.id == playback.focused }) ?? shown.first {
            tile(t, large: true).aspectRatio(t.aspect, contentMode: .fit)
        } else {
            let cols = shown.count <= 1 ? 1 : shown.count <= 4 ? 2 : 3
            LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: 6), count: cols), spacing: 6) {
                ForEach(shown) { t in
                    tile(t, large: false).aspectRatio(playback.tracks.first?.aspect ?? 16 / 9, contentMode: .fit)
                        .onTapGesture(count: 2) { withAnimation(Theme.snappy) { playback.focused = t.id; playback.layout = .single } }
                }
            }
            .padding(6)
        }
    }

    private func tile(_ t: MultiViewPlayback.Track, large: Bool) -> some View {
        PlayerLayerView(player: t.player)
            .background(Color.black)
            .overlay(alignment: .topLeading) {
                HStack(spacing: 6) {
                    WindowNumberBadge(label: t.number == 0 ? "MAIN" : "\(t.number)", isMain: t.number == 0, size: large ? 24 : 20)
                    Text(t.title).font(Theme.font(11, .medium)).foregroundStyle(.white).lineLimit(1)
                        .padding(.horizontal, 6).padding(.vertical, 2).background(Color.black.opacity(0.55), in: Capsule())
                }
                .padding(8)
            }
            .clipShape(RoundedRectangle(cornerRadius: large ? 0 : 8, style: .continuous))
    }

    private var controls: some View {
        HStack(spacing: 10) {
            Button { playback.togglePlay() } label: { Image(systemName: playback.playing ? "pause.fill" : "play.fill").frame(width: 18) }
                .buttonStyle(.atSmall).keyboardShortcut(.space, modifiers: [])
            Slider(value: Binding(get: { min(currentTime, duration) }, set: { playback.seek($0) }), in: 0 ... max(duration, 0.1))
                .tint(Theme.text).frame(minWidth: 120)
            Segmented(options: [(MultiViewPlayback.Layout.grid, "All"), (.single, "One")], selection: $playback.layout, compact: true).fixedSize()
            ForEach(playback.tracks) { t in
                let on = playback.layout == .single ? playback.focused == t.id : !playback.hidden.contains(t.id)
                Button {
                    withAnimation(Theme.snappy) {
                        if playback.layout == .single { playback.focused = t.id }
                        else if on, playback.visible.count > 1 { playback.hidden.insert(t.id) } else { playback.hidden.remove(t.id) }
                    }
                } label: {
                    WindowNumberBadge(label: t.number == 0 ? "MAIN" : "\(t.number)", isMain: t.number == 0, size: 20, dimmed: !on)
                }
                .buttonStyle(.plain)
                .help(playback.layout == .single ? "Show \(t.title)" : on ? "Hide \(t.title)" : "Show \(t.title)")
            }
        }
    }
}

/// A bare video surface (no controls) for one player.
struct PlayerLayerView: NSViewRepresentable {
    let player: AVPlayer

    final class LayerView: NSView {
        let playerLayer = AVPlayerLayer()
        override init(frame: NSRect) {
            super.init(frame: frame)
            wantsLayer = true
            layer = CALayer()
            playerLayer.videoGravity = .resizeAspect
            layer?.addSublayer(playerLayer)
        }
        required init?(coder: NSCoder) { nil }
        override func layout() { super.layout(); playerLayer.frame = bounds }
    }

    func makeNSView(context: Context) -> LayerView {
        let v = LayerView()
        v.playerLayer.player = player
        return v
    }

    func updateNSView(_ v: LayerView, context: Context) { if v.playerLayer.player !== player { v.playerLayer.player = player } }
}
