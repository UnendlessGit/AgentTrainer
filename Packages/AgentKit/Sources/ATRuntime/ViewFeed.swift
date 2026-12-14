import ATCapture
import ATCore
import CoreGraphics
import Foundation
import CoreVideo
import ScreenCaptureKit

/// Extra camera views: one capture stream per view window, keeping each view's newest frame.
/// The windows only need to be on screen (behind other windows is fine); they never get input.
public final class ViewFeed: @unchecked Sendable {
    public struct View: Sendable {
        public let spec: ExtraView
        public let target: CaptureTarget
        public init(spec: ExtraView, target: CaptureTarget) { self.spec = spec; self.target = target }
    }

    public let views: [View]
    private var capturers: [String: ScreenCapturer] = [:]
    private var latest: [String: CapturedFrame] = [:]
    private let lock = NSLock()
    public var onStop: ((String) -> Void)?

    /// Look for AgentTrainer data bars in the views (game environments): camera clients of the same
    /// game draw one too, and the model must never read rewards off it. Needs a sharper capture.
    public let findsBars: Bool
    private var scanners: [String: RLBarScanner] = [:]

    public init(views: [View], findsBars: Bool = false) { self.views = views; self.findsBars = findsBars }

    /// Where a view's data bar is (normalised, top-left origin), if it shows one. Loop thread only.
    public func barMask(_ id: String, _ pb: CVPixelBuffer) -> CGRect? {
        guard findsBars else { return nil }
        var scanner = scanners[id] ?? RLBarScanner()
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb)
        let frame = CVPixelBufferGetBaseAddress(pb).flatMap { scanner.read(LumaFrame(base: $0, width: w, height: h, bytesPerRow: CVPixelBufferGetBytesPerRow(pb))) }
        scanners[id] = scanner
        guard let r = frame?.rect, w > 0, h > 0 else { return nil }
        return CGRect(x: r.minX / Double(w), y: r.minY / Double(h), width: r.width / Double(w), height: r.height / Double(h))
    }

    public var isEmpty: Bool { views.isEmpty }

    public func start(excluding own: [SCRunningApplication]) async throws {
        for v in views {
            let c = ScreenCapturer()
            c.onFrame = { [weak self] f in
                guard let self else { return }
                self.lock.lock(); self.latest[v.spec.id] = f; self.lock.unlock()
            }
            c.onStop = { [weak self] e in self?.onStop?("\(v.spec.name): \(e?.localizedDescription ?? "capture stopped")") }
            // Views are small model inputs: capture a little above their size, at 30 fps.
            let settings = CaptureSettings.fitting(v.target, maxHeight: findsBars ? 1080 : max(240, v.spec.size * 2), fps: 30, showsCursor: false)
            try await c.start(v.target, settings: settings, excluding: own)
            lock.lock(); capturers[v.spec.id] = c; lock.unlock()
        }
    }

    public func stop() async {
        lock.lock(); let cs = Array(capturers.values); capturers = [:]; latest = [:]; lock.unlock()
        for c in cs { await c.stop() }
    }

    /// The newest frame of each view (a view with no picture yet is left out). ScreenCaptureKit
    /// only delivers a frame when the picture changes, so an old frame of a still scene is current.
    public func freshFrames() -> [String: CapturedFrame] {
        lock.lock(); defer { lock.unlock() }
        return latest
    }

    /// Age of each view's newest frame in ms (nil = nothing yet), for the HUD.
    public func ages(now: UInt64 = HostClock.now()) -> [String: Double?] {
        lock.lock(); defer { lock.unlock() }
        var out: [String: Double?] = [:]
        for v in views { out[v.spec.id] = latest[v.spec.id].map { now > $0.hostNs ? Double(now - $0.hostNs) / 1e6 : 0 } }
        return out
    }
}

public enum ViewComposer {
    /// Tiled mode: draws each view's `s×s` RGB8 picture into the `size×size` RGB8 main picture at
    /// its tile (missing views become black tiles).
    public static func tile(_ main: inout Data, size: Int, config: ViewsConfig, views: [String: Data]) {
        tile(&main, width: size, height: size, config: config, views: views)
    }

    public static func tile(_ main: inout Data, width size: Int, height: Int, config: ViewsConfig, views: [String: Data]) {
        let rects = config.tileRects(width: size, height: height)
        main.withUnsafeMutableBytes { raw in
            let p = raw.bindMemory(to: UInt8.self)
            for (v, r) in zip(config.extras, rects) {
                guard let r else { continue }
                let src = views[v.id].flatMap { $0.count == r.size * r.size * 3 ? $0 : nil }
                for y in 0 ..< r.size {
                    let dst = ((r.y + y) * size + r.x) * 3
                    if let src {
                        src.withUnsafeBytes { s in
                            let sp = s.bindMemory(to: UInt8.self)
                            for i in 0 ..< r.size * 3 { p[dst + i] = sp[y * r.size * 3 + i] }
                        }
                    } else {
                        for i in 0 ..< r.size * 3 { p[dst + i] = 0 }
                    }
                }
            }
        }
    }
}
