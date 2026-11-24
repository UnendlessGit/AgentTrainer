import AppKit
import ATCapture
import ATCore
import CoreImage
import CoreVideo
import Foundation
import ScreenCaptureKit

/// `--selftest-views <title or app part> <dir> [seconds]`: the multi-view capture spike. Captures
/// every window whose title or app name contains the match, all at once, and reports per window
/// how often its picture actually changes, whether it's on screen, how much of it other windows
/// cover and which display it's on. Saves the first and last frame of each. Answers: do background
/// or covered game windows keep rendering?
enum ViewsSelfTest {
    final class Probe: @unchecked Sendable {
        let window: SCWindow
        let capturer = ScreenCapturer()
        let lock = NSLock()
        var frames = 0
        var changes = 0
        var lastHash: UInt64?
        var firstNs: UInt64?
        var lastChangeNs: UInt64?
        var longestGapMs = 0.0
        var first: CGImage?
        var last: CVPixelBuffer?
        init(_ w: SCWindow) { window = w }
    }

    static func runIfRequested() async {
        guard let i = CommandLine.arguments.firstIndex(of: "--selftest-views"), i + 2 < CommandLine.arguments.count else { return }
        let match = CommandLine.arguments[i + 1].lowercased()
        let dir = URL(fileURLWithPath: CommandLine.arguments[i + 2])
        let seconds = i + 3 < CommandLine.arguments.count ? Double(CommandLine.arguments[i + 3]) ?? 15 : 15
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        var report: [String] = []
        func log(_ s: String) { report.append(s); try? report.joined(separator: "\n").write(to: dir.appendingPathComponent("report.txt"), atomically: true, encoding: .utf8) }

        guard let content = try? await SCShareableContent.excludingDesktopWindows(true, onScreenWindowsOnly: false) else {
            log("FAIL: no screen capture access"); NSApp.terminate(nil); return
        }
        // Real game/app windows only: titled and reasonably big (skips menus, autofill, tooltips).
        let windows = content.windows.filter { w in
            w.windowLayer == 0 && w.frame.width >= 300 && w.frame.height >= 200 && !(w.title ?? "").isEmpty
                && ((w.title ?? "").lowercased().contains(match) || (w.owningApplication?.applicationName ?? "").lowercased().contains(match))
        }
        log("windows matching '\(match)': \(windows.count) · capturing \(Int(seconds)) s at up to 60 fps")
        guard !windows.isEmpty else { NSApp.terminate(nil); return }

        let own = content.applications.filter { $0.bundleIdentifier == Bundle.main.bundleIdentifier }
        var probes: [Probe] = []
        for w in windows {
            let p = Probe(w)
            let aspect = w.frame.width / max(w.frame.height, 1)
            let h = 360
            let settings = CaptureSettings(width: Int(Double(h) * aspect) & ~1, height: h, fps: 60, showsCursor: false)
            p.capturer.onFrame = { f in
                let hash = sampleHash(f.pixelBuffer)
                p.lock.lock(); defer { p.lock.unlock() }
                p.frames += 1
                if p.firstNs == nil { p.firstNs = f.hostNs; p.first = cgImage(f.pixelBuffer) }
                if hash != p.lastHash {
                    if let prev = p.lastChangeNs { p.longestGapMs = max(p.longestGapMs, (Double(f.hostNs) - Double(prev)) / 1e6) }
                    p.changes += 1; p.lastHash = hash; p.lastChangeNs = f.hostNs
                }
                p.last = f.pixelBuffer
            }
            let target = CaptureTarget(source: .window(w), info: CaptureTargetInfo(kind: .window, windowID: w.windowID, appName: w.owningApplication?.applicationName, title: w.title),
                                       frame: w.frame, processID: w.owningApplication?.processID)
            do { try await p.capturer.start(target, settings: settings, excluding: own); probes.append(p) } catch { log("window \(w.windowID): capture failed: \(error.localizedDescription)") }
        }
        let started = HostClock.now()
        try? await Task.sleep(for: .seconds(seconds))
        let ended = HostClock.now()
        log("stopping captures")
        for p in probes { await p.capturer.stop() }
        log("stopped")

        let coverage = coveredFractions(windows.map(\.windowID))
        let screens = NSScreen.screens
        for (k, p) in probes.enumerated() {
            p.lock.lock()
            let w = p.window
            let span = Double(ended - started) / 1e9
            let tailGap = p.lastChangeNs.map { max(0, (Double(ended) - Double($0)) / 1e6) } ?? span * 1000
            let screenIndex = screens.firstIndex { s in
                let h = screens.first?.frame.height ?? 0
                let flipped = CGRect(x: w.frame.minX, y: h - w.frame.maxY, width: w.frame.width, height: w.frame.height)
                return s.frame.intersects(flipped)
            }
            let name = "w\(k + 1)-\(w.windowID)"
            log("""

            [\(name)] \(w.owningApplication?.applicationName ?? "?") — \(w.title ?? "")
              on screen: \(w.isOnScreen) · display: \(screenIndex.map { "\($0 + 1)" } ?? "none") · frame: \(Int(w.frame.width))×\(Int(w.frame.height)) at (\(Int(w.frame.minX)), \(Int(w.frame.minY)))
              covered by other windows: \(coverage[w.windowID].map { "\(Int($0 * 100))%" } ?? "n/a") · active app: \(w.owningApplication?.processID == NSWorkspace.shared.frontmostApplication?.processIdentifier)
              frames delivered: \(p.frames) (\(String(format: "%.1f", Double(p.frames) / span))/s) · picture changes: \(p.changes) (\(String(format: "%.1f", Double(p.changes) / span))/s)
              longest pause between changes: \(Int(p.longestGapMs)) ms · since last change at the end: \(Int(tailGap)) ms
            """)
            if let img = p.first { savePNG(img, dir.appendingPathComponent("\(name)-first.png")) }
            if let pb = p.last, let img = cgImage(pb) { savePNG(img, dir.appendingPathComponent("\(name)-last.png")) }
            p.lock.unlock()
        }
        log("\ndone")
        exit(0)
    }

    /// A cheap fingerprint of the picture: a grid of pixels.
    static func sampleHash(_ pb: CVPixelBuffer) -> UInt64 {
        CVPixelBufferLockBaseAddress(pb, .readOnly); defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pb) else { return 0 }
        let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb), bpr = CVPixelBufferGetBytesPerRow(pb)
        let p = base.assumingMemoryBound(to: UInt32.self)
        var hash: UInt64 = 1_469_598_103_934_665_603
        for gy in 0 ..< 48 {
            let y = (gy * h) / 48
            for gx in 0 ..< 64 {
                let x = (gx * w) / 64
                hash = (hash ^ UInt64(p[y * bpr / 4 + x] & 0x00F0_F0F0)) &* 1_099_511_628_211
            }
        }
        return hash
    }

    /// For each window, the fraction of its area covered by on-screen windows in front of it.
    static func coveredFractions(_ ids: [CGWindowID]) -> [CGWindowID: Double] {
        guard let list = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] else { return [:] }
        func bounds(_ d: [String: Any]) -> CGRect? {
            guard let b = d[kCGWindowBounds as String] as? [String: CGFloat] else { return nil }
            return CGRect(x: b["X"] ?? 0, y: b["Y"] ?? 0, width: b["Width"] ?? 0, height: b["Height"] ?? 0)
        }
        var out: [CGWindowID: Double] = [:]
        for id in ids {
            guard let idx = list.firstIndex(where: { ($0[kCGWindowNumber as String] as? CGWindowID) == id }), let r = bounds(list[idx]) else { continue }
            // sample a grid of points, count those under a window that is in front (lower index, normal layer)
            let fronts = list[..<idx].filter { ($0[kCGWindowLayer as String] as? Int ?? 0) == 0 && ($0[kCGWindowAlpha as String] as? Double ?? 1) > 0.05 }.compactMap(bounds)
            var covered = 0, total = 0
            for gy in 0 ..< 20 { for gx in 0 ..< 20 {
                let pt = CGPoint(x: r.minX + (Double(gx) + 0.5) / 20 * r.width, y: r.minY + (Double(gy) + 0.5) / 20 * r.height)
                total += 1
                if fronts.contains(where: { $0.contains(pt) }) { covered += 1 }
            } }
            out[id] = Double(covered) / Double(max(total, 1))
        }
        return out
    }

    static func cgImage(_ pb: CVPixelBuffer) -> CGImage? {
        let ci = CIImage(cvPixelBuffer: pb)
        return CIContext().createCGImage(ci, from: ci.extent)
    }

    static func savePNG(_ img: CGImage, _ url: URL) {
        let rep = NSBitmapImageRep(cgImage: img)
        try? rep.representation(using: .png, properties: [:])?.write(to: url)
    }
}
