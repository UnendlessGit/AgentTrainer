import AVFoundation
import ATCore
import CoreGraphics
import Foundation
import ImageIO

/// Imports a video file (gameplay without recorded input, e.g. from a capture card or the web) as a
/// video-only recording: its picture and frame times, no keyboard or mouse. A labeller model can
/// then guess its inputs (`RecordingPackage.pseudoEvents`) so it can join training.
public enum VideoImporter {
    public enum ImportError: Error, LocalizedError {
        case noVideo, exportFailed(String)
        public var errorDescription: String? {
            switch self {
            case .noVideo: "This file has no video track."
            case .exportFailed(let m): "Couldn't copy the video: \(m)"
            }
        }
    }

    /// Creates `<folder>/<name>.atrec` from `source`. The video is re-wrapped (not re-encoded) into
    /// the recording; the source file is only read.
    @discardableResult
    public static func importVideo(_ source: URL, into folder: URL, name: String? = nil, progress: ((Double) -> Void)? = nil) throws -> URL {
        let asset = AVURLAsset(url: source)
        guard let track = asset.tracks(withMediaType: .video).first else { throw ImportError.noVideo }
        let base = name ?? source.deletingPathExtension().lastPathComponent
        var pkg = folder.appendingPathComponent(base).appendingPathExtension(RecordingPackage.fileExtension)
        var n = 2
        while FileManager.default.fileExists(atPath: pkg.path) {
            pkg = folder.appendingPathComponent("\(base) \(n)").appendingPathExtension(RecordingPackage.fileExtension); n += 1
        }
        try FileManager.default.createDirectory(at: pkg, withIntermediateDirectories: true)
        do {
            // 1. The video, re-wrapped as QuickTime (same samples, no quality loss).
            guard let export = AVAssetExportSession(asset: asset, presetName: AVAssetExportPresetPassthrough) else { throw ImportError.exportFailed("no export session") }
            export.outputURL = pkg.appendingPathComponent(RecordingPackage.video)
            export.outputFileType = .mov
            let done = DispatchSemaphore(value: 0)
            export.exportAsynchronously { done.signal() }
            while done.wait(timeout: .now() + 0.25) == .timedOut { progress?(Double(export.progress) * 0.8) }
            guard export.status == .completed else { throw ImportError.exportFailed(export.error?.localizedDescription ?? "status \(export.status.rawValue)") }

            // 2. Frame times, from the copied file's samples (no decoding).
            let copied = AVURLAsset(url: pkg.appendingPathComponent(RecordingPackage.video))
            guard let ct = copied.tracks(withMediaType: .video).first else { throw ImportError.noVideo }
            let reader = try AVAssetReader(asset: copied)
            let out = AVAssetReaderTrackOutput(track: ct, outputSettings: nil)
            out.alwaysCopiesSampleData = false
            reader.add(out)
            reader.startReading()
            var times: [Int64] = []
            while let sb = out.copyNextSampleBuffer() {
                guard CMSampleBufferGetNumSamples(sb) > 0 else { continue }
                let pts = CMSampleBufferGetPresentationTimeStamp(sb)
                if pts.isValid { times.append(Int64(CMTimeGetSeconds(pts) * 1e9)) }
            }
            times.sort()
            guard let t0 = times.first else { throw ImportError.noVideo }
            // A video's frame times are exact fractions (k/30 s) while the step grid uses whole
            // nanoseconds (33 333 333 per step at 30 Hz): every frame would land a hair after the step
            // that should show it, so each step would take the frame before (inputs one step late).
            // Each frame is placed 1 ms early instead (never before the first).
            var frames = Data()
            for (i, t) in times.enumerated() {
                let at = i == 0 ? 0 : max(0, t - t0 - 1_000_000)
                frames.append(BinaryRecords.encode(FrameRecord(index: UInt32(i), flags: 1, timeNs: at, hostNs: UInt64(at))))
            }
            try frames.write(to: pkg.appendingPathComponent(RecordingPackage.frames))
            try Data().write(to: pkg.appendingPathComponent(RecordingPackage.events))

            // 3. Meta (displayed size, after the track's rotation) and a thumbnail.
            let size = track.naturalSize.applying(track.preferredTransform)
            let w = Int(abs(size.width).rounded()), h = Int(abs(size.height).rounded())
            let fps = max(1, Int(track.nominalFrameRate.rounded()))
            var meta = RecordingMeta(name: pkg.deletingPathExtension().lastPathComponent, appVersion: "import",
                                     target: CaptureTargetInfo(kind: .display, title: source.lastPathComponent),
                                     captureWidth: w, captureHeight: h, sourceRect: CodableRect(x: 0, y: 0, width: Double(w), height: Double(h)),
                                     captureFPS: fps, showsCursor: true, input: InputCaptureOptions(), task: "", tags: ["video"])
            meta.duration = Double(times.last! - t0) / 1e9
            meta.frameCount = times.count
            meta.eventCount = 0
            meta.eventClock = "none"
            meta.videoOnly = true
            try RecordingIO.writeMeta(meta, to: pkg)
            try RecordingIO.writeAnnotations(RecordingAnnotations(), to: pkg)
            let gen = AVAssetImageGenerator(asset: copied)
            gen.appliesPreferredTrackTransform = true
            gen.maximumSize = CGSize(width: 480, height: 480)
            if let img = try? gen.copyCGImage(at: CMTime(seconds: min(1, meta.duration / 2), preferredTimescale: 600), actualTime: nil),
               let dest = CGImageDestinationCreateWithURL(pkg.appendingPathComponent(RecordingPackage.thumbnail) as CFURL, "public.jpeg" as CFString, 1, nil) {
                CGImageDestinationAddImage(dest, img, nil)
                CGImageDestinationFinalize(dest)
            }
            progress?(1)
            return pkg
        } catch {
            try? FileManager.default.removeItem(at: pkg)
            throw error
        }
    }
}
