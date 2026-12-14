import ATCore
import AVFoundation
import CoreGraphics
import Foundation
import ImageIO

/// Cuts a recording into several shorter ones, each a complete `.atrec` of its own: video (cut on
/// keyframes, not re-encoded), training frames, input, instructions, marks and extra windows.
/// Parts are written next to the original, which goes to the Trash once every part is saved.
public enum RecordingSplitter {
    public struct Progress: Sendable {
        public var fraction: Double
        public var status: String
    }

    public enum SplitError: Error, LocalizedError {
        case tooShort, unreadable(String)
        public var errorDescription: String? {
            switch self {
            case .tooShort: "This recording is too short to split."
            case .unreadable(let s): "Couldn't read the recording: \(s)"
            }
        }
    }

    /// Where `options` would cut the recording (seconds), without changing anything.
    public static func plannedCuts(_ url: URL, options: SplitOptions) -> [Double] {
        guard let meta = try? RecordingIO.readMeta(url) else { return [] }
        let target = options.minutes * 60
        guard SplitPlan.partCount(duration: meta.duration, target: target) > 1 else { return [] }
        var steps: [TimelineStep]?
        if options.atQuietMoments, let frames = try? RecordingIO.readFrames(url), let events = try? RecordingIO.readEvents(url) {
            steps = TimelineBuilder.build(frames: frames, events: events, meta: meta, annotations: RecordingAnnotations(), rateHz: 10)
        }
        return SplitPlan.cuts(duration: meta.duration, target: target, steps: steps, snap: keyframeTimes(url.appendingPathComponent(RecordingPackage.video)))
    }

    /// Splits by `options` (a recording too short for two parts is left as it is). Returns the parts.
    @discardableResult
    public static func split(_ url: URL, options: SplitOptions, progress: @Sendable (Progress) -> Void = { _ in }) async throws -> [URL] {
        let cuts = plannedCuts(url, options: options)
        guard !cuts.isEmpty else { return [url] }
        return try await split(url, at: cuts, progress: progress)
    }

    /// Tests: delete the original instead of moving it to the Trash.
    nonisolated(unsafe) static var trashesOriginal = true

    /// Splits at `cuts` (seconds from the start). The original goes to the Trash once all parts are saved.
    @discardableResult
    public static func split(_ url: URL, at cuts: [Double], progress: @Sendable (Progress) -> Void = { _ in }) async throws -> [URL] {
        let meta: RecordingMeta, frames: [FrameRecord]
        do {
            meta = try RecordingIO.readMeta(url)
            frames = try RecordingIO.readFrames(url)
        } catch { throw SplitError.unreadable(error.localizedDescription) }
        guard let first = frames.first else { throw SplitError.tooShort }
        let events = (try? RecordingIO.readEvents(url)) ?? []
        let ann = RecordingIO.readAnnotations(url)
        let t0 = first.timeNs
        func time(_ i: Int) -> Double { Double(frames[i].timeNs - t0) / 1e9 }

        // frame index where each part starts
        var starts = [0]
        for c in cuts.sorted() {
            guard let i = frames.firstIndex(where: { Double($0.timeNs - t0) / 1e9 >= c - 1e-4 }), i > starts.last! + 1, i < frames.count - 1 else { continue }
            starts.append(i)
        }
        guard starts.count > 1 else { throw SplitError.tooShort }
        let n = starts.count
        let folder = url.deletingLastPathComponent()
        var made: [URL] = []
        do {
            for k in 0 ..< n {
                let i0 = starts[k], i1 = k + 1 < n ? starts[k + 1] : frames.count
                let a = time(i0), b = k + 1 < n ? time(i1) : meta.duration + 1
                progress(Progress(fraction: Double(k) / Double(n), status: "Part \(k + 1) of \(n)"))
                var m = meta
                m.id = UUID()
                m.name = "\(meta.name) · \(k + 1) of \(n)"
                m.createdAt = meta.createdAt.addingTimeInterval(a)
                m.droppedFrames = Int(Double(meta.droppedFrames) * Double(i1 - i0) / Double(max(frames.count, 1)))
                m.pseudoLabels = nil   // an imported video's guessed inputs aren't split with it: guess again per part
                let dest = unique(folder, m.name)
                let tmp = folder.appendingPathComponent(".\(m.id.uuidString).splitting", isDirectory: true)
                try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
                do {
                    let hostRange = frames[i0].hostNs ..< (i1 < frames.count ? frames[i1].hostNs : UInt64.max)
                    try await writePart(source: url, meta: m, frames: frames, events: events, range: i0 ..< i1, to: tmp, withInput: true)
                    try RecordingIO.writeAnnotations(SplitPlan.annotations(ann, from: a, to: b), to: tmp)
                    thumbnail(source: url, at: a + min(0.5, (b - a) / 2), to: tmp)
                    // extra windows: the same stretch of host time
                    for v in meta.views ?? [] {
                        let src = RecordingPackage.view(url, id: v.id)
                        guard let vm = try? RecordingIO.readMeta(src), let vf = try? RecordingIO.readFrames(src) else { continue }
                        let lo = vf.firstIndex { $0.hostNs >= hostRange.lowerBound } ?? vf.count
                        let hi = vf.firstIndex { $0.hostNs >= hostRange.upperBound } ?? vf.count
                        guard hi - lo >= 2 else { continue }
                        let vdest = RecordingPackage.view(tmp, id: v.id)
                        try FileManager.default.createDirectory(at: vdest, withIntermediateDirectories: true)
                        var vmeta = vm
                        vmeta.id = UUID()
                        try await writePart(source: src, meta: vmeta, frames: vf, events: [], range: lo ..< hi, to: vdest, withInput: false)
                        try RecordingIO.writeAnnotations(RecordingAnnotations(), to: vdest)
                    }
                    try FileManager.default.moveItem(at: tmp, to: dest)
                    made.append(dest)
                } catch {
                    try? FileManager.default.removeItem(at: tmp)
                    throw error
                }
            }
        } catch {
            for u in made { try? FileManager.default.removeItem(at: u) }
            throw error
        }
        progress(Progress(fraction: 1, status: "Done"))
        // every part is saved: the original goes to the Trash (recoverable)
        if Self.trashesOriginal, (try? FileManager.default.trashItem(at: url, resultingItemURL: nil)) != nil {} else { try? FileManager.default.removeItem(at: url) }
        return made
    }

    /// One part: frames, input, training frames, video and meta for frames `range` of `source`.
    static func writePart(source: URL, meta: RecordingMeta, frames: [FrameRecord], events: [InputEventRecord], range: Range<Int>, to dest: URL, withInput: Bool) async throws {
        let base = frames[range.lowerBound].timeNs
        let t0 = frames[0].timeNs
        let endNs = range.upperBound < frames.count ? frames[range.upperBound].timeNs : Int64.max

        var fd = Data(capacity: range.count * FrameRecord.size)
        for (j, i) in range.enumerated() {
            let f = frames[i]
            fd.append(BinaryRecords.encode(FrameRecord(index: UInt32(j), flags: f.flags, timeNs: f.timeNs - base, hostNs: f.hostNs)))
        }
        try fd.write(to: dest.appendingPathComponent(RecordingPackage.frames))

        var kept = 0
        var ed = Data()
        if withInput {
            // what's held when the part starts (keys, buttons, the pointer), as events just before it
            var held: [UInt16: InputEventRecord] = [:], buttons: [UInt16: InputEventRecord] = [:], pointer: InputEventRecord?
            for e in events where e.timeNs < base {
                switch e.kind {
                case .keyDown: held[e.code] = e
                case .keyUp: held[e.code] = nil
                case .flagsChanged: if e.flags & 2 != 0 { held[e.code] = e } else { held[e.code] = nil }
                case .buttonDown: buttons[e.code] = e; pointer = e
                case .buttonUp: buttons[e.code] = nil; pointer = e
                case .mouseMove: pointer = e
                case .scroll: break
                }
            }
            var carried: [InputEventRecord] = []
            if var p = pointer { p.kind = .mouseMove; p.dx = 0; p.dy = 0; carried.append(p) }
            carried += held.values.sorted { $0.timeNs < $1.timeNs } + buttons.values.sorted { $0.timeNs < $1.timeNs }
            for var e in carried {
                e.timeNs = -1_000_000
                ed.append(BinaryRecords.encode(e))
            }
            for e in events where e.timeNs >= base && e.timeNs < endNs {
                var r = e
                r.timeNs = e.timeNs - base
                ed.append(BinaryRecords.encode(r))
                if r.timeNs >= 0 { kept += 1 }
            }
        }
        try ed.write(to: dest.appendingPathComponent(RecordingPackage.events))

        for size in meta.proxySizes {
            let src = source.appendingPathComponent(RecordingPackage.proxy(size: size))
            guard let reader = try? ProxyReader(url: src) else { continue }
            try reader.copy(frames: range, to: dest.appendingPathComponent(RecordingPackage.proxy(size: size)))
        }

        let from = Double(base - t0) / 1e9
        let to = endNs == Int64.max ? nil : Double(endNs - t0) / 1e9
        try await cutVideo(source.appendingPathComponent(RecordingPackage.video), from: from, to: to, into: dest.appendingPathComponent(RecordingPackage.video))

        var m = meta
        m.frameCount = range.count
        m.eventCount = kept
        m.duration = Double(frames[range.upperBound - 1].timeNs - base) / 1e9
        try RecordingIO.writeMeta(m, to: dest)
    }

    /// The video between two times, without re-encoding.
    static func cutVideo(_ src: URL, from: Double, to: Double?, into out: URL) async throws {
        let asset = AVURLAsset(url: src)
        guard let track = try await asset.loadTracks(withMediaType: .video).first else { return }
        let available = try await track.load(.timeRange)
        let start = CMTime(seconds: from, preferredTimescale: 1_000_000_000)
        let end = to.map { CMTime(seconds: $0, preferredTimescale: 1_000_000_000) } ?? available.end
        let range = CMTimeRange(start: start, end: end).intersection(available)
        guard range.duration > .zero else { return }
        let composition = AVMutableComposition()
        guard let ct = composition.addMutableTrack(withMediaType: .video, preferredTrackID: kCMPersistentTrackID_Invalid) else { return }
        try ct.insertTimeRange(range, of: track, at: .zero)
        ct.preferredTransform = try await track.load(.preferredTransform)
        guard let export = AVAssetExportSession(asset: composition, presetName: AVAssetExportPresetPassthrough) else {
            throw SplitError.unreadable("the video can't be exported")
        }
        try await export.export(to: out, as: .mov)
    }

    /// Times of the video's keyframes (cuts there need no re-encoding), from its sample table.
    public static func keyframeTimes(_ video: URL) -> [Double]? {
        let asset = AVURLAsset(url: video)
        guard let track = asset.tracks(withMediaType: .video).first, track.canProvideSampleCursors,
              let cursor = track.makeSampleCursorAtFirstSampleInDecodeOrder() else { return nil }
        var times: [Double] = []
        repeat {
            if cursor.currentSampleSyncInfo.sampleIsFullSync.boolValue { times.append(cursor.presentationTimeStamp.seconds) }
        } while cursor.stepInDecodeOrder(byCount: 1) == 1
        return times.isEmpty ? nil : times.sorted()
    }

    static func thumbnail(source: URL, at t: Double, to dest: URL) {
        let gen = AVAssetImageGenerator(asset: AVURLAsset(url: source.appendingPathComponent(RecordingPackage.video)))
        gen.appliesPreferredTrackTransform = true
        gen.maximumSize = CGSize(width: 480, height: 480)
        gen.requestedTimeToleranceBefore = CMTime(seconds: 0.5, preferredTimescale: 600)
        gen.requestedTimeToleranceAfter = CMTime(seconds: 0.5, preferredTimescale: 600)
        guard let img = try? gen.copyCGImage(at: CMTime(seconds: t, preferredTimescale: 600), actualTime: nil),
              let d = CGImageDestinationCreateWithURL(dest.appendingPathComponent(RecordingPackage.thumbnail) as CFURL, "public.jpeg" as CFString, 1, nil) else { return }
        CGImageDestinationAddImage(d, img, [kCGImageDestinationLossyCompressionQuality: 0.8] as CFDictionary)
        CGImageDestinationFinalize(d)
    }

    static func unique(_ folder: URL, _ name: String) -> URL {
        let safe = name.replacingOccurrences(of: "/", with: "-").replacingOccurrences(of: ":", with: ".")
        var url = folder.appendingPathComponent(safe).appendingPathExtension(RecordingPackage.fileExtension)
        var n = 2
        while FileManager.default.fileExists(atPath: url.path) {
            url = folder.appendingPathComponent("\(safe) \(n)").appendingPathExtension(RecordingPackage.fileExtension); n += 1
        }
        return url
    }
}
