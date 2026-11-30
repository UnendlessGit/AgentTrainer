@testable import ATCapture
@testable import ATCore
import AVFoundation
import CoreVideo
import XCTest

/// Recording the AI in Run (with Trim presses) and splitting long recordings into parts.
final class AIRecordingTests: XCTestCase {
    let width = 320, height = 200

    func frame(_ shade: UInt8) -> CVPixelBuffer {
        var pb: CVPixelBuffer?
        CVPixelBufferCreate(nil, width, height, kCVPixelFormatType_32BGRA,
                            [kCVPixelBufferIOSurfacePropertiesKey: [:], kCVPixelBufferMetalCompatibilityKey: true] as CFDictionary, &pb)
        CVPixelBufferLockBaseAddress(pb!, [])
        memset(CVPixelBufferGetBaseAddress(pb!), Int32(shade), CVPixelBufferGetBytesPerRow(pb!) * height)
        CVPixelBufferUnlockBaseAddress(pb!, [])
        return pb!
    }

    func testRecordingTheAIKeepsItsActionsAndTrimsButCorrectionsStayWhole() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("airec-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        var cfg = CorrectionRecorder.Config(targetInfo: CaptureTargetInfo(kind: .window, appName: "Game", title: "Game"),
                                            targetFrame: CGRect(x: 0, y: 0, width: 640, height: 400),
                                            settings: CaptureSettings(width: width, height: height, fps: 30, showsCursor: false),
                                            destination: root.appendingPathComponent("Saved"), scratch: root.appendingPathComponent("scratch"),
                                            appVersion: "test", modelName: "Tester")
        cfg.segmentSeconds = 4
        let recorder = try CorrectionRecorder(config: cfg)
        let saved = expectation(description: "saved")
        saved.expectedFulfillmentCount = 2
        var recording: URL?, correction: URL?
        recorder.onRecordingSaved = { recording = $0; saved.fulfill() }
        recorder.onSaved = { correction = $0; saved.fulfill() }
        recorder.onError = { XCTFail($0) }
        try recorder.startOffline()

        let t0: UInt64 = 1_000_000_000_000
        func host(_ s: Double) -> UInt64 { t0 + UInt64(s * 1000) * 1_000_000 }
        var w = TrimWindow(); w.mode = .before; w.secondsBefore = 3
        recorder.ingest(InputEventRecord(timeNs: Int64(host(0.5)), kind: .keyDown, flags: 1, code: KeyCatalog.info("w")!.keyCode))
        for i in 0 ..< 40 * 30 {
            let t = Double(i) / 30
            recorder.process(frame(UInt8(i % 250)), hostNs: host(t))
            switch i {
            case 150: XCTAssertTrue(recorder.beginRecording(at: host(t)))            // 5 s
            case 360: recorder.trim(window: w, at: host(t))                          // 12 s → 9–12
            case 600: recorder.begin(at: host(t))                                    // 20 s: you take over
            case 630: recorder.trim(window: w, at: host(t))                          // 21 s → 18–21
            case 660: recorder.end(at: host(t))                                      // 22 s
            case 1050: recorder.endRecording(at: host(t))                            // 35 s
            default: break
            }
        }
        await fulfillment(of: [saved], timeout: 60)
        await recorder.stop()

        let r = try XCTUnwrap(recording), c = try XCTUnwrap(correction)
        let meta = try RecordingIO.readMeta(r)
        XCTAssertFalse(meta.isCorrectionRun)
        XCTAssertEqual(meta.tags, ["ai"])
        XCTAssertEqual(meta.modelName, "Tester")
        XCTAssertEqual(meta.duration, 30, accuracy: 0.05)
        let ann = RecordingIO.readAnnotations(r)
        XCTAssertTrue(ann.modelControlled.isEmpty, "the AI's actions are what's learned from")
        XCTAssertEqual(ann.excluded.count, 2, "each Trim press is excluded from training")
        let first = ann.excluded[0], second = ann.excluded[1]
        XCTAssertEqual(first.start, 4, accuracy: 0.05); XCTAssertEqual(first.end, 7, accuracy: 0.06)
        XCTAssertEqual(second.start, 13, accuracy: 0.05)
        // the AI's W (synthetic) is its action
        let steps = TimelineBuilder.build(frames: try RecordingIO.readFrames(r), events: try RecordingIO.readEvents(r), meta: meta, annotations: ann, rateHz: 20)
        XCTAssertTrue(steps.prefix(100).allSatisfy { $0.action.keys.contains("w") })
        // the correction is saved as it always was: never trimmed
        XCTAssertTrue(RecordingIO.readAnnotations(c).excluded.isEmpty, "corrections are never trimmed")
        XCTAssertTrue(try RecordingIO.readMeta(c).isCorrectionRun)

        // split the 30 s recording into parts of about 10 s
        RecordingSplitter.trashesOriginal = false
        let frames = try RecordingIO.readFrames(r)
        var o = SplitOptions(); o.minutes = 10.0 / 60; o.atQuietMoments = true
        let parts = try await RecordingSplitter.split(r, options: o)
        XCTAssertEqual(parts.count, 3)
        XCTAssertFalse(FileManager.default.fileExists(atPath: r.path), "the original is gone once the parts are saved")
        var totalFrames = 0, trimmed: [TimeRange] = [], offset = 0.0
        for (k, p) in parts.enumerated() {
            let m = try RecordingIO.readMeta(p)
            XCTAssertTrue(m.name.hasSuffix("\(k + 1) of 3"))
            let f = try RecordingIO.readFrames(p)
            XCTAssertEqual(f.first?.timeNs, 0)
            XCTAssertEqual(m.frameCount, f.count)
            let proxy = try ProxyReader(url: p.appendingPathComponent(RecordingPackage.proxy(size: 192)))
            XCTAssertEqual(proxy.frameCount, f.count, "training frames match the part")
            let video = try await AVURLAsset(url: p.appendingPathComponent(RecordingPackage.video)).load(.duration).seconds
            XCTAssertEqual(video, m.duration, accuracy: 0.6, "the video covers the part")
            XCTAssertGreaterThan(m.duration, 6); XCTAssertLessThan(m.duration, 14)
            totalFrames += f.count
            trimmed += RecordingIO.readAnnotations(p).excluded.map { var x = $0; x.start += offset; x.end += offset; return x }
            // held keys carry into each part
            let st = TimelineBuilder.build(frames: f, events: try RecordingIO.readEvents(p), meta: m, annotations: RecordingAnnotations(), rateHz: 20)
            XCTAssertTrue(st.prefix(10).allSatisfy { $0.action.keys.contains("w") }, "part \(k + 1) knows W is held")
            offset += Double(try RecordingIO.readFrames(parts[k]).last!.timeNs) / 1e9 + (k + 1 < parts.count ? 1.0 / 30 : 0)
        }
        XCTAssertEqual(totalFrames, frames.count, "no frame lost or doubled")
        XCTAssertEqual(trimmed.reduce(0) { $0 + $1.end - $1.start }, 6, accuracy: 0.15, "trimmed seconds are carried into the parts")
        XCTAssertEqual(trimmed.first { $0.start > 10 }?.start ?? 0, 13, accuracy: 0.1)
    }

    func testTrimJoinsExcludedRanges() {
        var a = RecordingAnnotations()
        var w = TrimWindow()
        XCTAssertEqual(w.secondsBefore, 1); XCTAssertEqual(w.mode, .before, "1 s before the press by default")
        var r = w.range(at: 10)
        a.exclude(from: r.start, to: r.end)
        XCTAssertEqual(a.excluded.map(\.start), [9]); XCTAssertEqual(a.excluded.map(\.end), [10])
        w.mode = .both; w.secondsAfter = 2
        r = w.range(at: 10.5)
        a.exclude(from: r.start, to: r.end)
        XCTAssertEqual(a.excluded.count, 1, "overlapping trims join")
        XCTAssertEqual(a.excluded[0].start, 9); XCTAssertEqual(a.excluded[0].end, 12.5)
        w.mode = .after
        XCTAssertEqual(w.range(at: 3).start, 3); XCTAssertEqual(w.range(at: 3).end, 5)
        // older annotations (with good / bad marks) still decode; the marks are dropped
        let old = #"{"segments":[],"excluded":[],"modelControlled":[],"feedback":[{"start":1,"end":2,"kind":"good","source":"key"}]}"#
        XCTAssertNoThrow(try JSONDecoder().decode(RecordingAnnotations.self, from: Data(old.utf8)))
    }

    func testSplitPlanBalancesParts() {
        XCTAssertEqual(SplitPlan.partCount(duration: 600, target: 120), 5)
        XCTAssertEqual(SplitPlan.partCount(duration: 150, target: 120), 1, "shorter than 1.5× stays whole")
        let cuts = SplitPlan.cuts(duration: 600, target: 120)
        XCTAssertEqual(cuts, [120, 240, 360, 480])
        // snapped to keyframes
        let snapped = SplitPlan.cuts(duration: 600, target: 120, snap: stride(from: 0.0, through: 600, by: 7).map { $0 })
        XCTAssertTrue(snapped.allSatisfy { Int($0) % 7 == 0 })
    }
}
