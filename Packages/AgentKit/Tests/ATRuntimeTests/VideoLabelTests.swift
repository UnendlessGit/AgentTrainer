@testable import ATCapture
@testable import ATCore
@testable import ATModel
@testable import ATRuntime
import Foundation
import MLX
import XCTest

/// Videos without input: import, then a labeller's guesses become the inputs training reads.
final class VideoLabelTests: XCTestCase {
    func testImportThenLabel() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("video-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        // a "gameplay video": an arena recording's video file on its own
        let rec = try ArenaRecorder.generate(mode: .drive, seconds: 4, rateHz: 30, proxySize: 64, seed: 3, destination: dir, name: "src")
        let movie = dir.appendingPathComponent("clip.mov")
        try FileManager.default.copyItem(at: rec.appendingPathComponent(RecordingPackage.video), to: movie)
        let library = dir.appendingPathComponent("lib")
        try FileManager.default.createDirectory(at: library, withIntermediateDirectories: true)

        let pkg = try VideoImporter.importVideo(movie, into: library)
        var meta = try RecordingIO.readMeta(pkg)
        XCTAssertTrue(meta.isVideoOnly)
        XCTAssertEqual(meta.frameCount, try RecordingIO.readFrames(rec).count)
        XCTAssertEqual(meta.captureWidth, 480)
        XCTAssertNil(try RecordingIO.readTrainingEvents(pkg, meta: meta), "unlabelled videos have nothing to train on")
        // each step sees the same frame as in the original recording (not the one before)
        let importedSteps = TimelineBuilder.build(frames: try RecordingIO.readFrames(pkg), events: [], meta: meta, annotations: RecordingAnnotations(), rateHz: 30)
        let om = try RecordingIO.readMeta(rec)
        let originalSteps = TimelineBuilder.build(frames: try RecordingIO.readFrames(rec), events: [], meta: om, annotations: RecordingAnnotations(), rateHz: 30)
        XCTAssertEqual(Array(importedSteps.prefix(100).map(\.frameIndex)), Array(originalSteps.prefix(100).map(\.frameIndex)))

        // a labeller (untrained: this checks the pipeline, not the guesses)
        var a = PolicyArchitecture()
        a.width = 64; a.layers = 1; a.heads = 1; a.kvHeads = 1; a.decoderHeads = 1; a.decoderLayers = 1
        a.frameSize = 32; a.stepRateHz = 10; a.hands = .plans; a.pastActions = .off; a.labelDelaySeconds = 0.2
        XCTAssertTrue(a.isLabeller)
        XCTAssertEqual(a.labelDelaySteps, 2)
        let def = ModelDefinition(name: "labeller", initialization: .blank, architecture: a, actions: .gameDefault, training: TrainingHyperparameters())
        let modelURL = dir.appendingPathComponent("labeller.atmodel")
        try ModelPackage.write(def, to: modelURL)
        let ck = modelURL.appendingPathComponent(ModelPackage.checkpoints).appendingPathComponent("step-0000001")
        try FileManager.default.createDirectory(at: ck, withIntermediateDirectories: true)
        try PolicyModel(architecture: a, actions: .gameDefault).saveWeights(to: ck.appendingPathComponent(ModelPackage.weights))

        let r = try PseudoLabeller.label(recording: pkg, modelURL: modelURL, cacheRoot: dir.appendingPathComponent("cache"))
        XCTAssertGreaterThan(r.steps, 30)
        meta = try RecordingIO.readMeta(pkg)
        XCTAssertEqual(meta.pseudoLabels?.modelName, "labeller")
        XCTAssertNotNil(try RecordingIO.readTrainingEvents(pkg, meta: meta))
        // the source video was only read
        XCTAssertTrue(FileManager.default.fileExists(atPath: movie.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: movie.deletingLastPathComponent().appendingPathComponent(RecordingPackage.pseudoEvents).path))
    }
}
