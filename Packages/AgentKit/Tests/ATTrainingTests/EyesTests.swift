@testable import ATCapture
@testable import ATCore
@testable import ATLanguage
@testable import ATModel
@testable import ATTraining
import MLX
import XCTest

final class EyesTests: XCTestCase {
    func testFeatureShapesAndTokens() {
        for kind in [VisionEncoderKind.dinov2Small, .dinov3Small] {
            let size = kind.patchSize * 8
            let e = ViTEyes(kind: kind, frameSize: size, tokens: 16, width: 64)
            let f = e.features(MLXArray.zeros([2, size, size, 3], dtype: .uint8))
            XCTAssertEqual(f.shape, [2, ViTEyes.cachedTokens, kind.width], "\(kind)")
            XCTAssertEqual(e.tokens(fromFeatures: f).shape, [2, 16, 64])
            XCTAssertEqual(ViTEyes(kind: kind, frameSize: size, tokens: 4, width: 64).tokens(fromFeatures: f).shape, [2, 4, 64])
            XCTAssertEqual(ViTEyes(kind: kind, frameSize: size, tokens: 1, width: 64).tokens(fromFeatures: f).shape, [2, 1, 64])
        }
    }

    func testDINOv3RopeTable() {
        let r = ViTEncoder.dinov3Rope(grid: 4, headDim: 64)
        XCTAssertEqual(r.sin.shape, [16, 64])
        let s = r.sin.asArray(Float.self), c = r.cos.asArray(Float.self)
        for i in stride(from: 0, to: s.count, by: 7) { XCTAssertEqual(s[i] * s[i] + c[i] * c[i], 1, accuracy: 1e-5) }
        // rotate-half layout: the second half repeats the first
        XCTAssertEqual(Array(s[0 ..< 32]), Array(s[32 ..< 64]))
        // the grid is symmetric around the centre: first and last cell have opposite angles
        XCTAssertEqual(s[0], -s[15 * 64], accuracy: 1e-5)
    }

    func testCacheRoundTripAndTrainingFromIt() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("eyes-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let size = 112
        let url = try ArenaRecorder.generate(mode: .chase, seconds: 4, rateHz: 30, proxySize: size, seed: 5, destination: dir, name: "c")
        let meta = try RecordingIO.readMeta(url)
        let eyes = ViTEyes(kind: .dinov2Small, frameSize: size, tokens: 4, width: 64)
        let proxy = url.appendingPathComponent(RecordingPackage.proxy(size: size))
        let out = try FeatureCache.ensure(proxy: proxy, recordingID: meta.id, name: "c", eyes: eyes, cacheRoot: dir) { _ in }
        let r = try FeatureReader(url: out)
        XCTAssertEqual(r.frames, try ProxyReader(url: proxy).frameCount)
        XCTAssertEqual(r.tokens, ViTEyes.cachedTokens)
        // the cached features equal a fresh encoding of the same frame
        let rd = try ProxyReader(url: proxy)
        var frame = Data(count: size * size * 3)
        try frame.withUnsafeMutableBytes { try rd.read(frame: 7, into: $0.baseAddress!) }
        let fresh = eyes.features(MLXArray(frame, [1, size, size, 3], dtype: .uint8)).asType(.float16)
        var cached = Data(count: r.frameBytes)
        cached.withUnsafeMutableBytes { r.read(frame: 7, into: $0.baseAddress!) }
        let diff = abs(fresh.asType(.float32) - MLXArray(cached, [1, r.tokens, r.width], dtype: .float16).asType(.float32)).max().item(Float.self)
        XCTAssertLessThan(diff, 1e-3)
        // a second call reuses the file
        let again = try FeatureCache.ensure(proxy: proxy, recordingID: meta.id, name: "c", eyes: eyes, cacheRoot: dir) { _ in XCTFail("rebuilt") }
        XCTAssertEqual(again, out)
        XCTAssertGreaterThan(FeatureCache.size(cacheRoot: dir), 0)
        try FeatureCache.clear(cacheRoot: dir)
        XCTAssertFalse(FileManager.default.fileExists(atPath: out.path))
    }
}
