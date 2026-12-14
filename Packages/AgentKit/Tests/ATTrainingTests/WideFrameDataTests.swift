@testable import ATCapture
@testable import ATCore
@testable import ATModel
@testable import ATTraining
import MLX
import XCTest

/// 16:9 pictures in training: the augmentation warp keeps labels in step on wide frames, wide
/// proxies are made from the video, and the feature cache encodes them.
final class WideFrameDataTests: XCTestCase {
    /// A point ends up where `Geometry.map` says after the warp, on a 64 × 36 picture.
    func testWarpGeometryOnWidePictures() {
        let W = 64, H = 36
        for (angle, scale, tx, ty) in [(Float(0.05), Float(1.04), Float(1.9), Float(-0.6)), (-0.05, 0.96, -1.9, 0.6)] {
            for (u, v) in [(0.2, 0.3), (0.75, 0.6), (0.5, 0.5)] {
                var px = [UInt8](repeating: 0, count: W * H * 3)
                let cx = Int(u * Double(W)), cy = Int(v * Double(H))
                for y in cy - 1 ... cy + 1 { for x in cx - 1 ... cx + 1 { for ch in 0 ..< 3 { px[(y * W + x) * 3 + ch] = 255 } } }
                let warped = Augmenter.warpUInt8(MLXArray(px, [1, H, W, 3]), angle: angle, scale: scale, tx: tx, ty: ty, final: true, dtype: .float32)
                XCTAssertEqual(warped.shape, [1, H, W, 3])
                let lum = warped[0, 0..., 0..., 0].asArray(Float.self)
                var sx = 0.0, sy = 0.0, w = 0.0
                for i in lum.indices where lum[i] > 0 { let f = Double(lum[i]); sx += f * Double(i % W); sy += f * Double(i / W); w += f }
                let g = Augmenter.Geometry(angle: angle, scale: scale, tx: tx, ty: ty, width: W, height: H)
                let (mu, mv) = g.map((Double(cx) + 0.5) / Double(W), (Double(cy) + 0.5) / Double(H))
                XCTAssertEqual(sx / w + 0.5, mu * Double(W), accuracy: 0.6)
                XCTAssertEqual(sy / w + 0.5, mv * Double(H), accuracy: 0.6)
            }
        }
    }

    /// The whole augmentation pass keeps the wide shape (blur and colour included).
    func testAugmenterKeepsWideShape() {
        let a = Augmenter(Augmentation.allCases, strength: 1)
        let (out, _) = a.augment(MLXArray.zeros([4, 36, 64, 3], dtype: .uint8), dtype: .float32)
        XCTAssertEqual(out.shape, [4, 36, 64, 3])
    }

    func testWideProxyAndFeatureCache() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("wide-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let url = try ArenaRecorder.generate(mode: .drive, seconds: 3, rateHz: 30, proxySize: 64, seed: 9, destination: dir, name: "d")
        let meta = try RecordingIO.readMeta(url)
        var a = PolicyArchitecture()
        a.encoder = .dinov2Small; a.frameSize = 112; a.frameAspect = .wide
        XCTAssertEqual(a.frameHeight, 70)
        // made into the cache, never into the recording
        let proxy = try DatasetBuilder.proxyURL(for: url, meta: meta, width: a.frameWidth, height: a.frameHeight, cacheRoot: dir) { _ in }
        XCTAssertFalse(proxy.path.hasPrefix(url.path))
        XCTAssertEqual(proxy.lastPathComponent, "proxy-112x70.atproxy")
        let rd = try ProxyReader(url: proxy)
        XCTAssertEqual(rd.width, 112); XCTAssertEqual(rd.height, 70)
        XCTAssertGreaterThan(rd.frameCount, 60)
        let eyes = ViTEyes(kind: .dinov2Small, frameSize: a.frameWidth, frameHeight: a.frameHeight, tokens: 4, width: 32)
        let out = try FeatureCache.ensure(proxy: proxy, recordingID: meta.id, name: "d", eyes: eyes, cacheRoot: dir) { _ in }
        XCTAssertTrue(out.path.contains("112x70"))
        XCTAssertEqual(try FeatureReader(url: out).frames, rd.frameCount)
        // a square model's eyes refuse the wide frames
        let square = ViTEyes(kind: .dinov2Small, frameSize: 112, tokens: 4, width: 32)
        XCTAssertThrowsError(try FeatureCache.ensure(proxy: proxy, recordingID: meta.id, name: "d", eyes: square, cacheRoot: dir) { _ in })
    }
}

/// Arena recordings: the video lines up with frames.bin and the proxy (the encoder once read a
/// reused pixel buffer late, so the video ran ~5 frames ahead and anything trained on frames rebuilt
/// from it saw the future).
final class ArenaVideoAlignmentTests: XCTestCase {
    func testRebuiltFramesMatchTheProxy() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("align-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let url = try ArenaRecorder.generate(mode: .jump, seconds: 6, rateHz: 30, proxySize: 64, seed: 4, destination: dir, name: "j")
        let own = try ProxyReader(url: url.appendingPathComponent(RecordingPackage.proxy(size: 64)))
        let tmp = dir.appendingPathComponent("rebuilt.atproxy")
        try ProxyBuilder.build(recording: url, size: 64, to: tmp)
        let rebuilt = try ProxyReader(url: tmp)
        XCTAssertEqual(own.frameCount, rebuilt.frameCount)
        func diff(_ i: Int, _ j: Int) throws -> Double {
            let a = [UInt8](try own.frame(i)), b = [UInt8](try rebuilt.frame(j))
            return zip(a, b).reduce(0.0) { $0 + abs(Double($1.0) - Double($1.1)) } / Double(a.count)
        }
        var aligned = 0, checked = 0
        for i in stride(from: 40, to: own.frameCount - 8, by: 10) {
            let same = try diff(i, i)
            let best = try (-5 ... 5).map { try diff(i, i + $0) }.min()!
            checked += 1
            if same <= best + 0.5 { aligned += 1 }
        }
        XCTAssertGreaterThanOrEqual(aligned, checked - 1, "rebuilt frames should line up with the proxy (\(aligned) of \(checked))")
    }
}
