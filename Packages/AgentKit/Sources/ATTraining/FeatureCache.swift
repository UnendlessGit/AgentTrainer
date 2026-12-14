import ATCore
import ATModel
import Foundation
import MLX

/// Frozen-encoder features for every frame of a recording's proxy, in the Cache folder (never inside
/// the recording): `Cache/features/<encoder>-<size>/<recording id>.atfeat`. Training a model with
/// pretrained ViT eyes reads these instead of decoding and encoding frames, so each recording is
/// encoded once, whatever the number of epochs, models or runs. Settings › Storage › Clear Cache
/// removes them; they are rebuilt the next time they're needed.
///
/// Format: "ATF1", then frames, tokens, width (UInt32 little endian), then frames × tokens × width
/// fp16 values.
public enum FeatureCache {
    public static let folder = "features"

    /// Bumped whenever cached features would differ from what the encoder computes live.
    static let version = 2

    public static func url(cacheRoot: URL, recordingID: UUID, kind: VisionEncoderKind, width: Int, height: Int) -> URL {
        cacheRoot.appendingPathComponent(folder).appendingPathComponent("\(kind.rawValue)-\(width)x\(height)-v\(version)")
            .appendingPathComponent("\(recordingID.uuidString).atfeat")
    }

    /// The cache file for a recording, built from its proxy if missing or incomplete.
    static func ensure(proxy: URL, recordingID: UUID, name: String, eyes: ViTEyes, cacheRoot: URL, log: (String) -> Void) throws -> URL {
        let out = url(cacheRoot: cacheRoot, recordingID: recordingID, kind: eyes.kind, width: eyes.frameSize, height: eyes.frameHeight)
        let reader = try ProxyReader(url: proxy)
        guard reader.width == eyes.frameSize, reader.height == eyes.frameHeight else {
            throw ProxyFileError.io("frames are \(reader.width)×\(reader.height), the eyes need \(eyes.frameSize)×\(eyes.frameHeight)")
        }
        if let r = try? FeatureReader(url: out), r.frames == reader.frameCount { return out }
        log("Encoding \(name) with \(eyes.kind.label) (once; kept in the cache)…")
        try FileManager.default.createDirectory(at: out.deletingLastPathComponent(), withIntermediateDirectories: true)
        let tmp = out.appendingPathExtension("part")
        FileManager.default.createFile(atPath: tmp.path, contents: nil)
        let h = try FileHandle(forWritingTo: tmp)
        defer { try? h.close() }
        let W = reader.width, H = reader.height, fb = W * H * 3, tokens = ViTEyes.cachedTokens, width = eyes.kind.width
        var header = Data("ATF1".utf8)
        for v in [UInt32(reader.frameCount), UInt32(tokens), UInt32(width)] { withUnsafeBytes(of: v.littleEndian) { header.append(contentsOf: $0) } }
        try h.write(contentsOf: header)
        let batch = 64
        var i = 0
        while i < reader.frameCount {
            let n = min(batch, reader.frameCount - i)
            var frames = Data(count: n * fb)
            try frames.withUnsafeMutableBytes { buf in
                for k in 0 ..< n { try reader.read(frame: i + k, into: buf.baseAddress! + k * fb) }
            }
            let f = eyes.features(MLXArray(frames, [n, H, W, 3], dtype: .uint8)).asType(.float16)
            eval(f)
            try h.write(contentsOf: f.asData(access: .copy).data)
            i += n
        }
        try h.close()
        try? FileManager.default.removeItem(at: out)
        try FileManager.default.moveItem(at: tmp, to: out)
        return out
    }

    /// Total size of the cache (features and proxies at other sizes), for Settings › Storage.
    public static func size(cacheRoot: URL) -> Int64 {
        var total: Int64 = 0
        for sub in [folder, "proxies"] {
            let dir = cacheRoot.appendingPathComponent(sub)
            guard let e = FileManager.default.enumerator(at: dir, includingPropertiesForKeys: [.fileSizeKey]) else { continue }
            for case let u as URL in e { total += Int64((try? u.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0) }
        }
        return total
    }

    /// Deletes the feature cache and the proxies made at other sizes (rebuilt when needed).
    public static func clear(cacheRoot: URL) throws {
        for sub in [folder, "proxies"] {
            let dir = cacheRoot.appendingPathComponent(sub)
            if FileManager.default.fileExists(atPath: dir.path) { try FileManager.default.removeItem(at: dir) }
        }
    }
}

/// Reads frames of a feature cache file.
final class FeatureReader {
    let frames: Int, tokens: Int, width: Int
    private let data: Data
    private static let headerSize = 16

    init(url: URL) throws {
        let d = try Data(contentsOf: url, options: .alwaysMapped)
        guard d.count >= Self.headerSize, d.prefix(4) == Data("ATF1".utf8) else { throw ProxyFileError.io("not a feature cache file") }
        func u32(_ o: Int) -> Int { Int(d.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: o, as: UInt32.self) }.littleEndian) }
        data = d
        frames = u32(4); tokens = u32(8); width = u32(12)
        guard data.count == Self.headerSize + frames * tokens * width * 2 else { throw ProxyFileError.io("incomplete feature cache file") }
    }

    var frameBytes: Int { tokens * width * 2 }

    /// Copies frame `i`'s features (fp16) into `dst`.
    func read(frame i: Int, into dst: UnsafeMutableRawPointer) {
        let o = Self.headerSize + min(max(0, i), frames - 1) * frameBytes
        data.withUnsafeBytes { src in dst.copyMemory(from: src.baseAddress! + o, byteCount: frameBytes) }
    }
}
