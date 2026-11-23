import ATCore
import CoreGraphics
import Foundation
import ImageIO

/// atctl rlbar <image.png>... — finds and decodes an AgentTrainerEnv data bar in screenshots.
enum RLBarCommand {
    static func run(_ paths: [String]) {
        for path in paths {
            guard let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil),
                  let image = CGImageSourceCreateImageAtIndex(src, 0, nil) else { print("\(path): not an image"); continue }
            let w = image.width, h = image.height
            var px = [UInt8](repeating: 0, count: w * h * 4)
            px.withUnsafeMutableBytes { b in
                let ctx = CGContext(data: b.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4, space: CGColorSpaceCreateDeviceRGB(),
                                    bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)!
                ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
            }
            let t0 = Date()
            let found = px.withUnsafeBytes { b in RLBar.find(LumaFrame(base: b.baseAddress!, width: w, height: h, bytesPerRow: w * 4)) }
            let ms = Date().timeIntervalSince(t0) * 1000
            guard let (f, g) = found else { print("\(path) (\(w)x\(h)): no bar found (\(String(format: "%.1f", ms)) ms)"); continue }
            print(String(format: "%@ (%dx%d): bar at y %.0f, %d columns of %.2f px, found in %.1f ms", path, w, h, g.bottom, g.columns, g.cell, ms))
            print("  state \(f.state) \(f.endReason.label) episode \(f.episode) frame \(f.counter) reward \(f.reward) time left \(f.timeLeft.map { String($0) } ?? "-") / \(f.timeLimit.map { String($0) } ?? "-")")
            print("  schema \(String(f.schemaHash, radix: 16)) chunk \(f.chunkIndex + 1)/\(f.chunkCount), \(f.values.count) inputs: " + f.values.map { String(format: "%.3f", $0) }.joined(separator: " "))
            print("  mask rect \(f.rect)")
        }
    }
}
