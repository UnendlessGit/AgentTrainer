import ATCore
import ATModel
import CoreGraphics
import Foundation

/// The inside view while the model runs (see `RuntimeOptions.insight`).
public struct InsightSettings: Sendable {
    public var heatmap = InsightHeatmapMode.decision
    public var intents = true
    public var memory = true
    /// The model's mind map, for the live dot (nil = no map).
    public var mindMap: MindMap?
    /// Inside-view updates per second (each costs a few ms; per-action maps refresh one action per update).
    public var updatesPerSecond = 10.0
    public init() {}
}

/// One inside-view update, published a few times a second.
public struct InsightFrame: @unchecked Sendable {
    public var insight: Insight
    /// The exact picture the model saw for this step (heatmaps line up with it).
    public var vision: CGImage?
    /// Where the decision state lands on the mind map.
    public var mind: (x: Float, y: Float)?
    /// The past moment it relies on most (seconds ago) and what it looked like.
    public var peakSecondsAgo: Double?
    public var peakImage: CGImage?
}

/// Small copies of the last frames, so the memory strip can show the moment the model leans on.
final class FrameHistory {
    private var frames: [Data?]
    private var head = 0
    let side = 56
    private let source: Int, sourceHeight: Int

    init(capacity: Int, source: Int, sourceHeight: Int? = nil) {
        frames = Array(repeating: nil, count: max(1, capacity))
        self.source = source
        self.sourceHeight = sourceHeight ?? source
    }

    func push(_ rgb: Data) {
        var small = Data(count: side * side * 3)
        rgb.withUnsafeBytes { s in
            small.withUnsafeMutableBytes { d in
                let sp = s.bindMemory(to: UInt8.self), dp = d.bindMemory(to: UInt8.self)
                guard sp.count >= source * sourceHeight * 3 else { return }
                for y in 0 ..< side {
                    let sy = y * sourceHeight / side
                    for x in 0 ..< side {
                        let sx = x * source / side
                        for c in 0 ..< 3 { dp[(y * side + x) * 3 + c] = sp[(sy * source + sx) * 3 + c] }
                    }
                }
            }
        }
        head = (head + 1) % frames.count
        frames[head] = small
    }

    /// The frame `age` steps ago (0 = latest).
    func image(age: Int) -> CGImage? {
        guard age >= 0, age < frames.count, let d = frames[(head - age + frames.count) % frames.count],
              let provider = CGDataProvider(data: d as CFData) else { return nil }
        return CGImage(width: side, height: side, bitsPerComponent: 8, bitsPerPixel: 24, bytesPerRow: side * 3,
                       space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGBitmapInfo(rawValue: 0), provider: provider,
                       decode: nil, shouldInterpolate: true, intent: .defaultIntent)
    }
}

extension InsightSettings {
    /// The stepper request for the `n`-th inside-view update.
    func request(update n: Int) -> InsightRequest {
        var r = InsightRequest()
        r.intents = intents || heatmap == .perAction
        r.memory = memory
        r.state = mindMap != nil
        switch heatmap {
        case .decision: r.heatmap = .decision
        case .encoding: r.heatmap = .encoding
        case .perAction:
            // one action's map per update, in turn: each update costs a single backward pass
            r.perAction = true
            r.actionSlice = n
        case .off: break
        }
        return r
    }
}
