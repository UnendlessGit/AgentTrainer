import Foundation

/// Which seconds a Trim press covers: the last few, the next few, or both. Trimmed seconds are
/// saved in the recording as excluded (training skips them; you can change them in the Library).
public struct TrimWindow: Codable, Hashable, Sendable {
    public enum Mode: String, Codable, Sendable, CaseIterable {
        case before, after, both
        public var label: String {
            switch self {
            case .before: "Last seconds"
            case .after: "Next seconds"
            case .both: "Both"
            }
        }
    }

    public var mode = Mode.before
    /// Seconds before the press (`before`, `both`).
    public var secondsBefore = 1.0
    /// Seconds after the press (`after`, `both`).
    public var secondsAfter = 1.0
    public init() {}

    /// Seconds covered before and after the press.
    public var before: Double { mode == .after ? 0 : max(0, secondsBefore) }
    public var after: Double { mode == .before ? 0 : max(0, secondsAfter) }

    /// The range a press at `t` covers.
    public func range(at t: Double) -> (start: Double, end: Double) { (max(0, t - before), t + after) }

    /// "the last 1 s", "the next 2 s", "1 s before and 1 s after".
    public var description: String {
        func s(_ v: Double) -> String { v == v.rounded() ? "\(Int(v)) s" : String(format: "%.1f s", v) }
        switch mode {
        case .before: return "the last \(s(secondsBefore))"
        case .after: return "the next \(s(secondsAfter))"
        case .both: return "\(s(secondsBefore)) before and \(s(secondsAfter)) after"
        }
    }

    public init(from d: Decoder) throws {
        let c = try d.container(keyedBy: CodingKeys.self)
        let x = TrimWindow()
        mode = (try? c.decodeIfPresent(Mode.self, forKey: .mode)) ?? x.mode
        secondsBefore = (try? c.decodeIfPresent(Double.self, forKey: .secondsBefore)) ?? x.secondsBefore
        secondsAfter = (try? c.decodeIfPresent(Double.self, forKey: .secondsAfter)) ?? x.secondsAfter
    }
    enum CodingKeys: String, CodingKey { case mode, secondsBefore, secondsAfter }
}

extension RecordingAnnotations {
    /// Excludes `start…end` from training, joined with any excluded range it overlaps or touches.
    public mutating func exclude(from start: Double, to end: Double, joinGap: Double = 0.05) {
        guard end > start else { return }
        var merged = TimeRange(start: start, end: end)
        let touching = excluded.filter { $0.start <= end + joinGap && $0.end >= start - joinGap }
        for t in touching { merged.start = min(merged.start, t.start); merged.end = max(merged.end, t.end) }
        let ids = Set(touching.map(\.id))
        excluded.removeAll { ids.contains($0.id) }
        if let first = touching.first { merged.id = first.id }
        excluded.append(merged)
        excluded.sort { $0.start < $1.start }
    }
}
