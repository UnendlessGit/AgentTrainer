import Foundation

/// A stretch of a recording marked good (rewarded) or bad (punished): with the reward / punish
/// shortcuts while recording, painted in the Library, or written by Auto Label from your rules.
/// The Judge learns from these, and Behaviour Training leaves bad moments out. Correction
/// recordings are never marked automatically.
public struct FeedbackMark: Codable, Hashable, Sendable, Identifiable {
    public enum Kind: String, Codable, Sendable, CaseIterable {
        case good, bad
        public var sign: Float { self == .good ? 1 : -1 }
        public var opposite: Kind { self == .good ? .bad : .good }
    }

    public enum Source: String, Codable, Sendable {
        /// The reward / punish shortcut while recording.
        case key
        /// Painted in the Library.
        case painted
        /// Auto Label, from your written rules.
        case auto
    }

    public var id = UUID()
    public var start: Double
    public var end: Double
    public var kind: Kind
    public var source: Source
    /// When the shortcut was pressed (key marks).
    public var at: Double?
    /// What Auto Label saw (auto marks).
    public var note: String?

    public init(start: Double, end: Double, kind: Kind, source: Source, at: Double? = nil, note: String? = nil) {
        self.start = start; self.end = end; self.kind = kind; self.source = source; self.at = at; self.note = note
    }

    public var duration: Double { end - start }
    public func contains(_ t: Double) -> Bool { t >= start && t < end }
}

/// Which seconds a reward or punish press covers: the last few, the next few, or both.
public struct FeedbackWindow: Codable, Hashable, Sendable {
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
    public var secondsBefore = 3.0
    /// Seconds after the press (`after`, `both`).
    public var secondsAfter = 2.0
    public init() {}

    /// Seconds covered before and after the press.
    public var before: Double { mode == .after ? 0 : max(0, secondsBefore) }
    public var after: Double { mode == .before ? 0.05 : max(0.05, secondsAfter) }

    /// The range a press at `t` covers.
    public func range(at t: Double) -> (start: Double, end: Double) { (max(0, t - before), t + after) }

    /// "the last 3 s", "the next 2 s", "3 s before and 2 s after".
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
        let x = FeedbackWindow()
        mode = (try? c.decodeIfPresent(Mode.self, forKey: .mode)) ?? x.mode
        secondsBefore = (try? c.decodeIfPresent(Double.self, forKey: .secondsBefore)) ?? x.secondsBefore
        secondsAfter = (try? c.decodeIfPresent(Double.self, forKey: .secondsAfter)) ?? x.secondsAfter
    }
    enum CodingKeys: String, CodingKey { case mode, secondsBefore, secondsAfter }
}

extension RecordingAnnotations {
    /// Good or bad at `t` (nil = neutral). The mark added last wins where they overlap.
    public func feedback(at t: Double) -> FeedbackMark.Kind? {
        feedback.last { $0.contains(t) }?.kind
    }

    /// Adds a mark the way painting works: it replaces the opposite kind where they overlap and
    /// joins marks of the same kind it touches. Returns the mark as stored (possibly widened).
    @discardableResult
    public mutating func addFeedback(_ m: FeedbackMark, joinGap: Double = 0.05) -> FeedbackMark {
        guard m.end > m.start else { return m }
        // cut the opposite kind out of the new range
        clearFeedback(from: m.start, to: m.end, kind: m.kind.opposite)
        // join the same kind it touches
        var merged = m
        let touching = feedback.filter { $0.kind == m.kind && $0.start <= m.end + joinGap && $0.end >= m.start - joinGap }
        for t in touching {
            merged.start = min(merged.start, t.start)
            merged.end = max(merged.end, t.end)
            // a painted or keyed mark keeps that source over an automatic one
            if t.source != .auto, merged.source == .auto { merged.source = t.source }
        }
        let ids = Set(touching.map(\.id))
        feedback.removeAll { ids.contains($0.id) }
        if let first = touching.first { merged.id = first.id }
        feedback.append(merged)
        feedback.sort { $0.start < $1.start }
        return merged
    }

    /// Removes marks (of one kind, or any) between `start` and `end`, splitting marks that run past either end.
    public mutating func clearFeedback(from start: Double, to end: Double, kind: FeedbackMark.Kind? = nil) {
        guard end > start else { return }
        var out: [FeedbackMark] = []
        for f in feedback {
            guard kind == nil || f.kind == kind, f.end > start, f.start < end else { out.append(f); continue }
            if f.start < start - 0.02 { var a = f; a.id = UUID(); a.end = start; out.append(a) }
            if f.end > end + 0.02 { var b = f; b.id = UUID(); b.start = end; out.append(b) }
        }
        feedback = out.sorted { $0.start < $1.start }
    }

    /// Seconds marked good and bad.
    public var feedbackSeconds: (good: Double, bad: Double) {
        feedback.reduce(into: (good: 0.0, bad: 0.0)) { acc, f in
            if f.kind == .good { acc.good += f.duration } else { acc.bad += f.duration }
        }
    }
}
