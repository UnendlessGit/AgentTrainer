import Foundation

/// Cutting long recordings into several shorter ones (Record tab, the AI's recordings in Run, and
/// the Library's "Split into parts").
public struct SplitOptions: Codable, Hashable, Sendable {
    public var enabled = false
    /// About how long each part is.
    public var minutes = 2.0
    /// Cut where little is happening (no keys changing, the mouse still) near each planned cut,
    /// instead of exactly on the minute.
    public var atQuietMoments = true
    public init() {}

    public init(from d: Decoder) throws {
        let c = try d.container(keyedBy: CodingKeys.self)
        let x = SplitOptions()
        enabled = (try? c.decodeIfPresent(Bool.self, forKey: .enabled)) ?? x.enabled
        minutes = (try? c.decodeIfPresent(Double.self, forKey: .minutes)) ?? x.minutes
        atQuietMoments = (try? c.decodeIfPresent(Bool.self, forKey: .atQuietMoments)) ?? x.atQuietMoments
    }
    enum CodingKeys: String, CodingKey { case enabled, minutes, atQuietMoments }

    /// How many parts a recording of `seconds` becomes (1 = left whole).
    public func parts(forSeconds seconds: Double) -> Int { SplitPlan.partCount(duration: seconds, target: minutes * 60) }
}

/// Where to cut a recording.
public enum SplitPlan {
    /// Parts of about `target` seconds, all the same length; a recording shorter than 1.5 × target stays whole.
    public static func partCount(duration: Double, target: Double) -> Int {
        guard target > 0, duration >= target * 1.5 else { return 1 }
        return max(1, Int((duration / target).rounded()))
    }

    /// Cut times (seconds, ascending, without 0 and the end). With `steps` (the recording's input at
    /// 10 decisions a second) each cut moves to the quietest moment within a window around its
    /// planned time: no keys going down or up, the mouse still. `snap` (ascending times, e.g. the
    /// video's keyframes) then moves each cut to the nearest allowed time.
    public static func cuts(duration: Double, target: Double, steps: [TimelineStep]? = nil, snap: [Double]? = nil) -> [Double] {
        let n = partCount(duration: duration, target: target)
        guard n > 1 else { return [] }
        let part = duration / Double(n)
        var out: [Double] = []
        let activity = steps.map(Self.activity)
        let rate = 10.0
        for i in 1 ..< n {
            var t = part * Double(i)
            if let a = activity, !a.isEmpty {
                let reach = min(part * 0.15, 20)
                let lo = max(0, Int(((t - reach) * rate).rounded())), hi = min(a.count - 1, Int(((t + reach) * rate).rounded()))
                if hi > lo {
                    // the quietest second; ties go to the one nearest the planned time
                    var best = lo, bestScore = Double.infinity
                    for j in lo ... hi {
                        let w = (max(0, j - 5) ... min(a.count - 1, j + 5)).reduce(0.0) { $0 + a[$1] }
                        let score = w + abs(Double(j) / rate - t) / max(reach, 1) * 0.5
                        if score < bestScore { bestScore = score; best = j }
                    }
                    t = Double(best) / rate
                }
            }
            if let s = snap, !s.isEmpty, let near = s.min(by: { abs($0 - t) < abs($1 - t) }) { t = near }
            // keep every part at least a third of the planned length
            let floor = (out.last ?? 0) + part / 3
            if t > floor, t < duration - part / 3 { out.append(t) }
        }
        return out
    }

    /// How much is going on at each step: keys or buttons going down or up, plus mouse movement.
    static func activity(_ steps: [TimelineStep]) -> [Double] {
        var out: [Double] = []
        out.reserveCapacity(steps.count)
        var prevKeys = Set<String>(), prevButtons = Set<PointerEvent>()
        for s in steps {
            let changes = Double(s.action.keys.symmetricDifference(prevKeys).count + s.action.pointer.symmetricDifference(prevButtons).count)
            let move = min(1, (abs(s.action.dx) + abs(s.action.dy)) / 20)
            out.append(changes + move)
            prevKeys = s.action.keys; prevButtons = s.action.pointer
        }
        return out
    }

    /// The part of a recording's annotations between `start` and `end`, moved to start at zero.
    public static func annotations(_ a: RecordingAnnotations, from start: Double, to end: Double) -> RecordingAnnotations {
        func clip(_ r: TimeRange) -> TimeRange? {
            let s = max(r.start, start), e = min(r.end, end)
            return e - s > 0.01 ? TimeRange(start: s - start, end: e - start) : nil
        }
        var out = RecordingAnnotations()
        out.excluded = a.excluded.compactMap(clip)
        out.modelControlled = a.modelControlled.compactMap(clip)
        out.segments = a.segments.compactMap { seg in
            let s = max(seg.start, start), e = min(seg.end, end)
            guard e - s > 0.01 else { return nil }
            var x = seg
            x.id = UUID()
            x.start = s - start
            // an instruction for the whole recording stays one for the whole part
            x.end = seg.source == .task ? max(e - start, seg.end - start) : e - start
            return x
        }
        out.feedback = a.feedback.compactMap { f in
            let s = max(f.start, start), e = min(f.end, end)
            guard e - s > 0.01 else { return nil }
            var x = f
            x.id = UUID()
            x.start = s - start; x.end = e - start
            x.at = f.at.map { $0 - start }
            return x
        }
        return out
    }
}
