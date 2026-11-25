import ATCore
import AVFoundation
import Foundation
import MLX
import MLXLMCommon

/// The labeller's verdict on one clip, judged against the person's rules.
public struct FeedbackAnswer: Equatable, Sendable {
    public var observation: String
    public var verdict: FeedbackMark.Kind?
    /// Seconds from the clip's start.
    public var from: Double
    public var to: Double
    public var reason: String
}

/// Prompts for marking good and bad moments from rules the person wrote.
public enum FeedbackPrompts {
    public static let system = """
    You review gameplay screen recordings for AgentTrainer. The person wrote rules for what counts as \
    good and bad play. For each clip, decide whether something the rules call good or bad clearly \
    happens in it, and when. These marks become rewards and punishments for an AI that learns to play, \
    so a wrong mark teaches it the wrong thing: when in doubt, answer neutral. Most clips are neutral.
    Judge only what is clearly visible in the video (and the input log). Never guess.
    Reply with JSON only.
    """

    public static func prompt(clip: LabelWindow, recordingName: String, app: String?, rules: String, inputLog: String) -> String {
        var p = "Clip: \(f(clip.start))–\(f(clip.end)) s of the recording “\(recordingName)”"
        if let app, !app.isEmpty { p += ", captured from \(app)" }
        p += ". The video above is this clip, \(f(clip.duration)) s long.\n"
        p += "\nThe person's rules (follow them exactly):\n\(rules.trimmingCharacters(in: .whitespacesAndNewlines))\n"
        p += "\nInput log (seconds from the start of this clip):\n\(inputLog)\n"
        p += """

        Reply with this JSON:
        {
          "observation": "1 sentence: what happens in the clip",
          "verdict": "good", "bad" or "neutral",
          "from": seconds from the start of the clip where the good or bad moment begins (0 when neutral),
          "to": seconds where it ends (0 when neutral),
          "reason": "which rule it matches and what shows it (empty when neutral)"
        }
        """
        return p
    }

    public static func parse(_ text: String, clipDuration: Double) -> FeedbackAnswer? {
        guard let o = LabelPrompts.jsonObject(text) else { return nil }
        let v = (o["verdict"] as? String ?? "").lowercased().trimmingCharacters(in: .whitespaces)
        let kind: FeedbackMark.Kind? = v.hasPrefix("good") ? .good : v.hasPrefix("bad") ? .bad : nil
        func num(_ k: String) -> Double? { (o[k] as? Double) ?? (o[k] as? Int).map(Double.init) ?? (o[k] as? String).flatMap(Double.init) }
        var from = max(0, min(clipDuration, num("from") ?? 0)), to = max(0, min(clipDuration, num("to") ?? clipDuration))
        if to - from < 0.5 { from = max(0, (from + to) / 2 - 1); to = min(clipDuration, from + 2) }
        if kind != nil, to <= from { from = 0; to = clipDuration }
        return FeedbackAnswer(observation: (o["observation"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines),
                              verdict: kind, from: from, to: to,
                              reason: (o["reason"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines))
    }

    static func f(_ x: Double) -> String { String(format: "%.1f", x) }
}

extension AutoLabeler {
    /// Marks good and bad moments in one recording from the person's rules (`request.feedbackRules`),
    /// clip by clip (about 5 s each). `onMark` receives each mark as soon as it's made.
    @discardableResult
    public func markFeedback(recording url: URL, request: AutoLabelRequest,
                             shouldStop: @escaping () -> Bool = { false },
                             progress: (Progress) -> Void = { _ in },
                             onMark: (FeedbackMark) -> Void = { _ in }) throws -> [FeedbackMark] {
        let rules = request.feedbackRules ?? ""
        let meta = try RecordingIO.readMeta(url)
        let frames = try RecordingIO.readFrames(url), events = try RecordingIO.readEvents(url)
        let ann = RecordingIO.readAnnotations(url)
        let steps = TimelineBuilder.build(frames: frames, events: events, meta: meta, annotations: RecordingAnnotations(), rateHz: Int(LabelPlanner.rate))
        let windows = LabelPlanner.windows(steps: steps, duration: meta.duration, target: 5, skip: ann.excluded)
        let asset = AVURLAsset(url: url.appendingPathComponent(RecordingPackage.video))
        var out: [FeedbackMark] = []
        let total = windows.reduce(0) { $0 + $1.duration }
        var done = 0.0
        for (n, w) in windows.enumerated() {
            if shouldStop() { break }
            progress(Progress(fraction: done / max(total, 0.01), status: "\(meta.name) · clip \(n + 1) of \(windows.count)"))
            let clipSteps = steps.filter { $0.time >= w.start && $0.time < w.end }
            let log = LabelPlanner.inputLog(clipSteps, from: w.start, aiControlled: ann.modelControlled)
            // a little more motion than for instructions: what happens matters, not just where
            let video = try clip(asset, w, fps: max(request.framesPerSecond, 3))
            guard !video.isEmpty else { done += w.duration; continue }
            let session = makeSession(system: FeedbackPrompts.system, maxPixels: request.maxPixels, fps: max(request.framesPerSecond, 3))
            let prompt = FeedbackPrompts.prompt(clip: w, recordingName: meta.name, app: meta.target.appName, rules: rules, inputLog: log)
            var answer = FeedbackPrompts.parse(try ask(session, prompt, videos: [.frames(video)], maxTokens: 200, temperature: 0.1, shouldStop: shouldStop), clipDuration: w.duration)
            if answer == nil, !shouldStop() {
                let retry = try ask(session, "That wasn't valid JSON in the requested shape. Reply again with only the JSON object.", maxTokens: 200, temperature: 0.2, shouldStop: shouldStop)
                answer = FeedbackPrompts.parse(retry, clipDuration: w.duration)
            }
            if shouldStop() { break }
            if let a = answer, let kind = a.verdict {
                let note = [a.reason, a.observation].first { !$0.isEmpty }
                let m = FeedbackMark(start: w.start + a.from, end: w.start + a.to, kind: kind, source: .auto, note: note)
                out.append(m)
                onMark(m)
            }
            done += w.duration
            MLX.GPU.clearCache()
        }
        progress(Progress(fraction: 1, status: meta.name))
        return out
    }
}
