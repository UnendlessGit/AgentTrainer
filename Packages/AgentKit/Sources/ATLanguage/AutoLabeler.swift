import ATCore
import AVFoundation
import Foundation
import ImageIO
import UniformTypeIdentifiers

/// What an Auto Label run asks for.
public struct AutoLabelOptions: Codable, Hashable, Sendable {
    public var detail = LabelDetail.normal
    /// Extra wordings written for every instruction (0 = just the instruction).
    public var variations = 5
    /// A second look checks each instruction against its clip.
    public var doubleCheck = false
    /// Pixels per frame the model sees.
    public var maxPixels = LabelVideoDetail.standard.maxPixels
    /// Frames per second of footage sent to the model.
    public var framesPerSecond = 2.0
    /// What the person wrote about this footage (the game, the goals, names); it guides every label.
    public var notes = ""
    public init() {}
}

/// Writes goal-level instructions for recordings with a vision-language model on a model server
/// (Splash, LM Studio, Ollama…), the way Pixel2Play annotated its data with Gemini.
///
/// For each clip the model sees its frames in order with their times, reads an exact log of what
/// was pressed, sees the instructions written just before, and follows the person's notes. It
/// writes what it sees first, then the instruction and its variations; a second look can check
/// the instruction against the clip.
public final class AutoLabeler: Sendable {
    public let client: LabelServerClient
    public init(client: LabelServerClient) { self.client = client }

    /// How a label run is going, for progress and the estimate of time left.
    public struct Progress: Sendable {
        public var fraction: Double
        public var status: String
        /// Seconds the last clip took (for speed estimates).
        public var clipSeconds: Double?
    }

    /// Labels one recording. `onSegment` receives each instruction as soon as it's settled (a clip
    /// that continues the previous goal extends that instruction instead, and is reported again with
    /// the same id). Returns all instructions written. Cancel the task to stop.
    @discardableResult
    public func label(recording url: URL, options: AutoLabelOptions,
                      progress: @Sendable (Progress) async -> Void = { _ in },
                      onSegment: @Sendable (TextSegment) async -> Void = { _ in }) async throws -> [TextSegment] {
        let meta = try RecordingIO.readMeta(url)
        let frames = try RecordingIO.readFrames(url), events = try RecordingIO.readEvents(url)
        let ann = RecordingIO.readAnnotations(url)
        let steps = TimelineBuilder.build(frames: frames, events: events, meta: meta, annotations: RecordingAnnotations(), rateHz: Int(LabelPlanner.rate))
        let windows = LabelPlanner.windows(steps: steps, duration: meta.duration, target: options.detail.seconds, skip: ann.excluded)
        let asset = AVURLAsset(url: url.appendingPathComponent(RecordingPackage.video))
        let app = meta.target.appName
        let answerTokens = 260 + options.variations * 30

        // The person's own instructions stay; the labeller still sees them as context.
        var written: [TextSegment] = []
        let total = windows.reduce(0) { $0 + $1.duration }
        var done = 0.0
        var lastClip: Double?
        for (n, w) in windows.enumerated() {
            try Task.checkCancellation()
            await progress(Progress(fraction: done / max(total, 0.01), status: "\(meta.name) · clip \(n + 1) of \(windows.count)", clipSeconds: lastClip))
            let started = Date()
            let clipSteps = steps.filter { $0.time >= w.start && $0.time < w.end }
            let log = LabelPlanner.inputLog(clipSteps, from: w.start, aiControlled: ann.modelControlled)
            let video = await Self.clip(asset, w, fps: options.framesPerSecond, maxPixels: options.maxPixels)
            guard !video.isEmpty else { done += w.duration; continue }
            let previous = Array((written + ann.segments.filter { $0.source == .user && $0.end <= w.start + 0.5 })
                .sorted { $0.start < $1.start }.suffix(4))
            let prompt = LabelPrompts.labelPrompt(clip: w, recordingName: meta.name, app: app, task: meta.task, inputLog: log,
                                                  previous: previous, guidance: options.notes, variations: options.variations)
            var parts: [ChatPart] = [.text(LabelPrompts.framesIntro(times: video.map(\.time)))]
            parts += video.map { .jpeg($0.jpeg) }
            parts.append(.text(prompt))
            var turns: [ChatTurn] = [.user(parts)]
            let schema = LabelPrompts.answerSchema(variations: options.variations)
            var text = try await client.complete(turns, system: LabelPrompts.system, maxTokens: answerTokens, temperature: 0.15, schema: schema)
            var answer = LabelPrompts.parseAnswer(text, variations: options.variations)
            if answer == nil {
                // An answer that doesn't parse gets one reminder.
                turns += [.assistant(text), .user("That wasn't valid JSON in the requested shape. Reply again with only the JSON object.")]
                text = try await client.complete(turns, system: LabelPrompts.system, maxTokens: answerTokens, temperature: 0.3, schema: schema)
                answer = LabelPrompts.parseAnswer(text, variations: options.variations)
            }
            guard var a = answer else { done += w.duration; continue }

            if options.doubleCheck {
                // The same conversation: the server's prompt cache keeps the clip, so the check is quick.
                let check = try await client.complete(turns + [.assistant(text), .user(LabelPrompts.reviewPrompt(answer: a, variations: options.variations))],
                                                      system: LabelPrompts.system, maxTokens: 180 + options.variations * 30, temperature: 0.1,
                                                      schema: LabelPrompts.reviewSchema(variations: options.variations))
                if let r = LabelPrompts.parseReview(check, variations: options.variations), !r.accurate, let fixed = r.instruction {
                    a.instruction = fixed
                    a.variations = r.variations
                    a.sameAsPrevious = false
                }
            }

            // Carry on the previous instruction when the goal hasn't changed.
            if let last = written.last, abs(last.end - w.start) < 0.05,
               a.sameAsPrevious || LabelPrompts.key(a.instruction) == LabelPrompts.key(last.text) {
                var merged = last
                merged.end = w.end
                var extra = merged.variants ?? []
                for v in [a.instruction] + a.variations where extra.count < options.variations
                    && !merged.wordings.map(LabelPrompts.key).contains(LabelPrompts.key(v)) && !extra.map(LabelPrompts.key).contains(LabelPrompts.key(v)) {
                    extra.append(v)
                }
                merged.variants = extra.isEmpty ? nil : extra
                written[written.count - 1] = merged
                await onSegment(merged)
            } else {
                let seg = TextSegment(start: w.start, end: w.end, text: a.instruction, source: .auto,
                                      variants: a.variations.isEmpty ? nil : a.variations, observation: a.observation.isEmpty ? nil : a.observation)
                written.append(seg)
                await onSegment(seg)
            }
            done += w.duration
            lastClip = Date().timeIntervalSince(started)
        }
        await progress(Progress(fraction: 1, status: meta.name, clipSeconds: lastClip))
        return written
    }

    // MARK: Notes

    /// A first draft of notes about the footage: the model looks at frames spread across up to
    /// three recordings and describes the game, the goals and what to call things. `onText`
    /// receives the draft as it grows.
    public func describe(recordings: [URL], notes: String = "", onText: (@Sendable (String) -> Void)? = nil) async throws -> String {
        var parts: [ChatPart] = []
        var names: [String] = []
        let recs = Array(recordings.prefix(3))
        let per = max(4, 12 / max(recs.count, 1))
        for url in recs {
            guard let meta = try? RecordingIO.readMeta(url) else { continue }
            names.append("“\(meta.name)” (\(Int(meta.duration)) s\(meta.task.isEmpty ? "" : ", described as “\(meta.task)”"))")
            let asset = AVURLAsset(url: url.appendingPathComponent(RecordingPackage.video))
            let times = (0 ..< per).map { meta.duration * (Double($0) + 0.5) / Double(per) }
            parts += await Self.frames(asset, at: times, maxPixels: 640 * 360).map { .jpeg($0) }
        }
        guard !parts.isEmpty else { throw LabelServerError.emptyReply }
        var intro = "These pictures are frames spread across \(names.count == 1 ? "a recording" : "\(names.count) recordings"): "
            + names.joined(separator: ", ") + ". Time jumps between them."
        if !notes.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { intro += "\n\nThe person's notes so far:\n\(notes)" }
        return try await client.complete([.user([.text(intro)] + parts + [.text(LabelPrompts.describePrompt)])],
                                         system: LabelPrompts.describeSystem, maxTokens: 450, temperature: 0.4, onText: onText)
    }

    /// A quick check that the server and model answer and can see: one picture, a short answer.
    public func test(image: Data) async throws -> String {
        try await client.complete([.user([.jpeg(image), .text("Describe this picture in at most 12 words.")])],
                                  system: nil, maxTokens: 60, temperature: 0.2)
    }

    // MARK: Video

    public struct Frame: Sendable {
        /// Seconds from the start of the clip.
        public let time: Double
        public let jpeg: Data
    }

    /// The clip as frames at `fps` (4 to 48 of them), with their times from the clip start.
    static func clip(_ asset: AVURLAsset, _ w: LabelWindow, fps: Double, maxPixels: Int) async -> [Frame] {
        let count = max(4, min(48, Int((w.duration * fps).rounded())))
        let times = (0 ..< count).map { w.start + w.duration * (Double($0) + 0.5) / Double(count) }
        var out: [Frame] = []
        let gen = generator(asset, maxPixels: maxPixels)
        for t in times {
            if let img = try? await gen.image(at: CMTime(seconds: t, preferredTimescale: 600)).image, let d = jpeg(img) {
                out.append(Frame(time: t - w.start, jpeg: d))
            }
        }
        return out
    }

    static func frames(_ asset: AVURLAsset, at times: [Double], maxPixels: Int) async -> [Data] {
        let gen = generator(asset, maxPixels: maxPixels)
        var out: [Data] = []
        for t in times {
            if let img = try? await gen.image(at: CMTime(seconds: t, preferredTimescale: 600)).image, let d = jpeg(img) { out.append(d) }
        }
        return out
    }

    static func generator(_ asset: AVURLAsset, maxPixels: Int) -> AVAssetImageGenerator {
        let gen = AVAssetImageGenerator(asset: asset)
        let side = (Double(maxPixels) * 16 / 9).squareRoot()
        gen.maximumSize = CGSize(width: side, height: side)
        gen.requestedTimeToleranceBefore = CMTime(value: 1, timescale: 20)
        gen.requestedTimeToleranceAfter = CMTime(value: 1, timescale: 20)
        gen.appliesPreferredTrackTransform = true
        return gen
    }

    public static func jpeg(_ img: CGImage, quality: Double = 0.82) -> Data? {
        let d = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(d, UTType.jpeg.identifier as CFString, 1, nil) else { return nil }
        CGImageDestinationAddImage(dest, img, [kCGImageDestinationLossyCompressionQuality: quality] as CFDictionary)
        return CGImageDestinationFinalize(dest) ? d as Data : nil
    }
}
