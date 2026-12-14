import ATCapture
import ATCore
import ATModel
import Foundation
import MLX

/// Guesses the inputs of a video-only recording with a labeller model (a plan model trained with a
/// label delay: from the frames up to now, what was pressed a moment ago) and writes them as the
/// recording's pseudo-events, so it can join training like a normal recording. Only the imported
/// video's package is written to (its `pseudo-events.bin` and meta); nothing else is touched.
public enum PseudoLabeller {
    public enum LabelError: Error, LocalizedError {
        case notALabeller(String), notVideoOnly(String), tooShort, absolutePointer(String)
        public var errorDescription: String? {
            switch self {
            case .notALabeller(let n): "\(n) isn't a labeller. Make one in Models › Actions › Hands (Plans) › Labeller, and train it on recordings of the same game."
            case .notVideoOnly(let n): "\(n) has inputs of its own: only imported videos are labelled."
            case .tooShort: "The video is too short to label."
            case .absolutePointer(let n): "\(n) aims an absolute pointer, which it learned to see as a marker drawn where the pointer was: videos have no such record. Labellers need relative mouse movement (Models › Actions)." 
            }
        }
    }

    public struct Result: Sendable {
        public var info: PseudoLabelInfo
        public var steps: Int
        /// Share of steps with any key or button held.
        public var activeShare: Double
    }

    public static func label(recording url: URL, modelURL: URL, cacheRoot: URL, progress: ((Double) -> Void)? = nil,
                             cancelled: (() -> Bool)? = nil) throws -> Result {
        var meta = try RecordingIO.readMeta(url)
        guard meta.isVideoOnly else { throw LabelError.notVideoOnly(meta.name) }
        let (model, def, _) = try ModelLoader.load(modelURL)
        let a = def.architecture, space = def.actions
        guard a.isLabeller else { throw LabelError.notALabeller(def.name) }
        // an absolute pointer is seen as a marker drawn where it is: a video has no such record
        guard space.mouseMode != .absolute else { throw LabelError.absolutePointer(def.name) }
        let frames = try RecordingIO.readFrames(url)
        let steps = TimelineBuilder.build(frames: frames, events: [], meta: meta, annotations: RecordingAnnotations(), rateHz: a.stepRateHz)
        guard steps.count > a.labelDelaySteps + 2 else { throw LabelError.tooShort }
        let proxy = try MindMapBuilder.proxyURL(url, meta: meta, width: a.frameWidth, height: a.frameHeight, cacheRoot: cacheRoot) { _ in }
        let reader = try ProxyReader(url: proxy)

        // Per act step: probabilities held (keys, buttons) and mouse (−1...1), from the look that covers it.
        let n = steps.count, nH = space.planHeldCount, d = a.labelDelaySteps, R = a.actStepsPerLook
        var held = [[Float]](repeating: [Float](repeating: 0, count: nH), count: n)
        var mouse = [(Double, Double)](repeating: (0, 0), count: n)
        var covered = [Bool](repeating: false, count: n)
        let stepper = PolicyStepper(model: model)
        stepper.temperature = 1     // calibrated probabilities for keys and buttons
        stepper.flowNoise = 0       // and the steadiest mouse path
        for i in stride(from: 0, to: n, by: R) {
            if let cancelled, cancelled() { throw CancellationError() }
            let f = try reader.frame(min(steps[i].frameIndex, reader.frameCount - 1))
            guard let plan = stepper.step(frame: MLXArray(f, [reader.height, reader.width, 3], dtype: .uint8), text: nil).plan else { continue }
            // this look's first R rows: the steps d before it
            for h in 0 ..< min(R, plan.steps) {
                let j = i - d + h
                guard j >= 0, j < n else { continue }
                held[j] = (0 ..< nH).map { plan.probability(step: h, $0) }
                mouse[j] = (Double(plan.mouse[h * 2]), Double(plan.mouse[h * 2 + 1]))
                covered[j] = true
            }
            if i % (R * 64) == 0 { progress?(Double(i) / Double(n)) }
        }

        // Events like a recording's: key and button changes and mouse movement inside each step.
        var events = Data()
        var downKeys = Set<String>(), buttons = Set<PointerEvent>()
        var confident = 0, active = 0, labelled = 0
        let W = Double(meta.captureWidth), H = Double(meta.captureHeight)
        for j in 0 ..< n where covered[j] {
            labelled += 1
            let p = held[j]
            if p.allSatisfy({ $0 < 0.2 || $0 > 0.8 }) { confident += 1 }
            let act = space.planAction(held: p.map { $0 > 0.5 }, mouseX: mouse[j].0, mouseY: mouse[j].1)
            if !act.keys.isEmpty || !act.pointer.isEmpty { active += 1 }
            let t = Int64(steps[j].time * 1e9)
            for k in downKeys.subtracting(act.keys) { if let c = KeyCatalog.info(k)?.keyCode { events.append(BinaryRecords.encode(InputEventRecord(timeNs: t + 3_000_000, kind: .keyUp, code: c))) } }
            for k in act.keys.subtracting(downKeys) { if let c = KeyCatalog.info(k)?.keyCode { events.append(BinaryRecords.encode(InputEventRecord(timeNs: t + 4_000_000, kind: .keyDown, code: c))) } }
            downKeys = act.keys
            if space.movesMouse, act.dx != 0 || act.dy != 0 {
                events.append(BinaryRecords.encode(InputEventRecord(timeNs: t + 6_000_000, kind: .mouseMove, x: Float(W / 2), y: Float(H / 2), dx: Float(act.dx), dy: Float(act.dy))))
            }
            let pressed = act.pointer.filter(\.isButton)
            for b in buttons.subtracting(pressed) {
                if let c = b.buttonNumber { events.append(BinaryRecords.encode(InputEventRecord(timeNs: t + 2_000_000, kind: .buttonUp, code: UInt16(c), x: Float(W / 2), y: Float(H / 2)))) }
            }
            for b in pressed.subtracting(buttons) {
                if let c = b.buttonNumber { events.append(BinaryRecords.encode(InputEventRecord(timeNs: t + 9_000_000, kind: .buttonDown, code: UInt16(c), x: Float(W / 2), y: Float(H / 2)))) }
            }
            buttons = pressed
            for s in act.pointer where s.isScroll {
                let l = s.scrollLines
                events.append(BinaryRecords.encode(InputEventRecord(timeNs: t + 7_000_000, kind: .scroll, dx: Float(l.x), dy: Float(l.y))))
            }
        }
        // release whatever is still held after the last labelled step
        if let lastStep = (0 ..< n).last(where: { covered[$0] }) {
            let t = Int64((steps[lastStep].time + 1 / Double(a.stepRateHz)) * 1e9)
            for k in downKeys { if let c = KeyCatalog.info(k)?.keyCode { events.append(BinaryRecords.encode(InputEventRecord(timeNs: t, kind: .keyUp, code: c))) } }
            for b in buttons { if let c = b.buttonNumber { events.append(BinaryRecords.encode(InputEventRecord(timeNs: t, kind: .buttonUp, code: UInt16(c), x: Float(W / 2), y: Float(H / 2)))) } }
        }
        try events.write(to: url.appendingPathComponent(RecordingPackage.pseudoEvents), options: .atomic)
        let info = PseudoLabelInfo(modelID: def.id, modelName: def.name, confidentShare: Double(confident) / Double(max(labelled, 1)))
        meta.pseudoLabels = info
        try RecordingIO.writeMeta(meta, to: url)
        progress?(1)
        return Result(info: info, steps: labelled, activeShare: Double(active) / Double(max(labelled, 1)))
    }
}
