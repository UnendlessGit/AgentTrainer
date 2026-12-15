import ATCapture
import ATCore
import ATLanguage
import ATModel
import Foundation
import MLX

/// One recording prepared for a specific model: per-step frames, action classes, loss mask, text.
final class PreparedRecording {
    let url: URL
    let meta: RecordingMeta
    let proxyURL: URL
    let frameIndex: [Int32]
    let classes: [[Int32]]
    let lossMask: [Bool]
    let text: [Int32]
    let cursor: [(Double, Double)]
    /// Per step: index into `screenItems` (latest OCR sample), or -1.
    var screenSample: [Int32] = []
    /// OCR samples: (text id, x, y, w, h, confidence) per item.
    var screenItems: [[(Int32, [Float])]] = []
    /// Extra camera views (by model view id): the view's proxy at the view's size and, per step,
    /// its newest frame at or before the main frame (-1 = no picture yet: missing).
    var views: [String: (proxy: URL, frameIndex: [Int32])] = [:]
    /// Learning focus: how much each step counts (empty: every step once). See `StepWeights`.
    var weights: [Float] = []
    /// Plan models: each act step as a plan row (`ActionSpaceConfig.planRow`).
    var planRows: [[Float]] = []
    /// Models with frozen pretrained eyes: the recording's feature cache (see `FeatureCache`).
    var featureURL: URL?
    var stepCount: Int { frameIndex.count }

    init(url: URL, meta: RecordingMeta, proxyURL: URL, frameIndex: [Int32], classes: [[Int32]], lossMask: [Bool], text: [Int32], cursor: [(Double, Double)]) {
        self.url = url; self.meta = meta; self.proxyURL = proxyURL; self.frameIndex = frameIndex; self.classes = classes
        self.lossMask = lossMask; self.text = text; self.cursor = cursor
    }
}

struct ClipRef: Hashable {
    let recording: Int
    let start: Int
    /// Only the first `trainEnd` steps count (a recording's first clip, which the next clip overlaps).
    var trainEnd: Int? = nil
}

/// Recordings resampled to the model's control rate and cut into clips of `length` timesteps.
final class TrainingDataset {
    let recordings: [PreparedRecording]
    let length: Int
    /// Frame width (`frameSize`) and height in pixels.
    let frameSize: Int
    let frameHeight: Int
    /// Correction recordings' clips per pass (see `TrainingHyperparameters.correctionRepeats`).
    var correctionRepeats = 1
    /// Labellers: plan targets are the actions this many act steps before each look.
    var labelDelay = 0
    /// Plans (training only): weight of the plan steps after the first `actPerLook` (the played ones).
    var planLaterWeight: Float = 1
    let slots: Int
    let absoluteCursor: Bool
    var screenItems = 0
    /// Instruction wordings to pick from per clip (main id → every wording's id); empty for validation,
    /// which always uses the main wording so its numbers stay comparable.
    var wordings: [Int32: [Int32]] = [:]
    /// The model's extra camera views (token or tiled mode); empty without views.
    var views: [ExtraView] = []
    /// Chance that a view is left out of a whole training clip, so the model copes with a lost view.
    var viewDropout = 0.0
    /// Plan models: act steps between looks (recordings are at the act rate, the model sees every
    /// `actPerLook`-th frame) and act steps per plan. 0 plan steps: a classic model.
    var actPerLook = 1
    var planSteps = 0
    /// Plan models: the action space (to summarise what happened between looks).
    var space: ActionSpaceConfig?
    /// Frozen pretrained eyes: clips carry cached features (tokens × width fp16 per frame) instead of frames.
    var features: (tokens: Int, width: Int)?
    var plans: Bool { planSteps > 0 }
    /// Recording steps a clip covers.
    var span: Int { length * actPerLook }

    init(recordings: [PreparedRecording], length: Int, frameSize: Int, frameHeight: Int? = nil, slots: Int, absoluteCursor: Bool) {
        self.recordings = recordings; self.length = length; self.frameSize = frameSize; self.frameHeight = frameHeight ?? frameSize
        self.slots = slots; self.absoluteCursor = absoluteCursor
    }

    var totalSteps: Int { recordings.reduce(0) { $0 + $1.stepCount } }

    /// Clips with a random phase per recording (like P2P), skipping clips with almost nothing to
    /// learn. The steps before the phase get a clip of their own that trains only them, so no step
    /// is trained twice in an epoch.
    func clips(seed: UInt64) -> [ClipRef] {
        var rng = SplitMix(seed)
        var out: [ClipRef] = []
        for (ri, r) in recordings.enumerated() {
            guard r.stepCount > span / 4 else { continue }
            // corrections can count several times, each time cut at another phase
            for _ in 0 ..< (r.meta.isCorrectionRun ? max(1, correctionRepeats) : 1) {
                // plan models start clips on a look (whole multiples of actPerLook)
                let phase = r.stepCount > span ? Int(rng.next() % UInt64(length)) * actPerLook : 0
                out += Self.plan(lossMask: r.lossMask, length: span, phase: phase).map { ClipRef(recording: ri, start: $0.start, trainEnd: $0.trainEnd) }
            }
        }
        out.shuffle(using: &rng)
        return out
    }

    /// One recording's clips (start, steps trained when not all) for a phase in 0..<length.
    static func plan(lossMask: [Bool], length: Int, phase: Int) -> [(start: Int, trainEnd: Int?)] {
        let n = lossMask.count
        var out: [(start: Int, trainEnd: Int?)] = []
        if phase > 0, lossMask[0 ..< min(phase, n)].lazy.filter({ $0 }).count >= length / 10 { out.append((0, phase)) }
        var s = phase
        while s < n - length / 4 {
            let useful = lossMask[s ..< min(n, s + length)].lazy.filter { $0 }.count
            if useful >= length / 10 { out.append((s, nil)) }
            s += length
        }
        return out
    }

    /// Fixed, unshuffled clips for validation.
    func validationClips(limit: Int) -> [ClipRef] {
        var out: [ClipRef] = []
        for (ri, r) in recordings.enumerated() {
            var s = 0
            while s + span / 2 <= r.stepCount { out.append(ClipRef(recording: ri, start: s)); s += span }
        }
        if out.count <= limit { return out }
        let stride = Double(out.count) / Double(limit)
        return (0 ..< limit).map { out[Int(Double($0) * stride)] }
    }
}

/// Builds `PreparedRecording`s for a model.
enum DatasetBuilder {
    /// - forTraining: apply the training-only settings (idle filter, step weights). Validation and
    ///   exams score every human step the same way whatever the model's settings.
    static func prepare(urls: [URL], model: ModelDefinition, cacheRoot: URL, texts: TextTable, forTraining: Bool = false,
                        log: (String) -> Void) throws -> [PreparedRecording] {
        let rate = model.architecture.stepRateHz
        let width = model.architecture.frameWidth, height = model.architecture.frameHeight
        var out: [PreparedRecording] = []
        for url in urls {
            guard let meta = try? RecordingIO.readMeta(url) else { log("Skipped \(url.lastPathComponent): unreadable"); continue }
            guard let events = try RecordingIO.readTrainingEvents(url, meta: meta) else {
                log("Skipped \(meta.name): an imported video with no inputs yet (label it with a labeller model first)"); continue
            }
            let frames = try RecordingIO.readFrames(url)
            var ann = RecordingIO.readAnnotations(url)
            // Instructions with variations: the main wording stands in for all of them in `text`.
            if model.usesInstructions { for seg in ann.segments { texts.register(seg) } }
            if model.architecture.literalTyping {
                // Typing bursts become `type "…"` instructions (appended last so they take precedence).
                ann.segments += TypingDetector.segments(events: events)
            }
            let steps = TimelineBuilder.build(frames: frames, events: events, meta: meta, annotations: ann, rateHz: rate)
            guard !steps.isEmpty else { log("Skipped \(meta.name): too short"); continue }
            let proxy = try proxyURL(for: url, meta: meta, width: width, height: height, cacheRoot: cacheRoot, log: log)
            var cursor: [(Double, Double)] = []
            var prev = (steps[0].action.absX, steps[0].action.absY)
            for s in steps { cursor.append(prev); prev = (s.action.absX, s.action.absY) }
            var screenSample: [Int32] = [], screenItems: [[(Int32, [Float])]] = []
            if model.architecture.screenText {
                log("Reading on-screen text in \(meta.name)…")
                let samples = (try? ScreenTextReader.index(recording: url)) ?? []
                screenItems = samples.map { $0.items.prefix(model.architecture.screenTextItems).map { (texts.id(for: $0.text), [$0.x, $0.y, $0.w, $0.h, $0.confidence]) } }
                var j = -1
                for st in steps {
                    while j + 1 < samples.count, samples[j + 1].time <= st.time { j += 1 }
                    screenSample.append(Int32(j))
                }
            }
            let classes = steps.map { model.actions.encode($0.action) }
            var lossMask = steps.map { !$0.modelControlled && !$0.excluded }
            let hp = model.training
            if forTraining, hp.idleSeconds > 0 {
                lossMask = StepWeights.skipIdle(classes: classes, mask: lossMask, space: model.actions, rate: Double(rate), afterSeconds: hp.idleSeconds)
            }
            let prepared = PreparedRecording(
                url: url, meta: meta, proxyURL: proxy,
                frameIndex: steps.map { Int32($0.frameIndex) },
                classes: classes,
                lossMask: lossMask,
                text: steps.map { model.usesInstructions ? texts.id(for: $0.instruction) : -1 },
                cursor: cursor)
            if model.architecture.usesPlans { prepared.planRows = steps.map { model.actions.planRow($0.action) } }
            if forTraining, hp.weightsSteps {
                prepared.weights = StepWeights.weights(classes: classes, mask: lossMask, space: model.actions,
                                                       changeWeight: hp.changeWeight, repeatDecay: hp.repeatDecay)
            }
            prepared.screenSample = screenSample
            prepared.screenItems = screenItems
            prepared.views = try viewIndexes(recording: url, meta: meta, mainFrames: frames, steps: steps.map(\.frameIndex), model: model, cacheRoot: cacheRoot, log: log)
            out.append(prepared)
        }
        return out
    }

    /// For each of the model's extra views that this recording has (matched by window number; older
    /// recordings by view id, then name):
    /// the view's proxy at its size and, per step, the newest view frame captured at or before the
    /// step's main frame (host clock). Views the recording lacks are left out (missing in training).
    static func viewIndexes(recording url: URL, meta: RecordingMeta, mainFrames: [FrameRecord], steps: [Int], model: ModelDefinition,
                            cacheRoot: URL, log: (String) -> Void) throws -> [String: (proxy: URL, frameIndex: [Int32])] {
        let specs = model.architecture.extraViews
        guard !specs.isEmpty, let recorded = meta.views, !recorded.isEmpty else { return [:] }
        var out: [String: (proxy: URL, frameIndex: [Int32])] = [:]
        for v in specs {
            // by window number (recordings since numbered windows), else by view id or name
            guard let r = recorded.first(where: { $0.number != nil && $0.number == v.number })
                ?? recorded.first(where: { $0.number == nil && $0.id == v.id })
                ?? recorded.first(where: { $0.number == nil && $0.name.lowercased() == v.name.lowercased() }) else { continue }
            let pkg = RecordingPackage.view(url, id: r.id)
            guard let vmeta = try? RecordingIO.readMeta(pkg), let vframes = try? RecordingIO.readFrames(pkg), !vframes.isEmpty else { continue }
            let proxy = try proxyURL(for: pkg, meta: vmeta, size: v.size, cacheRoot: cacheRoot, log: log)
            let times = vframes.map(\.hostNs)
            var j = -1
            let idx = steps.map { fi -> Int32 in
                let t = mainFrames[min(fi, mainFrames.count - 1)].hostNs
                while j + 1 < times.count, times[j + 1] <= t { j += 1 }
                return Int32(j)
            }
            out[v.id] = (proxy, idx)
        }
        return out
    }

    static func proxyURL(for url: URL, meta: RecordingMeta, size: Int, cacheRoot: URL, log: (String) -> Void) throws -> URL {
        try proxyURL(for: url, meta: meta, width: size, height: size, cacheRoot: cacheRoot, log: log)
    }

    /// The recording's frames at `width`×`height`: its own proxy when it has one that size, else one
    /// made from its video into the Cache folder (recordings are never written to).
    static func proxyURL(for url: URL, meta: RecordingMeta, width: Int, height: Int, cacheRoot: URL, log: (String) -> Void) throws -> URL {
        let name = RecordingPackage.proxy(width: width, height: height)
        let inPackage = url.appendingPathComponent(name)
        if FileManager.default.fileExists(atPath: inPackage.path) { return inPackage }
        let cached = cacheRoot.appendingPathComponent("proxies").appendingPathComponent(meta.id.uuidString).appendingPathComponent(name)
        if FileManager.default.fileExists(atPath: cached.path) { return cached }
        log("Preparing \(width)×\(height) frames for \(meta.name)…")
        try FileManager.default.createDirectory(at: cached.deletingLastPathComponent(), withIntermediateDirectories: true)
        try ProxyBuilder.build(recording: url, width: width, height: height, to: cached)
        return cached
    }

    /// Scale that maps recorded pointer deltas per step to P2P's mouse units (σx ≈ 96 per window).
    static func mouseUnitScale(urls: [URL], model: ModelDefinition) -> Double {
        var xs: [Double] = []
        for url in urls {
            guard let meta = try? RecordingIO.readMeta(url), let frames = try? RecordingIO.readFrames(url),
                  let events = (try? RecordingIO.readTrainingEvents(url, meta: meta)) ?? nil else { continue }
            let steps = TimelineBuilder.build(frames: frames, events: events, meta: meta, annotations: RecordingAnnotations(), rateHz: model.architecture.stepRateHz)
            xs += steps.map(\.action.dx).filter { $0 != 0 }
        }
        guard xs.count > 50 else { return 1 }
        let m = xs.reduce(0, +) / Double(xs.count)
        let std = (xs.map { ($0 - m) * ($0 - m) }.reduce(0, +) / Double(xs.count)).squareRoot()
        return std > 0.5 ? min(50, max(0.05, model.actions.mouseXStd / std)) : 1
    }

    /// Deterministic split by recording.
    static func split(_ urls: [URL], fraction: Double, seed: Int) -> (train: [URL], validation: [URL]) {
        guard fraction > 0, urls.count >= 2 else { return (urls, []) }
        let sorted = urls.sorted { $0.lastPathComponent < $1.lastPathComponent }
        var rng = SplitMix(UInt64(seed) &+ 0x9E37)
        let shuffled = sorted.shuffled(using: &rng)
        let n = max(1, Int((Double(urls.count) * fraction).rounded()))
        return (Array(shuffled.dropFirst(n)), Array(shuffled.prefix(n)))
    }
}

/// A clip assembled on the CPU, ready to upload.
struct ClipData {
    var frames: Data       // T × S × S × 3 uint8
    var classes: [Int32]   // T × slots
    var mask: [Bool]       // T
    var weights: [Float] = []  // T: how much each step counts (0 where `mask` is false)
    // Plan models (T looks): targets T × planSteps × planWidth, their mask T × planSteps, and what
    // happened since the previous look T × planWidth.
    var planTargets: [Float] = []
    /// Frozen pretrained eyes: T × tokens × width fp16 features instead of `frames`.
    var features = Data()
    var planMask: [Float] = []
    var planHistory: [Float] = []
    var text: [Int32]      // T (-1 = none)
    var screenIds: [Int32] = []    // T × K (-1 = none)
    var screenBoxes: [Float] = []  // T × K × 5
    /// Extra views (by id): T × s × s × 3 uint8 frames and T presence flags.
    var views: [String: (frames: Data, present: [Float])] = [:]
}

extension Array where Element == ClipData {
    /// The clips' extra views as model inputs (`[B, T, s, s, 3]` frames and `[B, T]` presence), or
    /// nil without views.
    func viewInputs(_ views: [ExtraView], length T: Int) -> ViewInputsArrays? {
        guard !views.isEmpty, !isEmpty else { return nil }
        var out = ViewInputsArrays()
        for v in views {
            let vb = v.size * v.size * 3
            var data = Data(), present = [Float]()
            for c in self {
                if let x = c.views[v.id] { data += x.frames; present += x.present } else { data += Data(count: T * vb); present += [Float](repeating: 0, count: T) }
            }
            out.ids.append(v.id)
            out.arrays += [MLXArray(data, [count, T, v.size, v.size, 3], dtype: .uint8), MLXArray(present, [count, T])]
        }
        return out
    }
}

/// View inputs flattened for compiled steps: [frames, presence] per view, in `ids` order.
struct ViewInputsArrays {
    var ids: [String] = []
    var arrays: [MLXArray] = []
    func inputs(from a: [MLXArray]) -> ViewInputs {
        var v = ViewInputs()
        for (j, id) in ids.enumerated() { v.frames[id] = a[2 * j]; v.present[id] = a[2 * j + 1] }
        return v
    }
}

/// Background loader: decodes proxy frames and assembles clips ahead of the trainer.
final class ClipLoader: @unchecked Sendable {
    private let dataset: TrainingDataset
    private let queue = DispatchQueue(label: "agenttrainer.loader", qos: .userInitiated, attributes: .concurrent)
    private let lock = NSCondition()
    private var ready: [ClipData] = []
    private var pending: [ClipRef] = []
    private var inFlight = 0
    private var readers: [Int: [ProxyReader]] = [:]
    private var viewReaders: [String: [ProxyReader]] = [:]
    fileprivate var featureReadersCache: [Int: FeatureReader] = [:]
    fileprivate let lockFeatures = NSLock()
    private let readerLock = NSLock()
    private let capacity: Int
    private(set) var epoch = 0
    private var seed: UInt64
    private var stopped = false
    /// Clip loads that failed in a row, and the last error: training stops with it instead of waiting
    /// forever when the frames or feature cache have gone (e.g. the cache was cleared mid-run).
    private var failuresInARow = 0
    private var lastError: Error?
    static let maxFailuresInARow = 64
    var clipsPerEpoch: Int

    init(dataset: TrainingDataset, seed: UInt64, capacity: Int = 4) {
        self.dataset = dataset
        self.seed = seed
        self.capacity = capacity
        clipsPerEpoch = max(1, dataset.clips(seed: seed).count)
    }

    func stop() { lock.lock(); stopped = true; lock.broadcast(); lock.unlock() }

    func next() throws -> ClipData {
        lock.lock()
        defer { lock.unlock() }
        refill()
        while ready.isEmpty && !stopped && failuresInARow < Self.maxFailuresInARow { lock.wait(); refill() }
        if stopped { throw CancellationError() }
        if ready.isEmpty, let e = lastError {
            throw TrainerError.data("Can't read the training data (\(e.localizedDescription)). If the cache was cleared, start training again to rebuild it.")
        }
        let c = ready.removeFirst()
        refill()
        return c
    }

    var epochProgress: Double { Double(epoch) + 1 - Double(pending.count + ready.count + inFlight) / Double(max(clipsPerEpoch, 1)) }

    private func refill() {
        while ready.count + inFlight < capacity {
            if pending.isEmpty {
                pending = dataset.clips(seed: seed &+ UInt64(epoch) &* 0x9E37_79B9)
                clipsPerEpoch = max(1, pending.count)
                epoch += 1
                if pending.isEmpty { return }
            }
            let ref = pending.removeFirst()
            inFlight += 1
            queue.async { [self] in
                let result = Result { try load(ref) }
                lock.lock()
                inFlight -= 1
                switch result {
                case .success(let clip): ready.append(clip); failuresInARow = 0
                case .failure(let e): failuresInARow += 1; lastError = e
                }
                lock.broadcast()
                lock.unlock()
            }
        }
    }

    private func reader(_ r: Int) throws -> ProxyReader {
        readerLock.lock()
        if var list = readers[r], !list.isEmpty {
            let x = list.removeLast(); readers[r] = list; readerLock.unlock(); return x
        }
        readerLock.unlock()
        return try ProxyReader(url: dataset.recordings[r].proxyURL)
    }

    private func give(_ r: Int, _ x: ProxyReader) {
        readerLock.lock(); readers[r, default: []].append(x); readerLock.unlock()
    }

    private func viewReader(_ url: URL) throws -> ProxyReader {
        readerLock.lock()
        if var list = viewReaders[url.path], !list.isEmpty {
            let x = list.removeLast(); viewReaders[url.path] = list; readerLock.unlock(); return x
        }
        readerLock.unlock()
        return try ProxyReader(url: url)
    }

    private func giveView(_ url: URL, _ x: ProxyReader) {
        readerLock.lock(); viewReaders[url.path, default: []].append(x); readerLock.unlock()
    }

    /// One view's frames for a clip (missing steps black, presence 0).
    private func loadView(_ v: ExtraView, _ rec: PreparedRecording, start: Int, stride: Int = 1) throws -> (frames: Data, present: [Float])? {
        guard let src = rec.views[v.id] else { return nil }
        if dataset.viewDropout > 0, Double.random(in: 0 ..< 1) < dataset.viewDropout { return nil }
        let T = dataset.length, vb = v.size * v.size * 3
        let rd = try viewReader(src.proxy)
        defer { giveView(src.proxy, rd) }
        var data = Data(count: T * vb), present = [Float](repeating: 0, count: T)
        try data.withUnsafeMutableBytes { buf in
            for t in 0 ..< T {
                let i = min(start + t * stride, rec.stepCount - 1)
                let fi = Int(src.frameIndex[i])
                guard fi >= 0 else { continue }
                try rd.read(frame: min(fi, rd.frameCount - 1), into: buf.baseAddress! + t * vb)
                present[t] = 1
            }
        }
        return (data, present)
    }

    func load(_ ref: ClipRef) throws -> ClipData {
        if dataset.plans { return try loadPlan(ref) }
        let rec = dataset.recordings[ref.recording]
        let T = dataset.length, W = dataset.frameSize, H = dataset.frameHeight
        let cached = try featureReader(ref.recording)
        let fb = cached == nil ? W * H * 3 : 0
        let rd = try reader(ref.recording)
        defer { give(ref.recording, rd) }
        var frames = Data(count: T * fb)
        var classes = [Int32](), mask = [Bool](), text = [Int32](), weights = [Float]()
        let K = dataset.screenItems
        var sIds = [Int32](), sBoxes = [Float]()
        classes.reserveCapacity(T * dataset.slots)
        try frames.withUnsafeMutableBytes { buf in
            for t in 0 ..< T {
                let i = min(ref.start + t, rec.stepCount - 1)
                if cached == nil {
                    let dst = buf.baseAddress! + t * fb
                    try rd.read(frame: min(Int(rec.frameIndex[i]), rd.frameCount - 1), into: dst)
                    if dataset.absoluteCursor {
                        FrameResizer.drawCursorMarker(UnsafeMutableRawBufferPointer(start: dst, count: fb), width: W, height: H,
                                                      at: CGPoint(x: rec.cursor[i].0, y: rec.cursor[i].1))
                    }
                }
                let valid = ref.start + t < rec.stepCount && t < (ref.trainEnd ?? T)
                classes += rec.classes[i]
                mask.append(valid && rec.lossMask[i])
                weights.append(valid && rec.lossMask[i] ? (rec.weights.isEmpty ? 1 : rec.weights[i]) : 0)
                text.append(rec.text[i])
                if K > 0 {
                    let si = i < rec.screenSample.count ? Int(rec.screenSample[i]) : -1
                    let items = si >= 0 ? rec.screenItems[si] : []
                    for k in 0 ..< K {
                        if k < items.count { sIds.append(items[k].0); sBoxes += items[k].1 } else { sIds.append(-1); sBoxes += [0, 0, 0, 0, 0] }
                    }
                }
            }
        }
        if !dataset.wordings.isEmpty {
            // One wording per instruction for the whole clip, so it reads like a real instruction.
            var picked: [Int32: Int32] = [:]
            text = text.map { id in
                guard id >= 0, let options = dataset.wordings[id] else { return id }
                if let p = picked[id] { return p }
                let p = options.randomElement() ?? id
                picked[id] = p
                return p
            }
        }
        var clip = ClipData(frames: frames, classes: classes, mask: mask, text: text, screenIds: sIds, screenBoxes: sBoxes)
        clip.weights = weights
        if let cached { clip.features = features(cached, rec, steps: (0 ..< T).map { ref.start + $0 }) }
        for v in dataset.views { if let x = try loadView(v, rec, start: ref.start) { clip.views[v.id] = x } }
        return clip
    }
}

extension ClipLoader {
    /// The feature cache of recording `r` (shared: it is read-only and memory-mapped).
    func featureReader(_ r: Int) throws -> FeatureReader? {
        guard dataset.features != nil, let url = dataset.recordings[r].featureURL else { return nil }
        lockFeatures.lock(); defer { lockFeatures.unlock() }
        if let f = featureReadersCache[r] { return f }
        let f = try FeatureReader(url: url)
        featureReadersCache[r] = f
        return f
    }

    /// Cached features for the frames at recording steps `steps` (`T × tokens × width` fp16).
    func features(_ fr: FeatureReader, _ rec: PreparedRecording, steps: [Int]) -> Data {
        var out = Data(count: steps.count * fr.frameBytes)
        out.withUnsafeMutableBytes { buf in
            for (t, i) in steps.enumerated() { fr.read(frame: Int(rec.frameIndex[min(i, rec.stepCount - 1)]), into: buf.baseAddress! + t * fr.frameBytes) }
        }
        return out
    }
}

extension ClipLoader {
    /// A plan model's clip: one frame per look (every `actPerLook`-th act step), and for each look the
    /// next `planSteps` act steps as targets (masked past the recording's end, in excluded or
    /// model-controlled stretches, and after `trainEnd`), plus what happened since the last look.
    func loadPlan(_ ref: ClipRef) throws -> ClipData {
        let rec = dataset.recordings[ref.recording]
        let T = dataset.length, W = dataset.frameSize, fh = dataset.frameHeight, fb = W * fh * 3, R = dataset.actPerLook, H = dataset.planSteps
        let A = rec.planRows.first?.count ?? 0
        let cached = try featureReader(ref.recording)
        let rd = try reader(ref.recording)
        defer { give(ref.recording, rd) }
        var frames = Data(count: cached == nil ? T * fb : 0)
        var targets = [Float](repeating: 0, count: T * H * A), mask = [Float](repeating: 0, count: T * H)
        var history = [Float](repeating: 0, count: T * A), text = [Int32](), lookMask = [Bool]()
        let end = min(rec.stepCount, ref.start + (ref.trainEnd ?? dataset.span))
        try frames.withUnsafeMutableBytes { buf in
            for t in 0 ..< T {
                let i = min(ref.start + t * R, rec.stepCount - 1)
                if cached == nil {
                    let dst = buf.baseAddress! + t * fb
                    try rd.read(frame: min(Int(rec.frameIndex[i]), rd.frameCount - 1), into: dst)
                    if dataset.absoluteCursor {
                        FrameResizer.drawCursorMarker(UnsafeMutableRawBufferPointer(start: dst, count: fb), width: W, height: fh,
                                                      at: CGPoint(x: rec.cursor[i].0, y: rec.cursor[i].1))
                    }
                }
                text.append(rec.text[i])
                let look = ref.start + t * R
                lookMask.append(look < end && rec.lossMask[i])
                for h in 0 ..< H {
                    let j = look + h - dataset.labelDelay   // labellers: what was done a moment before the look
                    guard j < rec.stepCount else { break }
                    guard j >= 0 else { continue }
                    for a in 0 ..< A { targets[(t * H + h) * A + a] = rec.planRows[j][a] }
                    mask[t * H + h] = look < end && j < rec.stepCount && rec.lossMask[j] ? (h < R ? 1 : dataset.planLaterWeight) : 0
                }
                // What Run plays from this look (its first R act steps), summarised: past-action tokens sit
                // after a_out, so the next look reads it, as Run's "since the last look" summary.
                if let space = dataset.space, look < rec.stepCount {
                    let summary = space.planSummary(rec.planRows[look ..< min(look + R, rec.stepCount)])
                    for a in 0 ..< min(A, summary.count) { history[t * A + a] = summary[a] }
                }
            }
        }
        var clip = ClipData(frames: frames, classes: [], mask: lookMask, text: text)
        clip.planTargets = targets; clip.planMask = mask; clip.planHistory = history
        if let cached { clip.features = features(cached, rec, steps: (0 ..< T).map { ref.start + $0 * R }) }
        for v in dataset.views { if let x = try loadView(v, rec, start: ref.start, stride: R) { clip.views[v.id] = x } }
        return clip
    }
}

/// Small deterministic RNG.
struct SplitMix: RandomNumberGenerator {
    var state: UInt64
    init(_ seed: UInt64) { state = seed }
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}

/// Diagnostics: how a recording's extra camera views line up with a model's steps.
public enum ViewCoverage {
    public struct Report: Sendable {
        public var steps: Int
        /// Per model view id: steps with a picture.
        public var present: [String: Int]
    }

    public static func check(recording url: URL, model: ModelDefinition, cacheRoot: URL) throws -> Report {
        let meta = try RecordingIO.readMeta(url)
        let frames = try RecordingIO.readFrames(url), events = try RecordingIO.readEvents(url)
        let steps = TimelineBuilder.build(frames: frames, events: events, meta: meta, annotations: RecordingAnnotations(), rateHz: model.architecture.stepRateHz)
        let views = try DatasetBuilder.viewIndexes(recording: url, meta: meta, mainFrames: frames, steps: steps.map(\.frameIndex), model: model,
                                                    cacheRoot: cacheRoot, log: { _ in })
        return Report(steps: steps.count, present: views.mapValues { $0.frameIndex.filter { $0 >= 0 }.count })
    }
}

/// Learning focus: which steps count, and how much.
enum StepWeights {
    /// The keys and buttons held at a step (key and pointer slots).
    static func pressed(_ c: [Int32], _ space: ActionSpaceConfig) -> ArraySlice<Int32> { c[0 ..< (space.keySlots + space.pointerSlots)] }

    /// No input at all: no keys or buttons, and the mouse didn't move (relative: the "no movement"
    /// bins; absolute: the same cell as the step before).
    static func isIdle(_ c: [Int32], previous: [Int32]?, _ space: ActionSpaceConfig) -> Bool {
        guard pressed(c, space).allSatisfy({ $0 == 0 }) else { return false }
        let x = space.keySlots + space.pointerSlots
        switch space.mouseMode {
        case .relative: return c[x] == Int32(space.zeroXClass) && c[x + 1] == Int32(space.zeroYClass)
        case .absolute: return previous.map { $0[x] == c[x] && $0[x + 1] == c[x + 1] } ?? true
        }
    }

    /// Masks out stretches with no input longer than `afterSeconds`, except their first half second
    /// (stopping is something the model should learn too).
    static func skipIdle(classes: [[Int32]], mask: [Bool], space: ActionSpaceConfig, rate: Double, afterSeconds: Double) -> [Bool] {
        var out = mask
        let keep = max(1, Int((0.5 * rate).rounded())), long = max(keep, Int((afterSeconds * rate).rounded()))
        var t = 0
        while t < classes.count {
            guard isIdle(classes[t], previous: t > 0 ? classes[t - 1] : nil, space) else { t += 1; continue }
            var e = t
            while e + 1 < classes.count, isIdle(classes[e + 1], previous: classes[e], space) { e += 1 }
            if e - t + 1 > long { for i in (t + keep) ... e { out[i] = false } }
            t = e + 1
        }
        return out
    }

    /// Per-step weights: `changeWeight` where the keys or buttons held differ from the step before,
    /// times `repeatDecay^(k − 1)` (at least 5%) for the k-th step in a row with exactly the same
    /// action. 0 where `mask` is false.
    static func weights(classes: [[Int32]], mask: [Bool], space: ActionSpaceConfig, changeWeight: Double, repeatDecay: Double) -> [Float] {
        var out = [Float](repeating: 0, count: classes.count)
        var run = 0
        for t in classes.indices {
            let changed = t > 0 && pressed(classes[t], space) != pressed(classes[t - 1], space)
            run = t > 0 && classes[t] == classes[t - 1] ? run + 1 : 1
            guard mask[t] else { continue }
            var w = changed ? changeWeight : 1
            if repeatDecay < 1 { w *= max(0.05, pow(repeatDecay, Double(run - 1))) }
            out[t] = Float(w)
        }
        return out
    }
}
