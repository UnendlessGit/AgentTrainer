import ATCapture
import ATCore
import ATLanguage
import ATModel
import Foundation
import MLX

/// Offline exam: a checkpoint scored on held-out Library recordings with the same metrics as
/// training's validation, plus timing, mouse and causality scores.
///
/// Recordings are only read. Frames at sizes a recording doesn't already have go to the Cache
/// folder (as in training); models that read on-screen text are refused, because reading the text
/// would write an index into each recording.
public enum RecordingExam {
    public enum ExamError: LocalizedError {
        case notTrained(String), screenText, noRecordings
        public var errorDescription: String? {
            switch self {
            case .notTrained(let n): "\(n) has no checkpoints yet."
            case .screenText: "Offline exams don't support models that read on-screen text yet."
            case .noRecordings: "None of the chosen recordings could be read."
            }
        }
    }

    /// - heldOut: the recordings scored.
    /// - frequencyRecordings: recordings whose label frequencies define the "chance" baseline (RCE);
    ///   usually all recordings of the chosen folders. Only their input timelines are read.
    public static func run(modelURL: URL, checkpoint: String? = nil, folders: [String], heldOut: [URL], frequencyRecordings: [URL],
                           settings: ExamSettings, cacheRoot: URL, encoderFactory: () -> InstructionEncoder? = { nil },
                           log: @escaping (String) -> Void = { _ in }) throws -> ExamRecord {
        let def = try ModelPackage.read(modelURL)
        guard !def.architecture.screenText else { throw ExamError.screenText }
        let names = ModelPackage.checkpointNames(modelURL)
        guard let ckpt = checkpoint ?? def.activeCheckpoint.flatMap({ names.contains($0) ? $0 : nil }) ?? names.last else {
            throw ExamError.notTrained(def.name)
        }
        let a = def.architecture
        let model = PolicyModel(architecture: a, actions: def.actions, reinforcement: def.reinforcement != nil)
        try model.loadWeights(from: modelURL.appendingPathComponent(ModelPackage.checkpoints).appendingPathComponent(ckpt).appendingPathComponent(ModelPackage.weights))
        model.train(false)
        model.convert(to: .bfloat16)

        let texts = TextTable()
        log("Reading \(heldOut.count) held-out recordings")
        let recs = try DatasetBuilder.prepare(urls: heldOut, model: def, cacheRoot: cacheRoot, texts: texts, log: log)
        guard !recs.isEmpty else { throw ExamError.noRecordings }
        var table: MLXArray?
        if def.usesInstructions, texts.count > 0, let enc = encoderFactory() {
            try texts.embedAll(with: enc)
            table = concatenated([MLXArray(texts.embeddings.flatMap { $0 }, [texts.count, enc.dimension]), MLXArray.zeros([1, enc.dimension])], axis: 0)
        }
        let length = a.contextSteps
        var set = TrainingDataset(recordings: recs, length: length, frameSize: a.frameWidth, frameHeight: a.frameHeight, slots: def.actions.slotCount,
                                  absoluteCursor: def.actions.mouseMode == .absolute)
        set.views = a.extraViews
        if a.usesPlans { set.actPerLook = a.actStepsPerLook; set.planSteps = a.planSteps; set.space = def.actions; set.labelDelay = a.labelDelaySteps }
        let freq = Validator.labelFrequencies(frequencyTimelines(frequencyRecordings, def: def), space: def.actions)
        let validator = Validator(dataset: set, space: def.actions, frequencies: freq, maxClips: max(1, settings.maxClips))
        let planValidator = a.usesPlans ? PlanValidator(dataset: set, space: def.actions, maxClips: max(1, settings.maxClips)) : nil
        log("Scoring \(validator.clips.count) clips of \(Int(a.memorySeconds)) s")
        let dim = a.textEmbeddingDim
        let embedOne: (ClipData) -> (MLXArray, MLXArray) = { c in
            let present = MLXArray(c.text.map { $0 >= 0 && table != nil }, [1, length])
            guard let table else { return (MLXArray.zeros([1, length, dim]), present) }
            let rows = MLXArray(c.text.map { $0 >= 0 ? $0 : Int32(table.dim(0) - 1) })
            return (table.take(rows, axis: 0).reshaped(1, length, dim), present)
        }
        let stepNumber = ModelPackage.checkpointState(modelURL, name: ckpt)?.step ?? def.trainedSteps
        let metrics = planValidator.map { v in
            v.run(model: model, embed: embedOne, views: { c in [c].viewInputs(a.extraViews, length: length).map { $0.inputs(from: $0.arrays) } }, step: stepNumber)
        } ?? validator.run(
            model: model,
            embed: { c in
                let present = MLXArray(c.text.map { $0 >= 0 && table != nil }, [1, length])
                guard let table else { return (MLXArray.zeros([1, length, dim]), present) }
                let rows = MLXArray(c.text.map { $0 >= 0 ? $0 : Int32(table.dim(0) - 1) })
                return (table.take(rows, axis: 0).reshaped(1, length, dim), present)
            },
            language: { c in
                guard a.literalTyping else { return nil }
                let bytes = c.text.flatMap { id in LanguageInputs.bytes(id >= 0 ? texts.strings[Int(id)] : nil, length: a.typingBytes) }
                return LanguageInputs(typingBytes: MLXArray(bytes, [1, length, a.typingBytes]))
            },
            views: { c in [c].viewInputs(a.extraViews, length: length).map { $0.inputs(from: $0.arrays) } },
            step: ModelPackage.checkpointState(modelURL, name: ckpt)?.step ?? def.trainedSteps)
        guard let metrics else { throw ExamError.noRecordings }
        var record = ExamRecord(modelID: def.id, modelName: def.name, checkpoint: ckpt,
                                checkpointStep: ModelPackage.checkpointState(modelURL, name: ckpt)?.step,
                                kind: .recordings(folders: folders), settings: settings)
        record.offline = metrics
        record.heldOut = recs.map { $0.url.lastPathComponent }
        MLX.GPU.clearCache()
        return record
    }

    /// Per-recording classes and loss masks from the input timelines only (no frames are read).
    static func frequencyTimelines(_ urls: [URL], def: ModelDefinition) -> [(classes: [[Int32]], mask: [Bool])] {
        urls.compactMap { url in
            guard let meta = try? RecordingIO.readMeta(url), let frames = try? RecordingIO.readFrames(url),
                  let events = try? RecordingIO.readTrainingEvents(url, meta: meta) else { return nil }
            let steps = TimelineBuilder.build(frames: frames, events: events, meta: meta, annotations: RecordingIO.readAnnotations(url),
                                              rateHz: def.architecture.stepRateHz)
            return (steps.map { def.actions.encode($0.action) }, steps.map { !$0.modelControlled && !$0.excluded })
        }
    }
}
