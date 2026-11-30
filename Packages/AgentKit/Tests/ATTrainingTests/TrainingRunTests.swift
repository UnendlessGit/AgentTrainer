import ATCore
import Foundation
import MLX
import Testing
@testable import ATTraining

/// Where behaviour training starts: an unfinished run resumes; anything else starts a new run.
@Suite struct TrainingRunTests {
    func package(_ checkpoints: [(name: String, state: CheckpointState?, optimizer: Bool)], active: String? = nil) throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("runs-\(UUID().uuidString).atmodel")
        var def = ModelDefinition(name: "t", initialization: .blank, architecture: PolicyArchitecture.tiny5M, actions: .gameDefault, training: TrainingHyperparameters())
        def.activeCheckpoint = active
        try ModelPackage.write(def, to: url)
        for c in checkpoints {
            let dir = url.appendingPathComponent(ModelPackage.checkpoints).appendingPathComponent(c.name)
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            try Data().write(to: dir.appendingPathComponent(ModelPackage.weights))
            if c.optimizer { try Data().write(to: dir.appendingPathComponent(ModelPackage.optimizer)) }
            if let s = c.state { try JSONEncoder().encode(s).write(to: dir.appendingPathComponent(ModelPackage.state)) }
        }
        return url
    }

    func start(_ url: URL, resumeFrom: String? = nil) throws -> (String?, Bool) {
        let t = Trainer(request: TrainingRequest(modelURL: url, trainRecordings: [], validationRecordings: [], cacheRoot: url, pretrainedRoot: url, resumeFrom: resumeFrom),
                        encoderFactory: { nil }, emit: { _ in })
        let (u, resume) = t.startPoint(try ModelPackage.read(url), totalSteps: 4000)
        return (u?.lastPathComponent, resume)
    }

    func state(_ step: Int, run: Int?) -> CheckpointState {
        CheckpointState(step: step, epoch: 0, trainLoss: nil, validationLoss: nil, rngSeed: 0, dataCursor: 0, runStep: run, runSteps: run == nil ? nil : 4000)
    }

    @Test func unfinishedRunResumes() throws {
        let url = try package([("step-0000500", state(500, run: 500), true)])
        defer { try? FileManager.default.removeItem(at: url) }
        #expect(try start(url) == ("step-0000500", true))
    }

    @Test func finishedRunStartsANewOneFromTheActiveWeights() throws {
        let url = try package([("best", state(3500, run: 3500), false), ("step-0004000", state(4000, run: 4000), true)], active: "best")
        defer { try? FileManager.default.removeItem(at: url) }
        #expect(try start(url) == ("best", false))
    }

    @Test func afterRLStartsANewRunFromRLBest() throws {
        // RL checkpoints have no optimizer state and count RL's gradient steps
        let url = try package([("step-0004000", state(4000, run: 4000), true), ("step-0004600", state(4600, run: nil), false),
                               (RLCheckpoints.best, state(4550, run: nil), false)], active: RLCheckpoints.best)
        defer { try? FileManager.default.removeItem(at: url) }
        #expect(try start(url) == (RLCheckpoints.best, false))
    }

    @Test func pickedCheckpointResumesOnlyIfUnfinished() throws {
        let url = try package([("step-0001000", state(1000, run: 1000), true), ("step-0004000", state(4000, run: 4000), true)])
        defer { try? FileManager.default.removeItem(at: url) }
        #expect(try start(url, resumeFrom: "step-0001000") == ("step-0001000", true))
        #expect(try start(url, resumeFrom: "step-0004000") == ("step-0004000", false))
    }

    @Test func olderCheckpointsWithoutRunInfoStillResume() throws {
        let url = try package([("step-0000300", state(300, run: nil), true)])
        defer { try? FileManager.default.removeItem(at: url) }
        #expect(try start(url) == ("step-0000300", true))
    }
}
