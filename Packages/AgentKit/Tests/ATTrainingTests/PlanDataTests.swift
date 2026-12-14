@testable import ATCapture
@testable import ATCore
@testable import ATLanguage
@testable import ATModel
@testable import ATTraining
import MLX
import MLXNN
import MLXOptimizers
import XCTest

final class PlanDataTests: XCTestCase {
    func testClipsLineUpLooksPlansAndHistory() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("plan-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let url = try ArenaRecorder.generate(mode: .jump, seconds: 8, rateHz: 30, seed: 3, destination: dir, name: "j")
        var def = ModelDefinition.make(.tiny, name: "p")
        def.architecture.stepRateHz = 30; def.architecture.hands = .plans; def.architecture.lookRateHz = 10
        def.architecture.memorySeconds = 2; def.architecture.planSeconds = 0.25
        let a = def.architecture
        let recs = try DatasetBuilder.prepare(urls: [url], model: def, cacheRoot: dir, texts: TextTable(), forTraining: true) { _ in }
        let rec = recs[0]
        XCTAssertEqual(rec.planRows.count, rec.stepCount)
        let set = TrainingDataset(recordings: recs, length: a.contextSteps, frameSize: a.frameSize, slots: def.actions.slotCount, absoluteCursor: false)
        set.actPerLook = a.actStepsPerLook; set.planSteps = a.planSteps; set.space = def.actions
        XCTAssertEqual(set.span, 20 * 3)
        let loader = ClipLoader(dataset: set, seed: 1)
        defer { loader.stop() }
        let ref = ClipRef(recording: 0, start: 30)
        let clip = try loader.loadPlan(ref)
        let T = a.contextSteps, H = a.planSteps, A = def.actions.planWidth
        XCTAssertEqual(clip.frames.count, T * a.frameSize * a.frameSize * 3)
        XCTAssertEqual(clip.planTargets.count, T * H * A)
        for t in [0, 7, T - 1] {
            let look = 30 + t * 3
            for h in [0, H - 1] where look + h < rec.stepCount {
                XCTAssertEqual(Array(clip.planTargets[((t * H + h) * A) ..< ((t * H + h + 1) * A)]), rec.planRows[look + h], "t \(t) h \(h)")
            }
            // what Run plays from this look (its first 3 act steps): the next look reads it as "since the last look"
            XCTAssertEqual(Array(clip.planHistory[(t * A) ..< ((t + 1) * A)]), def.actions.planSummary(rec.planRows[look ..< look + 3]))
        }
        // the expert holds D the whole time: every target row has D held
        let d = def.actions.keys.firstIndex(of: "d")!
        XCTAssertTrue((0 ..< T).allSatisfy { clip.planTargets[($0 * H) * A + d] == 1 })
    }

    /// One act step per look and a one-step plan: the plan loader must give exactly Classic's frames,
    /// and targets that are Classic's actions.
    func testOneStepPlansSeeWhatClassicSees() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("plan1-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let url = try ArenaRecorder.generate(mode: .drive, seconds: 8, rateHz: 30, seed: 5, destination: dir, name: "d")
        var def = ModelDefinition.make(.tiny, name: "p")
        def.architecture.stepRateHz = 30; def.architecture.memorySeconds = 2; def.architecture.pastActions = .off
        let classicDef = def
        def.architecture.hands = .plans; def.architecture.lookRateHz = 30; def.architecture.planSeconds = 0.03
        XCTAssertEqual(def.architecture.planSteps, 1)
        let a = def.architecture
        let pr = try DatasetBuilder.prepare(urls: [url], model: def, cacheRoot: dir, texts: TextTable(), forTraining: true) { _ in }
        let cr = try DatasetBuilder.prepare(urls: [url], model: classicDef, cacheRoot: dir, texts: TextTable(), forTraining: true) { _ in }
        let ps = TrainingDataset(recordings: pr, length: a.contextSteps, frameSize: a.frameSize, slots: def.actions.slotCount, absoluteCursor: false)
        ps.actPerLook = 1; ps.planSteps = 1; ps.space = def.actions
        let cs = TrainingDataset(recordings: cr, length: classicDef.architecture.contextSteps, frameSize: a.frameSize, slots: def.actions.slotCount, absoluteCursor: false)
        XCTAssertEqual(ps.length, cs.length)
        let pl = ClipLoader(dataset: ps, seed: 1), cl = ClipLoader(dataset: cs, seed: 1)
        defer { pl.stop(); cl.stop() }
        let ref = ClipRef(recording: 0, start: 40)
        let p = try pl.loadPlan(ref), c = try cl.load(ref)
        XCTAssertEqual(p.frames, c.frames, "the same frames")
        let A = def.actions.planWidth, S = def.actions.slotCount
        for t in 0 ..< ps.length where p.planMask[t] > 0 {
            let row = Array(p.planTargets[t * A ..< (t + 1) * A])
            let classic = def.actions.planRow(def.actions.decode(Array(c.classes[t * S ..< (t + 1) * S])))
            XCTAssertEqual(Array(row[0 ..< def.actions.planHeldCount]), Array(classic[0 ..< def.actions.planHeldCount]), "step \(t): the same keys")
        }
        XCTAssertTrue(p.planTargets.contains { $0 > 0.5 }, "some keys are held in the clip")
    }

    func testPlanLoss() {
        let s = ActionSpaceConfig.gameDefault
        let A = s.planWidth, nH = s.planHeldCount
        var t = [Float](repeating: 0, count: 2 * A); t[3] = 1; t[A + 3] = 1; t[nH] = 0.5
        let targets = MLXArray(t, [1, 1, 2, A])
        var good = [Float](repeating: -12, count: 2 * A); good[3] = 12; good[A + 3] = 12
        good[nH] = atanh(0.5); good[nH + 1] = 0; good[A + nH] = 0; good[A + nH + 1] = 0
        let mask = MLXArray([Float(1), 1], [1, 1, 2])
        let lGood = PlanLoss.compute(MLXArray(good, [1, 1, 2, A]), targets: targets, mask: mask, space: s).total.item(Float.self)
        let lBad = PlanLoss.compute(MLXArray.zeros([1, 1, 2, A]), targets: targets, mask: mask, space: s).total.item(Float.self)
        XCTAssertLessThan(lGood, 0.01)
        XCTAssertGreaterThan(lBad, 10)
        // masked steps don't count
        let half = PlanLoss.compute(MLXArray(good, [1, 1, 2, A]), targets: MLXArray.zeros([1, 1, 2, A]), mask: MLXArray([Float(0), 0], [1, 1, 2]), space: s).total.item(Float.self)
        XCTAssertEqual(half, 0)
    }
}
