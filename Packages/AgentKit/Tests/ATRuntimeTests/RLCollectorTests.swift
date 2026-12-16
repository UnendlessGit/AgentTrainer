@testable import ATCore
@testable import ATRuntime
import Foundation
import MLX
import XCTest

final class RLCollectorTests: XCTestCase {
    let schema = RLSchema(inputs: [RLInputSpec(name: "pad.x", min: -10, max: 10), RLInputSpec(name: "speed", min: 0, max: 20)])
    var counter: UInt16 = 0

    func frame(_ state: RLBar.State, episode: UInt16, reward: Float, reason: RLBar.EndReason = .none, left: Double? = 10, values: [Float] = [0.5, -0.25],
               limit: Double? = 10) -> RLBar.Frame {
        counter &+= 1
        let chunks = schema.chunks()
        let i = Int(counter) % chunks.count
        let c = chunks[i] + Array(repeating: 0, count: RLBar.chunkBytes - chunks[i].count)
        var f = RLBar.Frame(state: state, endReason: reason, counter: counter, episode: episode, timeLeft: limit == nil ? nil : state == .playing ? left : 0, timeLimit: limit,
                            reward: reward, schemaHash: schema.hash, chunkIndex: i, chunkCount: chunks.count, chunk: c, values: values)
        f.rect = CGRect(x: 0, y: 900, width: 1000, height: 100)
        return f
    }

    func testRecordsAnEpisodeWithPerDecisionRewards() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("rlc-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        var names: [String] = []
        var goes = 0
        let c = RLCollector(directory: dir, frameSize: 8, slotCount: 3, stepRateHz: 20, usesActionHistory: false,
                            assignSlots: { new in names = new; return new.indices.map { $0 + 10 } }, pressGo: { goes += 1 })
        var kept: [RLEpisodeMeta] = []
        c.onEpisode = { meta, _ in kept.append(meta) }
        let size = CGSize(width: 1000, height: 1000)
        // waiting: the schema arrives over a few frames, then the collector presses go once
        for _ in 0 ..< 6 { let t = c.handle(frame(.waiting, episode: 0, reward: 0), frameSize: size, controllable: true); XCTAssertFalse(t.act) }
        XCTAssertEqual(names, ["pad.x", "speed", RLCollector.timeInputName])
        XCTAssertEqual(goes, 1)
        XCTAssertEqual(c.currentStatus.phase, .waiting)
        // the episode: the game already charged a little before the first decision (running totals
        // -0.01, +1, +2.5, +2), success with +10 at the end
        let totals: [Float] = [-0.01, 1, 2.5, 2]
        let rgb = Data(repeating: 7, count: 8 * 8 * 3)
        for (k, r) in totals.enumerated() {
            let t = c.handle(frame(.playing, episode: 1, reward: r, left: 10 - Double(k)), frameSize: size, controllable: true)
            XCTAssertTrue(t.act)
            XCTAssertEqual(t.newEpisode, k == 0)
            XCTAssertEqual(t.masks.first?.minY ?? 0, 0.9, accuracy: 1e-9)
            XCTAssertEqual(t.observation?.present.asArray(Bool.self), [true, true, true])
            c.record(frame: rgb, classes: [Int32(k), 0, 1])
        }
        _ = c.handle(frame(.ended, episode: 1, reward: 12, reason: .success), frameSize: size, controllable: true)
        XCTAssertEqual(kept.count, 1)
        let ep = try RLEpisode(directory: try FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil).first!)
        XCTAssertEqual(ep.meta.steps, 4)
        XCTAssertEqual(ep.meta.endReason, .success)
        XCTAssertTrue(ep.meta.terminal)
        XCTAssertEqual(ep.meta.reward, 12)
        XCTAssertEqual(ep.rewards.reduce(0, +), 12.01, accuracy: 1e-4) // everything after the first decision
        // each decision gets the reward that followed it; the last one gets the final +10
        XCTAssertEqual(ep.rewards[0], 1.01, accuracy: 1e-5)
        XCTAssertEqual(Array(ep.rewards[1...]), [1.5, -0.5, 10])
        XCTAssertEqual(ep.meta.inputSlots, [10, 11, 12])
        XCTAssertEqual(ep.inputs[0], 0.5)
        XCTAssertEqual(ep.inputs[2], 1, accuracy: 1e-6) // time left 10/10 → 1
        XCTAssertEqual(ep.actions.count, 12)
    }

    func testTakeoverDiscardsTheEpisode() {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("rlc-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let c = RLCollector(directory: dir, frameSize: 8, slotCount: 3, stepRateHz: 20, usesActionHistory: false,
                            assignSlots: { $0.indices.map { $0 } }, pressGo: {})
        var discarded: [String] = []
        c.onDiscard = { discarded.append($0) }
        let size = CGSize(width: 1000, height: 1000)
        for _ in 0 ..< 6 { _ = c.handle(frame(.waiting, episode: 0, reward: 0), frameSize: size, controllable: true) }
        _ = c.handle(frame(.playing, episode: 1, reward: 0), frameSize: size, controllable: true)
        c.record(frame: Data(repeating: 0, count: 192), classes: [0, 0, 0])
        let t = c.handle(frame(.playing, episode: 1, reward: 1), frameSize: size, controllable: false)
        XCTAssertFalse(t.act)
        XCTAssertEqual(discarded.count, 1)
        // still the same episode: not recorded again when control comes back mid-way
        _ = c.handle(frame(.playing, episode: 1, reward: 1), frameSize: size, controllable: true)
        _ = c.handle(frame(.ended, episode: 1, reward: 3, reason: .failure), frameSize: size, controllable: true)
        XCTAssertEqual(c.episodesKept, 0)
        // holding: no go while the model updates
        c.setHold(true)
        var goes = 0
        _ = goes
        _ = c.handle(frame(.waiting, episode: 1, reward: 3), frameSize: size, controllable: true)
        XCTAssertEqual(c.currentStatus.phase, .holding)
    }

    /// Running out of the game's time is a real end when the model sees the time left, and each
    /// decision keeps the log-probability and value the playing policy had.
    func testTimeUpIsAnEndWithTimeAsAnInputAndStatsAreStored() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("rlc-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let c = RLCollector(directory: dir, frameSize: 8, slotCount: 3, stepRateHz: 20, usesActionHistory: false,
                            assignSlots: { $0.indices.map { $0 } }, pressGo: {})
        let size = CGSize(width: 1000, height: 1000)
        for _ in 0 ..< 6 { _ = c.handle(frame(.waiting, episode: 0, reward: 0), frameSize: size, controllable: true) }
        for k in 0 ..< 3 {
            _ = c.handle(frame(.playing, episode: 1, reward: Float(k), left: 10 - Double(k)), frameSize: size, controllable: true)
            c.record(frame: Data(repeating: 0, count: 192), classes: [0, 0, 0], logProb: -Float(k) - 1, value: Float(k) / 2)
        }
        _ = c.handle(frame(.ended, episode: 1, reward: 3, reason: .timeout), frameSize: size, controllable: true)
        let ep = try RLEpisode(directory: try FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil).first!)
        XCTAssertTrue(ep.meta.terminal)
        XCTAssertNil(ep.meta.bootstrapValue)
        XCTAssertEqual(ep.behaviorLogProbs, [-1, -2, -3])
        XCTAssertEqual(ep.behaviorValues, [0, 0.5, 1])
    }

    /// An episode cut off by the length cap keeps the value estimate of the state it stopped in.
    func testCutOffKeepsTheValueOfWhereItStopped() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("rlc-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let c = RLCollector(directory: dir, frameSize: 8, slotCount: 3, stepRateHz: 20, usesActionHistory: false,
                            assignSlots: { $0.indices.map { $0 } }, pressGo: {})
        var kept: [RLEpisodeMeta] = []
        c.onEpisode = { meta, _ in kept.append(meta) }
        let size = CGSize(width: 1000, height: 1000)
        for _ in 0 ..< 6 { _ = c.handle(frame(.waiting, episode: 0, reward: 0, limit: nil), frameSize: size, controllable: true) }
        for k in 0 ..< 2 {
            XCTAssertTrue(c.handle(frame(.playing, episode: 1, reward: Float(k), limit: nil), frameSize: size, controllable: true).act)
            c.record(frame: Data(repeating: 0, count: 192), classes: [0, 0, 0], logProb: -1, value: 1)
        }
        // the cap goes on only now: a slow first two decisions must not already count as cut off
        c.maxEpisodeSeconds = 0.05
        Thread.sleep(forTimeInterval: 0.08)
        XCTAssertTrue(c.handle(frame(.playing, episode: 1, reward: 2, limit: nil), frameSize: size, controllable: true).act)
        c.record(frame: Data(repeating: 0, count: 192), classes: [0, 0, 0], logProb: -1, value: 7)
        XCTAssertEqual(kept.count, 1)
        XCTAssertEqual(kept.first?.steps, 2)
        XCTAssertEqual(kept.first?.terminal, false)
        XCTAssertEqual(kept.first?.bootstrapValue, 7)
        let ep = try RLEpisode(directory: try FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil).first!)
        XCTAssertEqual(ep.rewards, [1, 1]) // the last decision still gets what followed it
    }

    func testJoiningMidEpisodeDoesNotRecordIt() {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("rlc-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let c = RLCollector(directory: dir, frameSize: 8, slotCount: 3, stepRateHz: 20, usesActionHistory: false,
                            assignSlots: { $0.indices.map { $0 } }, pressGo: {})
        let size = CGSize(width: 1000, height: 1000)
        // first sight is an episode already 5 s in with reward 3
        for _ in 0 ..< 6 { _ = c.handle(frame(.playing, episode: 4, reward: 3, left: 5), frameSize: size, controllable: true) }
        XCTAssertFalse(c.currentStatus.recording)
    }

    func testEpisodeResultsForExamsWithoutSavingEpisodes() {
        let c = RLCollector(directory: nil, frameSize: 8, slotCount: 3, stepRateHz: 20, usesActionHistory: false,
                            assignSlots: { $0.map { _ in nil } }, pressGo: {})
        var results: [RLCollector.EpisodeResult] = []
        c.onEpisodeResult = { results.append($0) }
        let size = CGSize(width: 1000, height: 1000)
        for _ in 0 ..< 6 { _ = c.handle(frame(.waiting, episode: 0, reward: 0), frameSize: size, controllable: true) }
        // episode 1: seen from its start, ends in failure
        for k in 0 ..< 4 { _ = c.handle(frame(.playing, episode: 1, reward: Float(k), left: 10 - Double(k)), frameSize: size, controllable: true) }
        _ = c.handle(frame(.ended, episode: 1, reward: -2, reason: .failure), frameSize: size, controllable: true)
        XCTAssertEqual(results.count, 1)
        XCTAssertEqual(results[0].reward, -2)
        XCTAssertEqual(results[0].endReason, .failure)
        XCTAssertEqual(results[0].steps, 3)
        // episode 2: the person takes over half-way: not scored
        for _ in 0 ..< 2 { _ = c.handle(frame(.waiting, episode: 1, reward: 0), frameSize: size, controllable: true) }
        _ = c.handle(frame(.playing, episode: 2, reward: 0), frameSize: size, controllable: true)
        _ = c.handle(frame(.playing, episode: 2, reward: 1, left: 9), frameSize: size, controllable: false)
        _ = c.handle(frame(.ended, episode: 2, reward: 5, reason: .success), frameSize: size, controllable: true)
        XCTAssertEqual(results.count, 1)
        // episode 3: success
        for _ in 0 ..< 2 { _ = c.handle(frame(.waiting, episode: 2, reward: 0), frameSize: size, controllable: true) }
        _ = c.handle(frame(.playing, episode: 3, reward: 0), frameSize: size, controllable: true)
        _ = c.handle(frame(.waiting, episode: 3, reward: 7, reason: .success), frameSize: size, controllable: true)
        XCTAssertEqual(results.map(\.endReason), [.failure, .success])
        XCTAssertEqual(results.last?.reward, 7)
    }
}
