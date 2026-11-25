@testable import ATCore
@testable import ATRuntime
import ATModel
import Foundation
import MLX
import XCTest

final class RLCollectorTests: XCTestCase {
    let schema = RLSchema(inputs: [RLInputSpec(name: "pad.x", min: -10, max: 10), RLInputSpec(name: "speed", min: 0, max: 20)])
    var counter: UInt16 = 0

    func frame(_ state: RLBar.State, episode: UInt16, reward: Float, reason: RLBar.EndReason = .none, left: Double? = 10, values: [Float] = [0.5, -0.25]) -> RLBar.Frame {
        counter &+= 1
        let chunks = schema.chunks()
        let i = Int(counter) % chunks.count
        let c = chunks[i] + Array(repeating: 0, count: RLBar.chunkBytes - chunks[i].count)
        var f = RLBar.Frame(state: state, endReason: reason, counter: counter, episode: episode, timeLeft: state == .playing ? left : 0, timeLimit: 10,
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
}

/// Judge-only RL: episodes on a timer, the reset key between them, the Judge's verdicts as rewards.
final class JudgeEpisodeTests: XCTestCase {
    func testJudgeOnlyEpisodesRunOnATimerWithJudgeRewards() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("judge-rl-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let size = 64
        let judge = JudgeModel(frameSize: size, context: 4, grayscale: false)
        eval(judge)
        let info = JudgeInfo(checkpoint: "test", frameSize: size, grayscale: false, every: 2, context: 4, rateHz: 10,
                             recordings: 1, goodSeconds: 1, badSeconds: 1, neutralSeconds: 1, steps: 1, seconds: 1)
        let c = RLCollector(directory: dir, frameSize: size, slotCount: 2, stepRateHz: 20, usesActionHistory: false,
                            assignSlots: { $0.map { _ in 0 } }, pressGo: {})
        c.judge = JudgeScorer(judge: judge, info: info)
        var r = RewardSettings()
        r.source = .judge; r.episodeSeconds = 0.4; r.resetKey = "r"; r.resetWaitSeconds = 0.1; r.judgeStrength = 2
        c.rewards = r
        var pressed: [UInt16] = []
        c.pressKey = { pressed.append($0) }
        var kept: [(RLEpisodeMeta, URL)] = []
        c.onEpisode = { kept.append(($0, $1)) }
        let rgb = Data((0 ..< size * size * 3).map { UInt8($0 % 251) })
        let start = Date()
        var newEpisodes = 0
        while kept.count < 2, Date().timeIntervalSince(start) < 5 {
            let t = c.handle(nil, frameSize: .zero, controllable: true)
            if t.newEpisode { newEpisodes += 1 }
            if t.act { c.record(frame: rgb, classes: [1, 0]) }
            Thread.sleep(forTimeInterval: 0.02)
        }
        XCTAssertEqual(kept.count, 2, "two timed episodes")
        XCTAssertGreaterThanOrEqual(newEpisodes, 2, "an episode too short to keep (a slow machine) is simply not kept")
        XCTAssertTrue(pressed.allSatisfy { $0 == KeyCatalog.info("r")!.keyCode } && pressed.count >= 1, "the reset key is pressed between episodes")
        let (meta, url) = kept[0]
        XCTAssertEqual(meta.endReason, .timeout)
        XCTAssertFalse(meta.terminal)
        XCTAssertEqual(meta.seconds, 0.4, accuracy: 0.1)
        let ep = try RLEpisode(directory: url)
        XCTAssertEqual(ep.meta.inputSlots, [])
        XCTAssertGreaterThan(ep.rewards.filter { $0 != 0 }.count, 2, "the Judge rewards decisions")
        XCTAssertEqual(Double(ep.rewards.reduce(0, +)), meta.reward, accuracy: 1e-4, "the episode's reward is the Judge's sum")
        // every reward is within the Judge's strength per decision
        XCTAssertTrue(ep.rewards.allSatisfy { abs($0) <= 2 / 20 + 1e-6 })
    }
}
