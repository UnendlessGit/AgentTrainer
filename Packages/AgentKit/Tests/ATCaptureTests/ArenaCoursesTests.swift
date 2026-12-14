@testable import ATCapture
@testable import ATCore
import Foundation
import XCTest

final class ArenaCoursesTests: XCTestCase {
    func play(_ mode: ArenaGame.Mode, seed: UInt64, seconds: Double = 30, policy: (ArenaGame, inout SplitMix64) -> TimestepAction) -> ArenaGame {
        let g = ArenaGame(mode: mode, seed: seed)
        var rng = SplitMix64(seed &+ 5)
        for _ in 0 ..< Int(seconds * 30) { g.step(policy(g, &rng), dt: 1.0 / 30) }
        return g
    }

    func randomAction(_ mode: ArenaGame.Mode) -> (ArenaGame, inout SplitMix64) -> TimestepAction {
        { _, rng in var a = TimestepAction(); a.keys = Set(mode.keys.filter { _ in rng.next() % 3 == 0 }); return a }
    }

    func testDriveExpertLapsWithoutCrashingAndBeatsRandom() {
        for seed: UInt64 in [1, 2, 3] {
            let e = play(.drive, seed: seed) { g, _ in g.expertAction() }
            XCTAssertGreaterThan(e.score, 20, "seed \(seed)")
            XCTAssertEqual(e.failures, 0, "seed \(seed)")
            let r = play(.drive, seed: seed, policy: randomAction(.drive))
            XCTAssertLessThan(r.score, e.score / 4)
        }
    }

    func testJumpExpertClearsObstaclesWithoutFalling() {
        for seed: UInt64 in [1, 2, 3] {
            let e = play(.jump, seed: seed) { g, _ in g.expertAction() }
            XCTAssertGreaterThan(e.score, 10, "seed \(seed)")
            XCTAssertEqual(e.failures, 0, "seed \(seed)")
        }
    }

    func testDrivingStraightOffTheRoadIsACrashAndRespawns() {
        // full throttle, hard right: leaves the road within a few seconds
        let g = play(.drive, seed: 4, seconds: 8) { _, _ in var a = TimestepAction(); a.keys = ["w", "d"]; return a }
        XCTAssertGreaterThan(g.failures, 0)
        XCTAssertNotNil(g.goalDistance)
    }

    func testJumpCoversEveryObstacleTypeAndNaiveStrategiesFail() {
        var kinds = Set<String>()
        for seed: UInt64 in 20 ..< 26 {
            let e = play(.jump, seed: seed, seconds: 60) { g, _ in g.expertAction() }
            XCTAssertEqual(e.failures, 0, "seed \(seed)")
            let j = e.jump!
            for o in j.obstacles[0 ..< j.next] {
                kinds.insert(o.kind == .gap ? (o.beam != nil ? "gap+beam" : o.width > JumpState.sprintGap ? "wide gap" : "gap") : "\(o.kind)")
            }
            // never jumping: stuck at the first wall or falling into gaps
            let run = play(.jump, seed: seed, seconds: 60) { _, _ in var a = TimestepAction(); a.keys = ["d"]; return a }
            XCTAssertLessThan(run.score, e.score / 3, "seed \(seed)")
            // always jumping as high as possible: bumps into beams
            let spam = play(.jump, seed: seed, seconds: 60) { g, _ in var a = TimestepAction(); a.keys = g.steps % 20 < 12 ? ["d", "shift", "space"] : ["d", "shift"]; return a }
            XCTAssertGreaterThan(spam.failures, 0, "seed \(seed)")
        }
        XCTAssertEqual(kinds, ["gap", "wide gap", "gap+beam", "wall", "beam"])
    }

    func testHoldingSpaceLongerJumpsHigher() {
        func apex(hold: Int) -> Double {
            var j = JumpState(rng: SplitMix64(1), expertRng: SplitMix64(2))
            var top = 0.0
            for i in 0 ..< 40 { _ = j.step(i < hold ? ["space"] : [], dt: 1.0 / 30); top = max(top, j.y) }
            return top
        }
        XCTAssertLessThan(apex(hold: 1), 0.12)
        XCTAssertGreaterThan(apex(hold: 20), 0.27)
        XCTAssertLessThan(apex(hold: 4), apex(hold: 8))
    }

    func testDeterministicPerSeed() {
        let a = play(.drive, seed: 9) { g, _ in g.expertAction() }, b = play(.drive, seed: 9) { g, _ in g.expertAction() }
        XCTAssertEqual(a.score, b.score)
        XCTAssertEqual(a.debugState, b.debugState)
        let c = play(.jump, seed: 9) { g, _ in g.expertAction() }, d = play(.jump, seed: 9) { g, _ in g.expertAction() }
        XCTAssertEqual(c.debugState, d.debugState)
    }
}
