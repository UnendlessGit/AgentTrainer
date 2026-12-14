@testable import ATCore
@testable import ATModel
@testable import ATTraining
import MLX
import XCTest

final class StepWeightsTests: XCTestCase {
    let space = ActionSpaceConfig.gameDefault
    func step(_ keys: [Int32], x: Int32? = nil) -> [Int32] {
        var c = [Int32](repeating: 0, count: space.slotCount)
        for (i, k) in keys.sorted().enumerated() { c[i] = k }
        c[space.keySlots + space.pointerSlots] = x ?? Int32(space.zeroXClass)
        c[space.keySlots + space.pointerSlots + 1] = Int32(space.zeroYClass)
        return c
    }

    func testChangesAndRepeats() {
        let classes = [step([1]), step([1]), step([1]), step([1, 2]), step([1, 2]), step([])]
        let w = StepWeights.weights(classes: classes, mask: Array(repeating: true, count: 6), space: space, changeWeight: 3, repeatDecay: 0.5)
        XCTAssertEqual(w, [1, 0.5, 0.25, 3, 0.5, 3])   // a change, then the same again (k = 2)
        var mask = Array(repeating: true, count: 6); mask[3] = false
        XCTAssertEqual(StepWeights.weights(classes: classes, mask: mask, space: space, changeWeight: 1, repeatDecay: 1)[3], 0)
        // floor at 5%
        let long = Array(repeating: step([1]), count: 12)
        XCTAssertEqual(StepWeights.weights(classes: long, mask: Array(repeating: true, count: 12), space: space, changeWeight: 1, repeatDecay: 0.5).last, 0.05)
    }

    func testIdleStretchesKeepTheirFirstHalfSecond() {
        // 10 Hz: 1 s of keys, 3 s idle, 0.5 s of mouse movement, 1 s idle
        var classes = Array(repeating: step([1]), count: 10)
        classes += Array(repeating: step([]), count: 30)
        classes += Array(repeating: step([], x: Int32(space.zeroXClass + 2)), count: 5)
        classes += Array(repeating: step([]), count: 10)
        let m = StepWeights.skipIdle(classes: classes, mask: Array(repeating: true, count: classes.count), space: space, rate: 10, afterSeconds: 2)
        XCTAssertTrue(m[0 ..< 15].allSatisfy { $0 })         // keys + first 0.5 s of idle
        XCTAssertTrue(m[15 ..< 40].allSatisfy { !$0 })       // the rest of the 3 s idle stretch
        XCTAssertTrue(m[40 ..< 55].allSatisfy { $0 })        // movement, then 1 s idle (shorter than 2 s)
    }

    func testPreviousActionLoss() {
        // keys {1, 3} at t = 0, nothing at t = 1; logits favouring exactly those sets score better
        let s = space
        let C = s.keyClasses + s.pointerClasses + s.xClasses + s.yClasses
        let acts = MLXArray(step([1, 3]) + step([]) + step([]), [1, 3, s.slotCount])
        var good = [Float](repeating: 0, count: 3 * C)
        good[1 * C + 1] = 6; good[1 * C + 3] = 6                         // t = 1 predicts {1, 3}
        good[2 * C + 0] = 6                                                // t = 2 predicts "none"
        let x0 = s.keyClasses + s.pointerClasses, y0 = x0 + s.xClasses
        for t in 1 ..< 3 { good[t * C + s.keyClasses] = 6; good[t * C + x0 + s.zeroXClass] = 6; good[t * C + y0 + s.zeroYClass] = 6 }
        let mask = MLXArray([true, true, true]).reshaped(1, 3)
        let lGood = PolicyLoss.previousAction(MLXArray(good, [1, 3, C]), actions: acts, mask: mask, keep: nil, space: s).item(Float.self)
        let lFlat = PolicyLoss.previousAction(MLXArray.zeros([1, 3, C]), actions: acts, mask: mask, keep: nil, space: s).item(Float.self)
        XCTAssertLessThan(lGood, lFlat * 0.3)
        // where the previous action was visible, it doesn't count
        let keepAll = MLXArray([true, true, true]).reshaped(1, 3)
        XCTAssertEqual(PolicyLoss.previousAction(MLXArray.zeros([1, 3, C]), actions: acts, mask: mask, keep: keepAll, space: s).item(Float.self), 0)
    }
}
