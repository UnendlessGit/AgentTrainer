@testable import ATTraining
import XCTest

final class PressTimingTests: XCTestCase {
    func sets(_ s: String) -> [Set<Int32>] { s.map { $0 == "x" ? [1] : [] } }

    func testOffsetsHoldsAndMisses() {
        var t = PressTiming(window: 3)
        // truth: press at 2 (held 3), press at 10 (held 2); prediction: press at 3 (held 5), nothing near 10
        t.add(pred: sets("...xxxxx........"), truth: sets("..xxx.....xx...."), mask: Array(repeating: true, count: 16))
        XCTAssertEqual(t.presses, 2)
        XCTAssertEqual(t.matched, 1)
        XCTAssertEqual(t.meanOffset!, 1, accuracy: 1e-9)
        XCTAssertEqual(t.meanHoldError!, 2, accuracy: 1e-9)
        XCTAssertEqual(t.missedShare!, 0.5, accuracy: 1e-9)
    }

    func testMaskedPressesAreIgnored() {
        var t = PressTiming(window: 2)
        var mask = Array(repeating: true, count: 8); mask[1] = false
        t.add(pred: sets("........"), truth: sets(".x......"), mask: mask)
        XCTAssertEqual(t.presses, 0)
        XCTAssertNil(t.missedShare)
    }

    func testRuns() {
        let r = PressTiming.runs([[1], [1, 2], [2], [], [1]])
        XCTAssertEqual(r.map { [Int($0.0), $0.1, $0.2] }, [[1, 0, 2], [2, 1, 2], [1, 4, 1]])
    }
}
