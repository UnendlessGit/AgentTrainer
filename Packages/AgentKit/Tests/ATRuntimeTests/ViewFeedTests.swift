@testable import ATCore
@testable import ATRuntime
import CoreVideo
import Foundation
import XCTest

final class ViewFeedTests: XCTestCase {
    /// A camera view that shows a game's data bar gets it blacked out (the model must not read rewards).
    func testFindsTheDataBarInAView() throws {
        let w = 1600, h = 1000
        var pb: CVPixelBuffer?
        CVPixelBufferCreate(nil, w, h, kCVPixelFormatType_32BGRA, nil, &pb)
        let buffer = try XCTUnwrap(pb)
        CVPixelBufferLockBaseAddress(buffer, [])
        let base = CVPixelBufferGetBaseAddress(buffer)!, bpr = CVPixelBufferGetBytesPerRow(buffer)
        memset(base, 90, bpr * h) // grey "game"
        let frame = RLBar.Frame(state: .playing, counter: 3, episode: 2, reward: 1.5, values: [0.2, -0.4])
        let cell = 8, columns = 191
        let rows = RLBar.rows(columns: columns, inputs: 2)
        RLBar.render(frame, columns: columns, cell: cell, x: (w - columns * cell) / 2, y: h - (rows + 3) * cell,
                     into: base, width: w, height: h, bytesPerRow: bpr)
        CVPixelBufferUnlockBaseAddress(buffer, [])

        let feed = ViewFeed(views: [], findsBars: true)
        var mask: CGRect?
        for _ in 0 ..< 6 { mask = feed.barMask("rear", buffer) ?? mask } // the scanner searches every few frames
        let m = try XCTUnwrap(mask, "the bar should be found")
        XCTAssertGreaterThan(m.minY, 0.85)
        XCTAssertLessThanOrEqual(m.maxY, 1.0001)
        XCTAssertNil(ViewFeed(views: [], findsBars: false).barMask("rear", buffer), "only looked for in game environments")
    }
}
