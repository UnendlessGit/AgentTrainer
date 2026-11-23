@testable import ATCore
import XCTest

final class RLBarTests: XCTestCase {
    func sample(inputs n: Int, chunk: [UInt8] = Array(repeating: 7, count: RLBar.chunkBytes)) -> RLBar.Frame {
        RLBar.Frame(state: .playing, counter: 4321, episode: 17, timeLeft: 12.3, timeLimit: 45, reward: -3.25,
                    schemaHash: 0xBEEF, chunkIndex: 2, chunkCount: 9, chunk: chunk,
                    values: (0 ..< n).map { Float(($0 * 37) % 200 - 100) / 100 })
    }

    func testBytesRoundTrip() {
        for n in [0, 1, 13, 150] {
            var f = sample(inputs: n)
            f.endReason = .timeout
            f.flags = 5
            let d = RLBar.decode(RLBar.encode(f))
            XCTAssertNotNil(d)
            XCTAssertEqual(d?.state, .playing)
            XCTAssertEqual(d?.endReason, .timeout)
            XCTAssertEqual(d?.counter, 4321)
            XCTAssertEqual(d?.episode, 17)
            XCTAssertEqual(d?.timeLeft ?? 0, 12.3, accuracy: 0.001)
            XCTAssertEqual(d?.timeLimit, 45)
            XCTAssertEqual(d?.reward, -3.25)
            XCTAssertEqual(d?.values.count, n)
            for (a, b) in zip(d?.values ?? [], f.values) { XCTAssertEqual(a, b, accuracy: 1 / 32767 + 1e-6) }
        }
        var noLimit = sample(inputs: 2)
        noLimit.timeLeft = nil; noLimit.timeLimit = nil
        XCTAssertNil(RLBar.decode(RLBar.encode(noLimit))?.timeLimit)
        // A flipped bit anywhere is caught.
        var bytes = RLBar.encode(sample(inputs: 4))
        bytes[30] ^= 0x10
        XCTAssertNil(RLBar.decode(bytes))
    }

    /// A BGRA frame with a game-like noisy picture and the bar drawn at the bottom.
    func picture(width: Int, height: Int, frame: RLBar.Frame, columns: Int, cell: Int, x: Int, bottomMargin: Int) -> [UInt8] {
        var px = [UInt8](repeating: 0, count: width * height * 4)
        var seed: UInt32 = 12345
        for i in stride(from: 0, to: px.count, by: 4) {
            seed = seed &* 1_664_525 &+ 1_013_904_223
            let v = UInt8(truncatingIfNeeded: seed >> 24)
            px[i] = v; px[i + 1] = v &+ 40; px[i + 2] = v &+ 90; px[i + 3] = 255
        }
        let rows = RLBar.rows(columns: columns, inputs: frame.values.count)
        let y = height - bottomMargin - (rows + 1) * cell
        px.withUnsafeMutableBytes { b in
            RLBar.render(frame, columns: columns, cell: cell, x: x, y: y, into: b.baseAddress!, width: width, height: height, bytesPerRow: width * 4)
        }
        return px
    }

    func testFindsAndReadsTheBar() {
        for (cell, inputs) in [(4, 8), (5, 40), (8, 150)] {
            let w = 1100, h = 700
            var columns = min(201, (w - 60) / cell)
            if columns % 2 == 0 { columns -= 1 }
            let f = sample(inputs: inputs)
            let px = picture(width: w, height: h, frame: f, columns: columns, cell: cell, x: 30, bottomMargin: 2 * cell)
            let found = px.withUnsafeBytes { b in RLBar.find(LumaFrame(base: b.baseAddress!, width: w, height: h, bytesPerRow: w * 4)) }
            XCTAssertNotNil(found, "cell \(cell)")
            XCTAssertEqual(found?.0.values.count, inputs)
            XCTAssertEqual(found?.0.reward, -3.25)
            XCTAssertEqual(found?.1.columns, columns)
            // The mask covers the bar and its margin, and no more than a sliver above it.
            if let r = found?.0.rect {
                let rows = RLBar.rows(columns: columns, inputs: inputs)
                XCTAssertEqual(r.minY, Double(h - 2 * cell - (rows + 2) * cell), accuracy: Double(cell) + 1)
                XCTAssertGreaterThanOrEqual(r.maxY, Double(h - cell))
                XCTAssertLessThanOrEqual(r.minX, 30)
            }
        }
    }

    /// Capture shrinks the window (1728 points → ~1100 pixels): cells land on fractional pixels.
    func testReadsAScaledDownBar() {
        let w = 1728, h = 1117, cell = 8, columns = 211
        let f = sample(inputs: 64)
        let full = picture(width: w, height: h, frame: f, columns: columns, cell: cell, x: 0, bottomMargin: 2 * cell)
        let s = 0.637
        let sw = Int(Double(w) * s), sh = Int(Double(h) * s)
        var small = [UInt8](repeating: 0, count: sw * sh * 4)
        for y in 0 ..< sh {
            for x in 0 ..< sw {
                // box filter over the source pixels this one covers
                let x0 = Int(Double(x) / s), x1 = max(x0 + 1, Int(Double(x + 1) / s)), y0 = Int(Double(y) / s), y1 = max(y0 + 1, Int(Double(y + 1) / s))
                for c in 0 ..< 3 {
                    var sum = 0
                    for yy in y0 ..< min(h, y1) { for xx in x0 ..< min(w, x1) { sum += Int(full[(yy * w + xx) * 4 + c]) } }
                    small[(y * sw + x) * 4 + c] = UInt8(sum / max(1, (min(h, y1) - y0) * (min(w, x1) - x0)))
                }
                small[(y * sw + x) * 4 + 3] = 255
            }
        }
        var scanner = RLBarScanner()
        let read = small.withUnsafeBytes { b in scanner.read(LumaFrame(base: b.baseAddress!, width: sw, height: sh, bytesPerRow: sw * 4)) }
        XCTAssertEqual(read?.values.count, 64)
        XCTAssertEqual(read?.counter, 4321)
        // The next frame reads at the cached place.
        XCTAssertNotNil(scanner.geometry)
        let again = small.withUnsafeBytes { b in scanner.read(LumaFrame(base: b.baseAddress!, width: sw, height: sh, bytesPerRow: sw * 4)) }
        XCTAssertEqual(again?.episode, 17)
    }

    func testNoBarNoFalsePositive() {
        let w = 640, h = 400
        var px = [UInt8](repeating: 0, count: w * h * 4)
        for i in stride(from: 0, to: px.count, by: 4) { px[i] = UInt8(i % 251); px[i + 1] = UInt8(i % 13 * 19); px[i + 2] = 128; px[i + 3] = 255 }
        let found = px.withUnsafeBytes { b in RLBar.find(LumaFrame(base: b.baseAddress!, width: w, height: h, bytesPerRow: w * 4)) }
        XCTAssertNil(found)
    }

    func testSchemaArrivesInSlices() {
        let schema = RLSchema(inputs: (0 ..< 40).map { RLInputSpec(name: "input.\($0).value", min: -Float($0), max: Float($0) + 1) })
        let chunks = schema.chunks()
        XCTAssertGreaterThan(chunks.count, 10)
        var asm = RLSchemaAssembler()
        var got: RLSchema?
        // slices arrive out of order and some twice
        for i in Array(stride(from: 0, to: chunks.count, by: 2)) + Array(stride(from: 1, to: chunks.count, by: 2)) + [0, 3] {
            var c = chunks[i]
            c += Array(repeating: 0, count: RLBar.chunkBytes - c.count)
            let f = RLBar.Frame(state: .waiting, counter: 0, episode: 0, reward: 0, schemaHash: schema.hash, chunkIndex: i, chunkCount: chunks.count, chunk: c)
            got = asm.add(f) ?? got
        }
        XCTAssertEqual(got, schema)
        XCTAssertEqual(got?.inputs[5].value(0), 0.5) // middle of -5...6
        // A different schema hash starts over.
        let other = RLBar.Frame(state: .waiting, counter: 0, episode: 0, reward: 0, schemaHash: schema.hash &+ 1, chunkIndex: 0, chunkCount: 3, chunk: [])
        XCTAssertNil(asm.add(other))
        XCTAssertEqual(asm.received, 1)
    }
}
