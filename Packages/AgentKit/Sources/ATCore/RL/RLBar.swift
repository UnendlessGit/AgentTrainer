import CoreGraphics
import Foundation

/// The data bar a reinforcement-learning environment draws along the bottom of its screen (in
/// Roblox: the `AgentTrainerEnv` module). Every frame it carries the episode state, the reward so
/// far, the time left and the values of the environment's inputs, as black and white cells:
///
/// - One **clock row** of alternating cells (white first, an odd number so it ends white): it gives
///   the cell size and the number of columns.
/// - **Data rows** right below it, `columns` cells each, filled row by row with the frame's bytes
///   (most significant bit first).
/// - A black margin around it all (one cell above, two below so rounded window corners never cut
///   into the data).
///
/// Frame bytes (little endian):
///
///     0      sync (high nibble 0xA) | version (low nibble)
///     1      state (2 bits) | end reason (2 bits) | flags (4 bits)
///     2-3    frame counter            4-5    episode number
///     6-7    time left (0.1 s)        8-9    time limit (0.1 s)     0xFFFF = none
///     10-13  reward so far in this episode (float32)
///     14-15  input count n            16-17  schema hash
///     18-19  schema chunk index       20-21  schema chunk count
///     22-45  schema chunk (24 bytes)
///     46...  n inputs as int16, scaled from the declared range to -32767...32767
///     last 2 CRC-16/CCITT-FALSE of everything before it
///
/// The reward is the running total, not the change: if a decision skips frames, nothing is lost.
/// The schema (input names and ranges) is too big for one frame, so every frame carries a slice
/// of it in turn; the receiver assembles it (`RLSchemaAssembler`) and knows it changed when the
/// hash does.
public enum RLBar {
    public static let version: UInt8 = 1
    public static let headerBytes = 46
    public static let chunkBytes = 24
    public static let minimumColumns = 31

    public enum State: UInt8, Codable, Sendable { case waiting = 0, playing = 1, ended = 2 }

    public enum EndReason: UInt8, Codable, Sendable {
        case none = 0, success = 1, failure = 2, timeout = 3
        public var label: String {
            switch self { case .none: "" case .success: "success" case .failure: "failure" case .timeout: "time up" }
        }
    }

    public struct Frame: Equatable, Sendable {
        public var state: State
        public var endReason: EndReason
        public var flags: UInt8 = 0
        public var counter: UInt16
        public var episode: UInt16
        /// Seconds; nil when the episode has no time limit.
        public var timeLeft: Double?
        public var timeLimit: Double?
        /// Reward collected so far in this episode.
        public var reward: Float
        public var schemaHash: UInt16
        public var chunkIndex: Int
        public var chunkCount: Int
        public var chunk: [UInt8]
        /// Input values scaled to -1...1 by their declared ranges.
        public var values: [Float]
        /// Where the bar (with its margin) was found, in frame pixels, top-left origin.
        public var rect: CGRect = .zero

        public init(state: State, endReason: EndReason = .none, counter: UInt16, episode: UInt16, timeLeft: Double? = nil, timeLimit: Double? = nil,
                    reward: Float, schemaHash: UInt16 = 0, chunkIndex: Int = 0, chunkCount: Int = 0, chunk: [UInt8] = [], values: [Float] = []) {
            self.state = state; self.endReason = endReason; self.counter = counter; self.episode = episode
            self.timeLeft = timeLeft; self.timeLimit = timeLimit; self.reward = reward; self.schemaHash = schemaHash
            self.chunkIndex = chunkIndex; self.chunkCount = chunkCount; self.chunk = chunk; self.values = values
        }

        public static func == (a: Frame, b: Frame) -> Bool {
            a.state == b.state && a.endReason == b.endReason && a.counter == b.counter && a.episode == b.episode
                && a.timeLeft == b.timeLeft && a.timeLimit == b.timeLimit && a.reward == b.reward && a.schemaHash == b.schemaHash
                && a.chunkIndex == b.chunkIndex && a.chunkCount == b.chunkCount && a.chunk == b.chunk && a.values == b.values
        }
    }

    // MARK: Bytes

    public static func encode(_ f: Frame) -> [UInt8] {
        var b = [UInt8](repeating: 0, count: headerBytes)
        b[0] = 0xA0 | version
        b[1] = (f.state.rawValue << 6) | (f.endReason.rawValue << 4) | (f.flags & 0x0F)
        put16(&b, 2, f.counter); put16(&b, 4, f.episode)
        put16(&b, 6, tenths(f.timeLeft)); put16(&b, 8, tenths(f.timeLimit))
        let r = f.reward.bitPattern
        for i in 0 ..< 4 { b[10 + i] = UInt8((r >> (8 * UInt32(i))) & 0xFF) }
        put16(&b, 14, UInt16(f.values.count)); put16(&b, 16, f.schemaHash)
        put16(&b, 18, UInt16(f.chunkIndex)); put16(&b, 20, UInt16(f.chunkCount))
        for (i, x) in f.chunk.prefix(chunkBytes).enumerated() { b[22 + i] = x }
        for v in f.values {
            let q = Int16(max(-1, min(1, v.isFinite ? v : 0)) * 32767)
            let u = UInt16(bitPattern: q)
            b.append(UInt8(u & 0xFF)); b.append(UInt8(u >> 8))
        }
        let crc = ElkbornProtocol.crc16(b)
        b.append(UInt8(crc & 0xFF)); b.append(UInt8(crc >> 8))
        return b
    }

    /// Parses frame bytes (header, values and CRC); nil if anything doesn't check out.
    public static func decode(_ b: [UInt8]) -> Frame? {
        guard b.count >= headerBytes + 2, b[0] >> 4 == 0xA, b[0] & 0x0F == version else { return nil }
        let n = Int(get16(b, 14))
        let total = headerBytes + 2 * n + 2
        guard b.count >= total, n <= 4096 else { return nil }
        guard ElkbornProtocol.crc16(Array(b[0 ..< total - 2])) == get16(b, total - 2) else { return nil }
        guard let state = State(rawValue: b[1] >> 6), let reason = EndReason(rawValue: (b[1] >> 4) & 0x3) else { return nil }
        var r: UInt32 = 0
        for i in 0 ..< 4 { r |= UInt32(b[10 + i]) << (8 * UInt32(i)) }
        let values = (0 ..< n).map { i -> Float in Float(Int16(bitPattern: get16(b, headerBytes + 2 * i))) / 32767 }
        var f = Frame(state: state, endReason: reason, counter: get16(b, 2), episode: get16(b, 4), timeLeft: seconds(get16(b, 6)),
                      timeLimit: seconds(get16(b, 8)), reward: Float(bitPattern: r), schemaHash: get16(b, 16),
                      chunkIndex: Int(get16(b, 18)), chunkCount: Int(get16(b, 20)), chunk: Array(b[22 ..< 22 + chunkBytes]), values: values)
        f.flags = b[1] & 0x0F
        return f
    }

    /// Bytes in a frame with `inputs` values.
    public static func frameBytes(inputs: Int) -> Int { headerBytes + 2 * inputs + 2 }
    /// Data rows a bar with `columns` cells per row needs for `inputs` values.
    public static func rows(columns: Int, inputs: Int) -> Int { (frameBytes(inputs: inputs) * 8 + columns - 1) / columns }

    static func put16(_ b: inout [UInt8], _ i: Int, _ v: UInt16) { b[i] = UInt8(v & 0xFF); b[i + 1] = UInt8(v >> 8) }
    static func get16(_ b: [UInt8], _ i: Int) -> UInt16 { UInt16(b[i]) | UInt16(b[i + 1]) << 8 }
    static func tenths(_ s: Double?) -> UInt16 { s.map { UInt16(max(0, min(65534, ($0 * 10).rounded()))) } ?? 0xFFFF }
    static func seconds(_ t: UInt16) -> Double? { t == 0xFFFF ? nil : Double(t) / 10 }

    // MARK: Pixels

    /// Where a bar was found: its clock row's first cell, the cell size, the number of columns and
    /// the clock row's bottom edge (the data rows start right below it).
    public struct Geometry: Equatable, Sendable {
        public var x0: Double
        public var cell: Double
        public var columns: Int
        public var bottom: Double
    }

    /// Reads the bar at a known place; nil unless it checks out.
    public static func read(_ f: LumaFrame, _ g: Geometry) -> Frame? {
        func readRows(_ count: Int, from start: Int) -> [Bool]? {
            var bits: [Bool] = []
            bits.reserveCapacity(count * g.columns)
            for r in start ..< start + count {
                let cy = g.bottom + g.cell * (0.5 + Double(r))
                guard cy + 1 < Double(f.height) else { return nil }
                for c in 0 ..< g.columns { bits.append(f.cellIsWhite(g.x0 + g.cell * (Double(c) + 0.5), cy)) }
            }
            return bits
        }
        // The header first: it says how many inputs (and so how many rows) follow.
        let headerRows = (headerBytes * 8 + g.columns - 1) / g.columns
        guard var bits = readRows(headerRows, from: 0) else { return nil }
        let head = ElkbornProtocol.bytes(fromBits: Array(bits.prefix(headerBytes * 8)))
        guard head[0] >> 4 == 0xA, head[0] & 0x0F == version else { return nil }
        let n = Int(get16(head, 14))
        guard n <= 4096 else { return nil }
        let rows = Self.rows(columns: g.columns, inputs: n)
        if rows > headerRows {
            guard let more = readRows(rows - headerRows, from: headerRows) else { return nil }
            bits += more
        }
        guard var frame = decode(ElkbornProtocol.bytes(fromBits: Array(bits.prefix(frameBytes(inputs: n) * 8)))) else { return nil }
        let top = g.bottom - 2 * g.cell
        frame.rect = CGRect(x: max(0, g.x0 - g.cell), y: max(0, top),
                            width: g.cell * Double(g.columns + 2), height: g.cell * Double(rows + 4))
        return frame
    }

    /// Searches the whole frame, bottom up, for a bar.
    public static func find(_ f: LumaFrame) -> (Frame, Geometry)? {
        var y = f.height - 2
        while y > 0 {
            if let c = ElkbornProtocol.horizontalClock(f, y: y, from: 0, to: f.width, minRuns: minimumColumns), c.runs % 2 == 1 {
                let g = Geometry(x0: c.start, cell: c.cell, columns: c.runs, bottom: Double(y + 1))
                if let frame = read(f, g) { return (frame, g) }
                y -= max(1, Int(c.cell / 2))
                continue
            }
            y -= 1
        }
        return nil
    }

    /// Draws a bar into a BGRA buffer (tests, and the bar preview): cells of `cell` pixels,
    /// `columns` wide, with the clock row's top-left at (x, y).
    public static func render(_ frame: Frame, columns: Int, cell: Int, x: Int, y: Int,
                              into base: UnsafeMutableRawPointer, width: Int, height: Int, bytesPerRow: Int) {
        let bytes = encode(frame)
        let rows = Self.rows(columns: columns, inputs: frame.values.count)
        let p = base.assumingMemoryBound(to: UInt8.self)
        func fill(_ cx: Int, _ cy: Int, _ white: Bool) {
            for py in cy * cell ..< (cy + 1) * cell {
                for px in cx * cell ..< (cx + 1) * cell {
                    let X = x + px, Y = y + py
                    guard X >= 0, Y >= 0, X < width, Y < height else { continue }
                    let o = Y * bytesPerRow + X * 4
                    let v: UInt8 = white ? 255 : 0
                    p[o] = v; p[o + 1] = v; p[o + 2] = v; p[o + 3] = 255
                }
            }
        }
        // margin (black) around everything
        for cy in -1 ..< rows + 3 { for cx in -1 ... columns { fill(cx, cy, false) } }
        for cx in 0 ..< columns { fill(cx, 0, cx % 2 == 0) }
        for i in 0 ..< rows * columns {
            let byte = i / 8
            let bit = byte < bytes.count ? (bytes[byte] >> (7 - UInt8(i % 8))) & 1 == 1 : false
            fill(i % columns, 1 + i / columns, bit)
        }
    }
}

/// Remembers where the bar was last found, so each frame costs a few thousand pixel reads instead
/// of a search. Searches again when a read fails (on every fifth frame while nothing is found).
public struct RLBarScanner: Sendable {
    public private(set) var geometry: RLBar.Geometry?
    private var size = (0, 0)
    private var misses = 0

    public init() {}

    public mutating func read(_ f: LumaFrame) -> RLBar.Frame? {
        if size != (f.width, f.height) { size = (f.width, f.height); geometry = nil }
        if let g = geometry, let frame = RLBar.read(f, g) { misses = 0; return frame }
        misses += 1
        if geometry == nil, misses % 5 != 1 { return nil }
        guard let (frame, g) = RLBar.find(f) else { geometry = nil; return nil }
        geometry = g
        misses = 0
        return frame
    }
}

// MARK: Schema

/// One input the environment sends: its name and the range it is scaled from.
public struct RLInputSpec: Codable, Hashable, Sendable {
    public var name: String
    public var min: Float
    public var max: Float
    public init(name: String, min: Float, max: Float) { self.name = name; self.min = min; self.max = max }

    /// A value scaled to -1...1 back to the environment's units.
    public func value(_ scaled: Float) -> Float { min + (scaled + 1) / 2 * (max - min) }
}

/// The environment's description of its inputs, sent a slice per frame.
public struct RLSchema: Codable, Hashable, Sendable {
    public var inputs: [RLInputSpec]
    public init(inputs: [RLInputSpec]) { self.inputs = inputs }

    static let magic: [UInt8] = Array("ATS1".utf8)

    public func encoded() -> [UInt8] {
        var b = Self.magic
        b.append(UInt8(inputs.count & 0xFF)); b.append(UInt8(inputs.count >> 8))
        for i in inputs {
            let name = Array(i.name.utf8.prefix(255))
            b.append(UInt8(name.count)); b += name
            for v in [i.min, i.max] {
                let u = v.bitPattern
                for k in 0 ..< 4 { b.append(UInt8((u >> (8 * UInt32(k))) & 0xFF)) }
            }
        }
        return b
    }

    public init?(bytes b: [UInt8]) {
        guard b.count >= 6, Array(b[0 ..< 4]) == Self.magic else { return nil }
        let n = Int(b[4]) | Int(b[5]) << 8
        var p = 6
        var out: [RLInputSpec] = []
        for _ in 0 ..< n {
            guard p < b.count else { return nil }
            let len = Int(b[p]); p += 1
            guard p + len + 8 <= b.count else { return nil }
            let name = String(decoding: b[p ..< p + len], as: UTF8.self); p += len
            func f32() -> Float {
                var u: UInt32 = 0
                for k in 0 ..< 4 { u |= UInt32(b[p + k]) << (8 * UInt32(k)) }
                p += 4
                return Float(bitPattern: u)
            }
            let lo = f32(), hi = f32()
            out.append(RLInputSpec(name: name, min: lo, max: hi))
        }
        inputs = out
    }

    /// Hash the bar carries: CRC-16 of the encoded schema.
    public var hash: UInt16 { ElkbornProtocol.crc16(encoded()) }

    /// The schema's slices, as the environment sends them.
    public func chunks() -> [[UInt8]] {
        let b = encoded()
        return stride(from: 0, to: b.count, by: RLBar.chunkBytes).map { Array(b[$0 ..< Swift.min(b.count, $0 + RLBar.chunkBytes)]) }
    }
}

/// Collects schema slices from frames until the whole schema has arrived.
public struct RLSchemaAssembler: Sendable {
    public private(set) var hash: UInt16?
    public private(set) var count = 0
    private var parts: [Int: [UInt8]] = [:]
    public private(set) var schema: RLSchema?

    public init() {}

    public var received: Int { parts.count }
    public var progress: Double { count > 0 ? Double(parts.count) / Double(count) : 0 }

    /// Returns the schema once complete (and again whenever it's already complete).
    public mutating func add(_ f: RLBar.Frame) -> RLSchema? {
        if f.schemaHash != hash || f.chunkCount != count {
            hash = f.schemaHash; count = f.chunkCount; parts = [:]; schema = nil
        }
        if let s = schema { return s }
        guard f.chunkCount > 0, f.chunkIndex < f.chunkCount else { return nil }
        parts[f.chunkIndex] = f.chunk
        guard parts.count == count else { return nil }
        var bytes: [UInt8] = []
        for i in 0 ..< count { bytes += parts[i]! }
        // the last slice is padded with zeros; the schema knows its own length
        guard let s = RLSchema(bytes: bytes), s.hash == f.schemaHash else { parts = [:]; return nil }
        schema = s
        return s
    }
}
