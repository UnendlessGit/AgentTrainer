import CoreGraphics
import Foundation

// The Drive and Jump arena games: closer to real games than chase/aim (a chase camera with a
// minimap, momentum, steering; a side-scroller with timed jumps), with crashes and falls counted
// as failures.

/// A closed, star-shaped road loop (never crosses itself) with evenly spaced checkpoints.
struct DriveTrack {
    let points: [CGPoint]
    let cumulative: [Double]
    let length: Double
    let halfWidth = 0.085
    let checkpoints = 24

    init(rng: inout SplitMix64) {
        func r01() -> Double { Double(rng.next() % 1_000_000) / 1_000_000 }
        let amps = [0.10 + 0.08 * r01(), 0.03 + 0.05 * r01(), 0.01 + 0.025 * r01()]
        let phases = (0 ..< 3).map { _ in r01() * 2 * .pi }
        let n = 720
        var pts: [CGPoint] = []
        for i in 0 ..< n {
            let th = 2 * Double.pi * Double(i) / Double(n)
            var r = 1.0
            for (k, a) in amps.enumerated() { r += a * sin(Double(k + 2) * th + phases[k]) }
            pts.append(CGPoint(x: 1.7 * r * cos(th), y: 1.7 * r * sin(th)))
        }
        points = pts
        var c = [0.0]
        for i in 1 ... n { c.append(c[i - 1] + hypot(pts[i % n].x - pts[i - 1].x, pts[i % n].y - pts[i - 1].y)) }
        cumulative = c
        length = c[n]
    }

    func wrap(_ s: Double) -> Double { let m = s.truncatingRemainder(dividingBy: length); return m < 0 ? m + length : m }
    /// Signed distance along the loop from `a` to `b`, in (−length/2, length/2].
    func delta(_ a: Double, _ b: Double) -> Double { var d = wrap(b - a); if d > length / 2 { d -= length }; return d }

    func point(at s: Double) -> CGPoint {
        let s = wrap(s), n = points.count
        var lo = 0, hi = n
        while lo + 1 < hi { let m = (lo + hi) / 2; if cumulative[m] <= s { lo = m } else { hi = m } }
        let seg = cumulative[lo + 1] - cumulative[lo], t = seg > 0 ? (s - cumulative[lo]) / seg : 0
        let a = points[lo], b = points[(lo + 1) % n]
        return CGPoint(x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t)
    }

    func heading(at s: Double) -> Double {
        let a = point(at: s - 0.02), b = point(at: s + 0.02)
        return atan2(b.y - a.y, b.x - a.x)
    }

    /// Nearest point index near `hint` (searches a window around it, or everything when `hint` is nil).
    func nearest(_ p: CGPoint, hint: Int?) -> (index: Int, s: Double, distance: Double) {
        let n = points.count
        let range: [Int] = hint.map { h in (-60 ... 60).map { (h + $0 + n) % n } } ?? Array(0 ..< n)
        var best = (0, Double.infinity)
        for i in range {
            let d = hypot(points[i].x - p.x, points[i].y - p.y)
            if d < best.1 { best = (i, d) }
        }
        // refine on the two neighbouring segments
        var bestS = cumulative[best.0], bestD = best.1
        for j in [best.0 - 1, best.0] {
            let i0 = (j + n) % n, i1 = (i0 + 1) % n
            let a = points[i0], b = points[i1]
            let vx = b.x - a.x, vy = b.y - a.y, l2 = vx * vx + vy * vy
            guard l2 > 0 else { continue }
            let t = max(0, min(1, ((p.x - a.x) * vx + (p.y - a.y) * vy) / l2))
            let d = hypot(a.x + vx * t - p.x, a.y + vy * t - p.y)
            if d < bestD { bestD = d; bestS = cumulative[i0] + t * (cumulative[i0 + 1] - cumulative[i0]) }
        }
        return (best.0, wrap(bestS), bestD)
    }

    func checkpointS(_ i: Int) -> Double { length * Double(((i % checkpoints) + checkpoints) % checkpoints) / Double(checkpoints) }
}

struct DriveState {
    let track: DriveTrack
    var pos: CGPoint
    var heading: Double
    var speed = 0.0
    var s = 0.0
    var hint = 0
    /// Index of the next checkpoint to cross.
    var next = 1
    var expertSteer: (key: String?, hold: Int) = (nil, 0)

    static let maxSpeed = 0.95

    init(rng: inout SplitMix64) {
        track = DriveTrack(rng: &rng)
        pos = track.point(at: 0)
        heading = track.heading(at: 0)
    }

    /// Advances one step; returns (+1 checkpoint, crashed).
    mutating func step(_ keys: Set<String>, dt: Double) -> (checkpoint: Bool, crashed: Bool) {
        if keys.contains("w") { speed += 0.9 * dt }
        if keys.contains("s") { speed -= 1.8 * dt }
        speed -= 0.12 * speed * dt
        speed = max(0, min(Self.maxSpeed, speed))
        let turn = 2.3 * min(1, speed / 0.25) * dt
        if keys.contains("a") { heading -= turn }
        if keys.contains("d") { heading += turn }
        pos.x += cos(heading) * speed * dt
        pos.y += sin(heading) * speed * dt
        let n = track.nearest(pos, hint: hint)
        hint = n.index; s = n.s
        if n.distance > track.halfWidth + 0.012 {
            respawn()
            return (false, true)
        }
        let ahead = track.delta(track.checkpointS(next), s)
        if ahead > 0, ahead < 0.4 {
            next = (next + 1) % track.checkpoints
            return (true, false)
        }
        return (false, false)
    }

    mutating func respawn() {
        let cs = track.checkpointS(next - 1)
        pos = track.point(at: cs)
        heading = track.heading(at: cs)
        speed = 0
        let n = track.nearest(pos, hint: nil)
        hint = n.index; s = n.s
    }

    /// Pure-pursuit steering with key holds, speed from the bend ahead.
    mutating func expertKeys(jitter: Double) -> Set<String> {
        var keys = Set<String>()
        let look = 0.22 + 0.3 * speed
        let target = track.point(at: s + look)
        let want = atan2(target.y - pos.y, target.x - pos.x)
        var err = want - heading
        while err > .pi { err -= 2 * .pi }
        while err < -.pi { err += 2 * .pi }
        var steer: String? = err > 0.05 ? "d" : err < -0.05 ? "a" : nil
        if expertSteer.hold > 0, expertSteer.key != nil, steer != nil { expertSteer.hold -= 1; steer = expertSteer.key }
        else if steer != expertSteer.key { expertSteer = (steer, Int(jitter * 3)) }
        if let steer { keys.insert(steer) }
        var bend = 0.0
        for d in stride(from: 0.1, through: 0.7, by: 0.15) {
            var a = track.heading(at: s + d) - heading
            while a > .pi { a -= 2 * .pi }
            while a < -.pi { a += 2 * .pi }
            bend = max(bend, abs(a))
        }
        let target_v = max(0.3, 0.9 - 0.85 * min(bend, 0.75))
        if speed < target_v - 0.03 { keys.insert("w") } else if speed > target_v + 0.1 { keys.insert("s") }
        return keys
    }

    func render(_ ctx: CGContext, width W: CGFloat, height H: CGFloat) {
        ctx.setFillColor(CGColor(red: 0.11, green: 0.2, blue: 0.13, alpha: 1))
        ctx.fill(CGRect(x: 0, y: 0, width: W, height: H))
        // Chase camera: the car sits low in the picture, pointing up.
        let scale = W / 0.95
        ctx.saveGState()
        ctx.translateBy(x: W / 2, y: H * 0.72)
        ctx.rotate(by: CGFloat(-Double.pi / 2 - heading))
        ctx.scaleBy(x: scale, y: scale)
        ctx.translateBy(x: -pos.x, y: -pos.y)
        let path = CGMutablePath()
        path.addLines(between: track.points)
        path.closeSubpath()
        ctx.addPath(path)
        ctx.setLineJoin(.round)
        ctx.setStrokeColor(CGColor(gray: 0.92, alpha: 1))
        ctx.setLineWidth(2 * track.halfWidth + 0.012)
        ctx.strokePath()
        ctx.addPath(path)
        ctx.setStrokeColor(CGColor(gray: 0.3, alpha: 1))
        ctx.setLineWidth(2 * track.halfWidth)
        ctx.strokePath()
        ctx.addPath(path)
        ctx.setStrokeColor(CGColor(gray: 0.75, alpha: 0.6))
        ctx.setLineWidth(0.006)
        ctx.setLineDash(phase: 0, lengths: [0.04, 0.05])
        ctx.strokePath()
        ctx.setLineDash(phase: 0, lengths: [])
        // next checkpoint: a yellow line across the road
        let cs = track.checkpointS(next), c = track.point(at: cs), h = track.heading(at: cs)
        let nx = -sin(h) * track.halfWidth, ny = cos(h) * track.halfWidth
        ctx.setStrokeColor(CGColor(red: 0.98, green: 0.85, blue: 0.2, alpha: 1))
        ctx.setLineWidth(0.014)
        ctx.strokeLineSegments(between: [CGPoint(x: c.x - nx, y: c.y - ny), CGPoint(x: c.x + nx, y: c.y + ny)])
        ctx.restoreGState()
        // the car
        let cw = 0.045 * W, ch = 0.075 * W
        ctx.setFillColor(CGColor(red: 0.95, green: 0.27, blue: 0.27, alpha: 1))
        ctx.fill(CGRect(x: W / 2 - cw / 2, y: H * 0.72 - ch / 2, width: cw, height: ch))
        ctx.setFillColor(CGColor(gray: 0.95, alpha: 1))
        ctx.fill(CGRect(x: W / 2 - cw / 2, y: H * 0.72 - ch / 2, width: cw, height: ch * 0.25))
        // minimap, north up
        let m = CGRect(x: W * 0.72, y: H * 0.03, width: W * 0.25, height: W * 0.25)
        ctx.setFillColor(CGColor(gray: 0, alpha: 0.55))
        ctx.fill(m)
        let ext = 1.7 * 1.32
        func mp(_ p: CGPoint) -> CGPoint { CGPoint(x: m.midX + p.x / ext * m.width / 2, y: m.midY + p.y / ext * m.height / 2) }
        let mpath = CGMutablePath()
        mpath.addLines(between: track.points.enumerated().filter { $0.offset % 6 == 0 }.map { mp($0.element) })
        mpath.closeSubpath()
        ctx.addPath(mpath)
        ctx.setStrokeColor(CGColor(gray: 0.85, alpha: 0.9))
        ctx.setLineWidth(max(1.5, W / 240))
        ctx.strokePath()
        let cp = mp(c), me = mp(pos), r = max(2.5, W / 120)
        ctx.setFillColor(CGColor(red: 0.98, green: 0.85, blue: 0.2, alpha: 1))
        ctx.fillEllipse(in: CGRect(x: cp.x - r, y: cp.y - r, width: 2 * r, height: 2 * r))
        ctx.setFillColor(CGColor(red: 0.95, green: 0.27, blue: 0.27, alpha: 1))
        ctx.fillEllipse(in: CGRect(x: me.x - r * 1.3, y: me.y - r * 1.3, width: 2.6 * r, height: 2.6 * r))
        // speed bar
        ctx.setFillColor(CGColor(gray: 1, alpha: 0.15))
        ctx.fill(CGRect(x: W * 0.04, y: H * 0.94, width: W * 0.3, height: H * 0.02))
        ctx.setFillColor(CGColor(gray: 1, alpha: 0.85))
        ctx.fill(CGRect(x: W * 0.04, y: H * 0.94, width: W * 0.3 * speed / Self.maxSpeed, height: H * 0.02))
    }
}

/// A side-scroller: hold D to run (Shift sprints), Space to jump. Holding Space longer jumps higher
/// (letting go early cuts the rise). Obstacles: gaps (wide ones need a sprint), walls of different
/// heights, low beams you must not jump into, and narrow gaps under a beam that need a small hop.
/// Falling into a gap or bumping a beam is a failure (back to just before the obstacle).
struct JumpState {
    enum Kind { case gap, wall, beam }
    struct Obstacle {
        var kind: Kind
        var x: Double
        var width: Double
        /// Wall: its height. Beam: the height of its underside.
        var height: Double
        /// Gaps only: a beam over the gap (underside height), reaching `beamOverhang` past each edge.
        var beam: Double? = nil
        /// Horizontal extent of any beam this obstacle has.
        var beamSpan: (Double, Double)? {
            switch kind {
            case .beam: (x, x + width)
            case .gap: beam.map { _ in (x - JumpState.beamOverhang, x + width + JumpState.beamOverhang) }
            case .wall: nil
            }
        }
        var beamBottom: Double? { kind == .beam ? height : beam }
    }
    var rng: SplitMix64
    var expertRng: SplitMix64
    var obstacles: [Obstacle] = []
    var x = 0.0, y = 0.0, vy = 0.0
    var grounded = true
    /// Index of the first obstacle not cleared yet.
    var next = 0
    var lastSpace = false
    var cutJump = false
    var expertHold = 0
    var expertMargin = 1
    var lastDT = 1.0 / 30

    static let size = 0.05, runSpeed = 0.5, sprintFactor = 1.5, jumpSpeed = 1.6, gravity = 4.2
    /// Letting go of Space while rising keeps this share of the upward speed.
    static let jumpCut = 0.45
    static let beamOverhang = 0.08
    /// Gaps wider than this need a sprint.
    static let sprintGap = 0.27

    init(rng: SplitMix64, expertRng: SplitMix64) {
        self.rng = rng
        self.expertRng = expertRng
        extend(to: 3)
    }

    mutating func r01() -> Double { Double(rng.next() % 1_000_000) / 1_000_000 }

    mutating func extend(to limit: Double) {
        var at = obstacles.last.map { $0.x + $0.width + ($0.beam != nil ? Self.beamOverhang : 0) } ?? 0.6
        while at < limit {
            at += 0.42 + 0.45 * r01()
            let roll = r01()
            let o: Obstacle
            if roll < 0.28 {
                o = Obstacle(kind: .gap, x: at, width: 0.1 + 0.14 * r01(), height: 0)
            } else if roll < 0.42 {
                o = Obstacle(kind: .gap, x: at, width: 0.3 + 0.1 * r01(), height: 0)
            } else if roll < 0.66 {
                o = Obstacle(kind: .wall, x: at, width: 0.04 + 0.04 * r01(), height: 0.08 + 0.18 * r01())
            } else if roll < 0.82 {
                o = Obstacle(kind: .beam, x: at, width: 0.2 + 0.15 * r01(), height: 0.075 + 0.025 * r01())
            } else {
                at += Self.beamOverhang
                o = Obstacle(kind: .gap, x: at, width: 0.06 + 0.04 * r01(), height: 0, beam: 0.17 + 0.03 * r01())
            }
            obstacles.append(o)
            at = o.x + o.width + (o.beam != nil ? Self.beamOverhang : 0)
        }
    }

    /// Obstacles near the player (the course only grows; older ones no longer matter).
    var nearby: ArraySlice<Obstacle> { obstacles[max(0, next - 2) ..< min(obstacles.count, next + 4)] }

    func groundAt(_ px: Double) -> Bool { !nearby.contains { $0.kind == .gap && px > $0.x + 0.008 && px < $0.x + $0.width - 0.008 } }

    /// Advances one step; returns (obstacles cleared, failed: fell into a gap or bumped a beam).
    mutating func step(_ keys: Set<String>, dt: Double) -> (cleared: Int, fell: Bool) {
        lastDT = dt
        let space = keys.contains("space")
        if space, !lastSpace, grounded { vy = Self.jumpSpeed; grounded = false; cutJump = false }
        if !space, lastSpace, vy > 0, !cutJump { vy *= Self.jumpCut; cutJump = true }
        lastSpace = space
        var vx = 0.0
        if keys.contains("d") { vx += Self.runSpeed }
        if keys.contains("a") { vx -= Self.runSpeed }
        if keys.contains("shift") { vx *= Self.sprintFactor }
        var nx = max(0, x + vx * dt)
        let half = Self.size / 2
        // walls block unless the player is above them
        for o in nearby where o.kind == .wall && y < o.height - 0.002 {
            if vx > 0, x + half <= o.x + 1e-6, nx + half > o.x { nx = o.x - half }
            if vx < 0, x - half >= o.x + o.width - 1e-6, nx - half < o.x + o.width { nx = o.x + o.width + half }
        }
        x = nx
        vy -= Self.gravity * dt
        var ny = y + vy * dt
        // floor: wall tops and the ground (where there is no gap)
        var floor: Double? = groundAt(x) ? 0 : nil
        for o in nearby where o.kind == .wall && x + half > o.x && x - half < o.x + o.width { floor = max(floor ?? 0, o.height) }
        if let f = floor, ny <= f, y >= f - 0.03 { ny = f; vy = 0; grounded = true } else { grounded = false }
        y = ny
        let bumped = nearby.contains { o in
            guard let span = o.beamSpan, let bottom = o.beamBottom else { return false }
            return x + half > span.0 && x - half < span.1 && y + Self.size > bottom
        }
        if y < -0.35 || bumped {
            // back to just before the obstacle that caught us
            let o = obstacles[min(next, obstacles.count - 1)]
            x = (o.beamSpan?.0 ?? o.x) - 0.3; y = 0; vy = 0; grounded = true; lastSpace = space
            return (0, true)
        }
        var cleared = 0
        while next < obstacles.count, grounded, x - half > (obstacles[next].beamSpan?.1 ?? (obstacles[next].x + obstacles[next].width)) {
            next += 1; cleared += 1
        }
        extend(to: x + 3)
        return (cleared, false)
    }

    // MARK: Expert

    /// Holds D (and Shift before a wide gap) and plans each jump by simulating the game: it doesn't
    /// jump when running on clears the obstacle (beams), otherwise it jumps at the last moment (less a
    /// random 1-3 steps) from which some jump still clears it, holding Space just long enough.
    mutating func expertKeys() -> Set<String> {
        let o = next < obstacles.count ? obstacles[next] : nil
        let sprint = o.map { $0.kind == .gap && $0.width > Self.sprintGap && $0.x - x < 0.9 } ?? false
        var keys: Set<String> = sprint ? ["d", "shift"] : ["d"]
        if expertHold > 0 { expertHold -= 1; keys.insert("space"); return keys }
        guard let o, grounded, !lastSpace, (o.beamSpan?.0 ?? o.x) - x < 0.8 else { return keys }
        if clears(wait: nil, hold: 0, sprint: sprint) { return keys }
        guard let k = (1 ... 14).first(where: { clears(wait: 0, hold: $0, sprint: sprint) }) else { return keys }
        // Wait while waiting still works and running on isn't blocked (pressed against a wall,
        // waiting always "works").
        if runsFreely(steps: expertMargin, sprint: sprint), (1 ... 14).contains(where: { clears(wait: expertMargin, hold: $0, sprint: sprint) }) { return keys }
        keys.insert("space")
        expertHold = k - 1
        expertMargin = 1 + Int(expertRng.next() % 3)
        return keys
    }

    /// Whether running on for `steps` steps keeps full speed (no wall in the way).
    func runsFreely(steps: Int, sprint: Bool) -> Bool {
        var s = self
        for _ in 0 ..< steps { if s.step(sprint ? ["d", "shift"] : ["d"], dt: lastDT).fell { return false } }
        let speed = Self.runSpeed * (sprint ? Self.sprintFactor : 1)
        return s.x - x >= Double(steps) * speed * lastDT * 0.9
    }

    /// Whether running on (and jumping after `wait` steps, holding Space `hold` steps) clears the next
    /// obstacle without a failure within 2 s. `wait` nil: never jump.
    func clears(wait: Int?, hold: Int, sprint: Bool) -> Bool {
        var s = self
        let target = next
        let base: Set<String> = sprint ? ["d", "shift"] : ["d"]
        for i in 0 ..< Int(2 / lastDT) {
            var keys = base
            if let w = wait, i >= w, i < w + hold { keys.insert("space") }
            if s.step(keys, dt: lastDT).fell { return false }
            if s.next > target { return true }
        }
        return false
    }

    func render(_ ctx: CGContext, width W: CGFloat, height H: CGFloat) {
        ctx.setFillColor(CGColor(red: 0.08, green: 0.09, blue: 0.16, alpha: 1))
        ctx.fill(CGRect(x: 0, y: 0, width: W, height: H))
        let scale = W / 1.5, groundY = H * 0.7
        func sx(_ wx: Double) -> CGFloat { CGFloat((wx - x) * scale) + W * 0.3 }
        func sy(_ wy: Double) -> CGFloat { groundY - CGFloat(wy * scale) }
        // distance markers
        ctx.setFillColor(CGColor(gray: 1, alpha: 0.08))
        var m = (x - 0.5).rounded(.down)
        while m < x + 1.5 { ctx.fill(CGRect(x: sx(m), y: 0, width: 1, height: groundY)); m += 0.25 }
        let visible = obstacles.filter { ($0.beamSpan?.1 ?? $0.x + $0.width) > x - 1 && ($0.beamSpan?.0 ?? $0.x) < x + 1.5 }
        // ground with gaps
        ctx.setFillColor(CGColor(gray: 0.55, alpha: 1))
        var start = x - 1
        for o in visible where o.kind == .gap {
            ctx.fill(CGRect(x: sx(start), y: groundY, width: sx(o.x) - sx(start), height: H - groundY))
            start = o.x + o.width
        }
        ctx.fill(CGRect(x: sx(start), y: groundY, width: W + 10, height: H - groundY))
        // walls
        ctx.setFillColor(CGColor(red: 0.98, green: 0.6, blue: 0.2, alpha: 1))
        for o in visible where o.kind == .wall {
            ctx.fill(CGRect(x: sx(o.x), y: sy(o.height), width: CGFloat(o.width * scale), height: CGFloat(o.height * scale)))
        }
        // beams hang from the top of the screen
        ctx.setFillColor(CGColor(red: 0.9, green: 0.25, blue: 0.4, alpha: 1))
        for o in visible {
            guard let span = o.beamSpan, let bottom = o.beamBottom else { continue }
            ctx.fill(CGRect(x: sx(span.0), y: 0, width: CGFloat((span.1 - span.0) * scale), height: sy(bottom)))
        }
        let s = CGFloat(Self.size * scale)
        ctx.setFillColor(CGColor(gray: 0.96, alpha: 1))
        ctx.fill(CGRect(x: sx(x) - s / 2, y: sy(y) - s, width: s, height: s))
    }
}
