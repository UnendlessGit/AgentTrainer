import Foundation

/// Which classes each action slot may take while the model samples. The same constraints must be
/// used when reinforcement learning scores the sampled actions, so they are stored with each
/// episode.
///
/// On top of these per-class limits, key and pointer slots always follow the sorted-set rule (see
/// `ActionMasking` in ATModel): the slots of a group hold a set in ascending class order followed
/// by zeros, exactly the form training labels have. So what the model samples is what it does and
/// what it is trained on.
public struct ActionConstraints: Codable, Hashable, Sendable {
    /// Allowed key classes (index = class; 0, "no key", is always allowed). nil = all.
    public var keys: [Bool]?
    /// Allowed pointer classes (index = class; 0 is always allowed). nil = all.
    public var pointer: [Bool]?
    /// Whether mouse movement has an effect. Off: x and y always take their zero class (in
    /// relative mode; an absolute pointer keeps its position classes, which place clicks).
    public var mouseMoves: Bool

    public init(keys: [Bool]? = nil, pointer: [Bool]? = nil, mouseMoves: Bool = true) {
        self.keys = keys; self.pointer = pointer; self.mouseMoves = mouseMoves
    }

    /// The model's own limits: everything it has, no mouse movement when it doesn't move the mouse.
    public init(space: ActionSpaceConfig) {
        self.init(mouseMoves: space.movesMouse)
    }

    /// Allowed classes for a slot of `kind` (one entry per class).
    public func allowed(_ kind: ActionSpaceConfig.SlotKind, in space: ActionSpaceConfig) -> [Bool] {
        func fit(_ a: [Bool]?, _ n: Int) -> [Bool] {
            var r = (0 ..< n).map { i in a.map { i < $0.count ? $0[i] : true } ?? true }
            if n > 0 { r[0] = true }
            return r
        }
        func only(_ c: Int, _ n: Int) -> [Bool] { (0 ..< n).map { $0 == c } }
        let still = !space.movesMouse || (!mouseMoves && space.mouseMode == .relative)
        switch kind {
        case .key: return fit(keys, space.keyClasses)
        case .pointer: return fit(pointer, space.pointerClasses)
        case .x: return still ? only(space.zeroXClass, space.xClasses) : Array(repeating: true, count: space.xClasses)
        case .y: return still ? only(space.zeroYClass, space.yClasses) : Array(repeating: true, count: space.yClasses)
        }
    }

    /// Replaces classes these constraints rule out by the class that has the same effect: the
    /// zero class for a still mouse, "none" for a disallowed key or pointer event (used to clean
    /// actions recorded before the constraints existed).
    public func sanitize(_ classes: [Int32], space: ActionSpaceConfig) -> [Int32] {
        var c = classes
        let kinds: [ActionSpaceConfig.SlotKind] = [.key, .pointer, .x, .y]
        let tables = kinds.map { allowed($0, in: space) }
        for s in c.indices {
            let kind = space.kind(ofSlot: s)
            let t = tables[kinds.firstIndex(of: kind)!]
            let v = Int(c[s])
            guard v < 0 || v >= t.count || !t[v] else { continue }
            switch kind {
            case .key, .pointer: c[s] = 0
            case .x: c[s] = Int32(space.zeroXClass)
            case .y: c[s] = Int32(space.zeroYClass)
            }
        }
        return space.canonical(c)
    }
}

extension ActionSpaceConfig {
    /// Key and pointer slots as training labels have them: the set in ascending class order, then zeros.
    public func canonical(_ c: [Int32]) -> [Int32] {
        func group(_ r: Range<Int>) -> [Int32] {
            let v = Array(Set(c[r].filter { $0 > 0 })).sorted()
            return Array((v + Array(repeating: 0, count: r.count)).prefix(r.count))
        }
        return group(0 ..< keySlots) + group(keySlots ..< keySlots + pointerSlots) + Array(c[(keySlots + pointerSlots)...])
    }
}
