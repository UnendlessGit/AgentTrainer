import Foundation

/// Extra camera views: windows the model watches besides the main one (which gets its controls).
/// Part of the architecture, but unlike the rest it stays editable after training.
public struct ViewsConfig: Codable, Hashable, Sendable {
    public enum Mode: String, Codable, Sendable, CaseIterable {
        /// Each view is its own image token (shared vision stem, own projection, view label, a gate
        /// that starts closed). Best detail; costs ~2–3 ms per view per decision.
        case tokens
        /// Views are drawn as small tiles into the main picture. No extra tokens; costs main-view area.
        case tiled
    }

    public static let maxExtras = 4
    public static let sizes = [64, 96, 128, 160, 192, 256]

    public var mode = Mode.tokens
    public var extras: [ExtraView] = []

    public init(mode: Mode = .tokens, extras: [ExtraView] = []) { self.mode = mode; self.extras = extras }

    /// Extra image tokens per step (tiled mode adds none).
    public var extraTokens: Int { mode == .tokens ? extras.count : 0 }

    /// Where each extra view's tile goes in a `mainSize`² tiled frame: a row along the bottom edge,
    /// right to left, each tile its own size (a tile that doesn't fit is left out).
    public func tileRects(mainSize: Int) -> [(x: Int, y: Int, size: Int)?] {
        var right = mainSize
        return extras.map { v in
            let s = min(v.size, mainSize)
            guard right - s >= 0 else { return nil }
            right -= s
            return (right, mainSize - s, s)
        }
    }
}

public struct ExtraView: Codable, Hashable, Sendable, Identifiable {
    public var id: String
    public var name: String
    /// Square resolution in pixels (token mode: a multiple of 16; tiled mode: the tile's size).
    public var size: Int

    public init(id: String = ExtraView.newID(), name: String, size: Int = 128) {
        self.id = id; self.name = name; self.size = size
    }

    /// Short, stable key used for the view's weights (survives renames and reordering).
    public static func newID() -> String { String(UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(10)).lowercased() }
}

extension PolicyArchitecture {
    /// Extra views (nil or empty: the main view only).
    public var extraViews: [ExtraView] { views?.extras ?? [] }
    /// Per-step tokens that are "image type" besides the main image (thinking + view tokens).
    public var perStepThinkingAndViews: Int { thinkingTokens + (views?.extraTokens ?? 0) }
}
