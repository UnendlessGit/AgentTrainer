import Foundation

/// A 2D map of a model's internal "situations": its decision states (`a_out`) over its training
/// recordings, projected to 2D (PCA), each point coloured by what was happening. The live state is
/// projected the same way and drawn as a moving dot. Saved in the model package as `mindmap.json`.
public struct MindMap: Codable, Sendable {
    public struct Point: Codable, Sendable, Hashable {
        public var x: Float
        public var y: Float
        /// Index into `labels`.
        public var label: Int
        public init(x: Float, y: Float, label: Int) { self.x = x; self.y = y; self.label = label }
    }

    public static let fileName = "mindmap.json"

    /// Projection: ((state − mean) · axis − center) / scale, per axis; ±1 covers 96% of points.
    public var mean: [Float]
    public var axes: [[Float]]
    public var center: [Float]
    public var scale: [Float]
    public var points: [Point]
    /// What was happening (instruction or action), most common first; the last may be "Other".
    public var labels: [String]
    /// Share of all points per label.
    public var labelShare: [Float]
    /// Weights the map was built with and when.
    public var checkpoint: String
    public var weightsModified: Date?
    public var builtAt: Date
    public var states: Int
    public var recordings: Int

    public init(mean: [Float], axes: [[Float]], center: [Float], scale: [Float], points: [Point], labels: [String], labelShare: [Float],
                checkpoint: String, weightsModified: Date?, builtAt: Date = Date(), states: Int, recordings: Int) {
        self.mean = mean; self.axes = axes; self.center = center; self.scale = scale; self.points = points; self.labels = labels
        self.labelShare = labelShare; self.checkpoint = checkpoint; self.weightsModified = weightsModified; self.builtAt = builtAt
        self.states = states; self.recordings = recordings
    }

    /// Where a decision state lands on the map (about −1…1; can go outside for unusual moments).
    public func project(_ state: [Float]) -> (x: Float, y: Float)? {
        guard state.count == mean.count, axes.count == 2 else { return nil }
        var out: [Float] = [0, 0]
        for a in 0 ..< 2 {
            var dot: Float = 0
            let ax = axes[a]
            for i in 0 ..< state.count { dot += (state[i] - mean[i]) * ax[i] }
            out[a] = (dot - center[a]) / max(scale[a], 1e-6)
        }
        return (out[0], out[1])
    }

    public static func url(model: URL) -> URL { model.appendingPathComponent(fileName) }

    public static func load(model: URL) -> MindMap? {
        guard let d = try? Data(contentsOf: url(model: model)) else { return nil }
        let dec = JSONDecoder()
        dec.dateDecodingStrategy = .iso8601
        return try? dec.decode(MindMap.self, from: d)
    }

    public func save(model: URL) throws {
        let enc = JSONEncoder()
        enc.dateEncodingStrategy = .iso8601
        try enc.encode(self).write(to: Self.url(model: model), options: .atomic)
    }
}

/// How the inside view's heatmap is made (Run HUD and Library).
public enum InsightHeatmapMode: String, Codable, Sendable, CaseIterable {
    /// What drives the chosen action.
    case decision
    /// One coloured map per likely action, blended.
    case perAction
    /// What the eye picks up (free).
    case encoding
    case off
}
