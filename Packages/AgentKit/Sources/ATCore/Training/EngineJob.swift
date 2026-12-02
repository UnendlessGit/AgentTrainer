import Foundation

/// How finely recordings are cut into instructions.
public enum LabelDetail: String, Codable, Sendable, CaseIterable {
    /// A new instruction every few seconds: each turn, jump or pickup.
    case fine
    /// About one instruction per goal (the default).
    case normal
    /// Long stretches under one broad goal.
    case broad

    /// Target seconds per instruction.
    public var seconds: Double {
        switch self { case .fine: 5; case .normal: 9; case .broad: 18 }
    }
}

/// How much of each frame the labeller sees. Time per clip grows with it.
public enum LabelVideoDetail: String, Codable, Sendable, CaseIterable {
    case standard, high
    public var maxPixels: Int { self == .standard ? 512 * 288 : 768 * 432 }
}

/// Everything the engine can run.
public enum EngineJob: Codable, Sendable {
    case train(TrainingRequest)
    case reinforce(RLSessionRequest)
}
