import ATCore
import Foundation

/// The on-device language model AgentTrainer downloads (the instruction encoder), and where it lives.
public enum LanguageModels {
    public struct HubModel: Sendable {
        public let id: String
        public let title: String
        public let repo: String
        public let license: String
        public let approximateBytes: Int64
        public let files: [String]
    }

    /// EmbeddingGemma-300m: the text encoder Pixel2Play's text token was trained with.
    public static let embeddingGemma = HubModel(
        id: "embeddinggemma", title: "Instruction model (EmbeddingGemma 300M)", repo: "mlx-community/embeddinggemma-300m-bf16",
        license: "Gemma Terms of Use", approximateBytes: 660_000_000,
        files: ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json", "modules.json"])

    /// Pretrained vision encoders for the models' eyes (`VisionEncoderKind`), by encoder.
    public static let visionEncoders: [VisionEncoderKind: HubModel] = Dictionary(uniqueKeysWithValues: VisionEncoderKind.allCases.compactMap { k in
        k.repository.map { (k, HubModel(id: "eyes-\(k.rawValue)", title: "\(k.label) (eyes)", repo: $0, license: k.license,
                                         approximateBytes: k.downloadBytes, files: ["config.json", "model.safetensors"])) }
    })

    public static func directory(_ m: HubModel, pretrainedRoot: URL) -> URL {
        pretrainedRoot.appendingPathComponent("hub").appendingPathComponent(m.repo.replacingOccurrences(of: "/", with: "--"))
    }

    public static func isDownloaded(_ m: HubModel, pretrainedRoot: URL) -> Bool {
        let d = directory(m, pretrainedRoot: pretrainedRoot)
        return FileManager.default.fileExists(atPath: d.appendingPathComponent(".complete").path)
    }

    nonisolated(unsafe) private static var cachedEncoder: (URL, InstructionEncoder)?
    private static let lock = NSLock()

    /// The instruction encoder, or nil if EmbeddingGemma hasn't been downloaded.
    public static func instructionEncoder(pretrainedRoot: URL) -> InstructionEncoder? {
        lock.lock(); defer { lock.unlock() }
        let dir = directory(embeddingGemma, pretrainedRoot: pretrainedRoot)
        if let c = cachedEncoder, c.0 == dir { return c.1 }
        guard isDownloaded(embeddingGemma, pretrainedRoot: pretrainedRoot), let e = try? GemmaInstructionEncoder(directory: dir) else { return nil }
        cachedEncoder = (dir, e)
        return e
    }
}
