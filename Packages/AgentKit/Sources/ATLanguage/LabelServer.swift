import Foundation

/// Where Auto Label's vision-language model runs: a model server on this Mac (Splash, LM Studio,
/// Ollama) or anywhere else that speaks the OpenAI chat API with images.
public struct LabelServerConfig: Codable, Hashable, Sendable {
    public enum Kind: String, Codable, Sendable, CaseIterable, Identifiable {
        case splash, lmStudio, ollama, custom
        public var id: String { rawValue }
        public var title: String {
            switch self {
            case .splash: "Splash"
            case .lmStudio: "LM Studio"
            case .ollama: "Ollama"
            case .custom: "Other"
            }
        }
        public var defaultURL: String {
            switch self {
            case .splash: "http://127.0.0.1:8000"
            case .lmStudio: "http://127.0.0.1:1234"
            case .ollama: "http://127.0.0.1:11434"
            case .custom: "http://127.0.0.1:8080"
            }
        }
    }

    public var kind = Kind.splash
    public var url = Kind.splash.defaultURL
    /// The model id the server lists (empty: the first one that can see images).
    public var model = ""
    /// Sent as a bearer token when set (servers on other machines or behind a proxy).
    public var apiKey = ""

    public init(kind: Kind = .splash) { self.kind = kind; url = kind.defaultURL }

    public init(from d: Decoder) throws {
        let c = try d.container(keyedBy: CodingKeys.self)
        kind = (try? c.decode(Kind.self, forKey: .kind)) ?? .splash
        url = (try? c.decode(String.self, forKey: .url)) ?? kind.defaultURL
        model = (try? c.decode(String.self, forKey: .model)) ?? ""
        apiKey = (try? c.decode(String.self, forKey: .apiKey)) ?? ""
    }
}

/// A model a server offers. `vision` is nil when the server doesn't say.
public struct LabelServerModel: Hashable, Sendable, Identifiable {
    public let id: String
    public var vision: Bool?
    public var loaded: Bool?
    public init(id: String, vision: Bool? = nil, loaded: Bool? = nil) { self.id = id; self.vision = vision; self.loaded = loaded }
}

public enum LabelServerError: LocalizedError {
    case badURL(String)
    case unreachable(String)
    case http(Int, String)
    case emptyReply
    case noModel

    public var errorDescription: String? {
        switch self {
        case .badURL(let u): "“\(u)” isn't a server address."
        case .unreachable(let u): "No model server is answering at \(u)."
        case .http(let code, let body): "The model server answered with an error (\(code))\(body.isEmpty ? "" : ": \(body)")"
        case .emptyReply: "The model didn't write an answer. It may have spent its reply thinking; try a model without long reasoning."
        case .noModel: "Choose a model that can see images."
        }
    }
}

/// One part of a chat message: text, or a picture.
public enum ChatPart: Sendable {
    case text(String)
    case jpeg(Data)
}

public struct ChatTurn: Sendable {
    public enum Role: String, Sendable { case user, assistant }
    public var role: Role
    public var parts: [ChatPart]
    public init(_ role: Role, _ parts: [ChatPart]) { self.role = role; self.parts = parts }
    public static func user(_ parts: [ChatPart]) -> ChatTurn { ChatTurn(.user, parts) }
    public static func user(_ text: String) -> ChatTurn { ChatTurn(.user, [.text(text)]) }
    public static func assistant(_ text: String) -> ChatTurn { ChatTurn(.assistant, [.text(text)]) }
}

/// Talks to a model server's OpenAI-compatible API: `/v1/models` and `/v1/chat/completions`
/// (pictures as base64 `image_url` parts, answers held to a JSON schema when asked).
public final class LabelServerClient: @unchecked Sendable {
    public let config: LabelServerConfig
    private let session: URLSession
    /// Whether the server accepted `reasoning_effort` (dropped after the first refusal).
    private let lock = NSLock()
    private var sendsReasoningEffort = true

    public init(_ config: LabelServerConfig) {
        self.config = config
        let c = URLSessionConfiguration.ephemeral
        c.timeoutIntervalForRequest = 900
        c.timeoutIntervalForResource = 1800
        session = URLSession(configuration: c)
    }

    public var base: URL? {
        var s = config.url.trimmingCharacters(in: .whitespacesAndNewlines)
        while s.hasSuffix("/") { s.removeLast() }
        if s.hasSuffix("/v1") { s.removeLast(3) }
        if !s.contains("://") { s = "http://" + s }
        guard let u = URL(string: s), u.host != nil else { return nil }
        return u
    }

    private func request(_ path: String, method: String = "GET", body: Data? = nil, timeout: TimeInterval? = nil) throws -> URLRequest {
        guard let b = base else { throw LabelServerError.badURL(config.url) }
        var r = URLRequest(url: b.appendingPathComponent(path))
        r.httpMethod = method
        r.httpBody = body
        if body != nil { r.setValue("application/json", forHTTPHeaderField: "Content-Type") }
        let key = config.apiKey.trimmingCharacters(in: .whitespacesAndNewlines)
        if !key.isEmpty { r.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization") }
        if let timeout { r.timeoutInterval = timeout }
        return r
    }

    private func data(_ r: URLRequest) async throws -> Data {
        let (d, resp): (Data, URLResponse)
        do { (d, resp) = try await session.data(for: r) } catch let e as URLError where e.code != .cancelled {
            throw LabelServerError.unreachable(base?.absoluteString ?? config.url)
        }
        if let h = resp as? HTTPURLResponse, !(200 ..< 300).contains(h.statusCode) {
            throw LabelServerError.http(h.statusCode, Self.errorMessage(d))
        }
        return d
    }

    static func errorMessage(_ d: Data) -> String {
        if let o = try? JSONSerialization.jsonObject(with: d) as? [String: Any] {
            if let e = o["error"] as? [String: Any], let m = e["message"] as? String { return m }
            if let m = o["error"] as? String { return m }
            if let m = o["message"] as? String { return m }
        }
        return String(decoding: d.prefix(300), as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
    }

    // MARK: Models

    /// The models the server offers, with whether each can see images when the server says so.
    public func models(timeout: TimeInterval = 4) async throws -> [LabelServerModel] {
        let d = try await data(request("v1/models", timeout: timeout))
        guard let o = try JSONSerialization.jsonObject(with: d) as? [String: Any], let list = o["data"] as? [[String: Any]] else { return [] }
        var out: [LabelServerModel] = list.compactMap { m in
            guard let id = m["id"] as? String else { return nil }
            var vision = m["vision"] as? Bool
            if vision == nil, let mods = m["input_modalities"] as? [String] { vision = mods.contains("image") }
            return LabelServerModel(id: id, vision: vision)
        }
        out.removeAll { $0.id.lowercased().contains("embed") }
        switch config.kind {
        case .lmStudio:
            // LM Studio's own listing says which models are vision models and which are loaded.
            if let d = try? await data(request("api/v0/models", timeout: timeout)),
               let o = try? JSONSerialization.jsonObject(with: d) as? [String: Any], let list = o["data"] as? [[String: Any]] {
                var info: [String: (type: String, state: String)] = [:]
                for m in list { if let id = m["id"] as? String { info[id] = ((m["type"] as? String) ?? "", (m["state"] as? String) ?? "") } }
                out = out.compactMap { m in
                    guard let i = info[m.id] else { return m }
                    if i.type == "embeddings" { return nil }
                    return LabelServerModel(id: m.id, vision: i.type == "vlm", loaded: i.state == "loaded")
                }
            }
        case .ollama:
            // Ollama lists capabilities per model.
            for (k, m) in out.enumerated() {
                let body = try? JSONSerialization.data(withJSONObject: ["model": m.id])
                if let d = try? await data(request("api/show", method: "POST", body: body, timeout: timeout)),
                   let o = try? JSONSerialization.jsonObject(with: d) as? [String: Any], let caps = o["capabilities"] as? [String] {
                    out[k].vision = caps.contains("vision")
                }
            }
        case .splash, .custom: break
        }
        return out
    }

    // MARK: Chat

    /// One reply. With `schema` (JSON Schema text) the server holds the answer to it. `onText`
    /// streams the reply as it grows. Cancelling the task stops the request.
    public func complete(_ turns: [ChatTurn], system: String?, maxTokens: Int, temperature: Double,
                         schema: String? = nil, onText: (@Sendable (String) -> Void)? = nil) async throws -> String {
        let model = config.model.trimmingCharacters(in: .whitespaces)
        guard !model.isEmpty else { throw LabelServerError.noModel }
        var messages: [[String: Any]] = []
        if let system { messages.append(["role": "system", "content": system]) }
        for t in turns {
            if t.parts.count == 1, case .text(let s) = t.parts[0] {
                messages.append(["role": t.role.rawValue, "content": s])
                continue
            }
            let content: [[String: Any]] = t.parts.map { p in
                switch p {
                case .text(let s): return ["type": "text", "text": s]
                case .jpeg(let d): return ["type": "image_url", "image_url": ["url": "data:image/jpeg;base64," + d.base64EncodedString()]]
                }
            }
            messages.append(["role": t.role.rawValue, "content": content])
        }
        // Room for a reasoning model's thinking on top of the answer itself.
        var body: [String: Any] = ["model": model, "messages": messages, "max_tokens": maxTokens + 1500, "temperature": temperature,
                                   "stream": onText != nil]
        if let schema, let s = try? JSONSerialization.jsonObject(with: Data(schema.utf8)) {
            body["response_format"] = ["type": "json_schema", "json_schema": ["name": "answer", "strict": true, "schema": s]]
        }
        let effort = lock.withLock { sendsReasoningEffort }
        if effort { body["reasoning_effort"] = config.kind == .splash ? "minimal" : "low" }
        do {
            return try await send(body, onText: onText)
        } catch LabelServerError.http(let code, let msg) where effort && (400 ..< 500).contains(code) {
            // Some servers refuse fields they don't know: once without it.
            lock.withLock { sendsReasoningEffort = false }
            body["reasoning_effort"] = nil
            do { return try await send(body, onText: onText) } catch LabelServerError.http(let c2, let m2) where c2 == code {
                throw LabelServerError.http(c2, m2.isEmpty ? msg : m2)
            }
        }
    }

    private func send(_ body: [String: Any], onText: (@Sendable (String) -> Void)?) async throws -> String {
        let r = try request("v1/chat/completions", method: "POST", body: JSONSerialization.data(withJSONObject: body))
        guard let onText else {
            let d = try await data(r)
            guard let o = try JSONSerialization.jsonObject(with: d) as? [String: Any],
                  let choice = (o["choices"] as? [[String: Any]])?.first, let m = choice["message"] as? [String: Any] else { throw LabelServerError.emptyReply }
            let text = Self.withoutThinking((m["content"] as? String) ?? "")
            guard !text.isEmpty else { throw LabelServerError.emptyReply }
            return text
        }
        let (bytes, resp): (URLSession.AsyncBytes, URLResponse)
        do { (bytes, resp) = try await session.bytes(for: r) } catch let e as URLError where e.code != .cancelled {
            throw LabelServerError.unreachable(base?.absoluteString ?? config.url)
        }
        if let h = resp as? HTTPURLResponse, !(200 ..< 300).contains(h.statusCode) {
            var d = Data()
            for try await b in bytes { d.append(b); if d.count > 4000 { break } }
            throw LabelServerError.http(h.statusCode, Self.errorMessage(d))
        }
        var text = ""
        for try await line in bytes.lines {
            guard line.hasPrefix("data:") else { continue }
            let payload = line.dropFirst(5).trimmingCharacters(in: .whitespaces)
            if payload == "[DONE]" { break }
            guard let o = try? JSONSerialization.jsonObject(with: Data(payload.utf8)) as? [String: Any],
                  let choice = (o["choices"] as? [[String: Any]])?.first, let delta = choice["delta"] as? [String: Any] else { continue }
            if let c = delta["content"] as? String, !c.isEmpty {
                text += c
                onText(Self.withoutThinking(text))
            }
        }
        let final = Self.withoutThinking(text)
        guard !final.isEmpty else { throw LabelServerError.emptyReply }
        return final
    }

    /// Drops a `<think>…</think>` block some servers leave in the answer.
    static func withoutThinking(_ s: String) -> String {
        var t = s
        if let r = t.range(of: "</think>") { t = String(t[r.upperBound...]) } else if t.hasPrefix("<think>") { return "" }
        return t.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
