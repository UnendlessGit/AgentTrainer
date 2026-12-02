import AppKit
import ATLanguage
import Foundation
import Observation

/// The model server Auto Label talks to: whether it's answering, which models it offers, and
/// starting Splash, LM Studio or Ollama when none is running.
@MainActor @Observable
final class LabelServers {
    enum Status: Equatable {
        case unknown, checking, online
        case offline(String)
    }

    /// A model Splash has on this Mac, which it can serve.
    struct SplashModel: Hashable, Identifiable {
        /// "owner/repo:quant", as Splash names its selections.
        let id: String
        let link: URL
        let vision: Bool
        var repo: String { String(id.split(separator: ":").first ?? Substring(id)) }
        var title: String { id.split(separator: "/").last.map(String.init) ?? id }
    }

    private let settings: AppSettings
    private(set) var status = Status.unknown
    private(set) var models: [LabelServerModel] = []
    /// Kinds of server answering on their usual address right now.
    private(set) var running: Set<LabelServerConfig.Kind> = []
    private(set) var starting = false
    var startError: String?
    private(set) var testing = false
    private(set) var testResult: String?
    /// The Splash server AgentTrainer started (stopped with the app, or with Stop).
    private var splashProcess: Process?
    var startedSplash: Bool { splashProcess?.isRunning == true }

    init(settings: AppSettings) { self.settings = settings }

    var config: LabelServerConfig { settings.stored.labelServer }

    /// Models that can see pictures (or that the server doesn't say about).
    var visionModels: [LabelServerModel] { models.filter { $0.vision != false } }

    /// The model labelling will use: the chosen one if the server has it, else its first vision model.
    var model: String {
        let chosen = config.model
        if !chosen.isEmpty, models.isEmpty || models.contains(where: { $0.id == chosen }) { return chosen }
        let v = visionModels
        return (v.first { $0.loaded == true } ?? v.first)?.id ?? chosen
    }

    var ready: Bool { status == .online && !model.isEmpty }

    /// A client for the server and model in use.
    func client() -> LabelServerClient {
        var c = config
        c.model = model
        return LabelServerClient(c)
    }

    // MARK: Checking

    /// Asks the configured server for its models, and which of the usual servers are running.
    func refresh() async {
        if status != .online { status = .checking }
        let c = config
        async let others = Self.probe()
        do {
            let list = try await LabelServerClient(c).models()
            models = list
            status = .online
        } catch {
            models = []
            status = .offline(error.localizedDescription)
        }
        running = await others
    }

    /// Which of Splash, LM Studio and Ollama answer on their usual address.
    nonisolated static func probe() async -> Set<LabelServerConfig.Kind> {
        await withTaskGroup(of: LabelServerConfig.Kind?.self) { g in
            for k in [LabelServerConfig.Kind.splash, .lmStudio, .ollama] {
                g.addTask { (try? await LabelServerClient(LabelServerConfig(kind: k)).models(timeout: 1.5)) != nil ? k : nil }
            }
            var out = Set<LabelServerConfig.Kind>()
            for await k in g { if let k { out.insert(k) } }
            return out
        }
    }

    /// Switches to another kind of server (at its usual address) and checks it.
    func choose(_ kind: LabelServerConfig.Kind) {
        guard kind != config.kind else { return }
        settings.stored.labelServer = LabelServerConfig(kind: kind)
        testResult = nil; startError = nil
        Task { await refresh() }
    }

    func chooseModel(_ id: String) {
        settings.stored.labelServer.model = id
        testResult = nil
    }

    // MARK: Starting

    var splashApp: URL? { NSWorkspace.shared.urlForApplication(withBundleIdentifier: "ai.inco.splash") }
    var ollamaApp: URL? { NSWorkspace.shared.urlForApplication(withBundleIdentifier: "com.electron.ollama") }
    var lmsTool: URL? {
        let u = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".lmstudio/bin/lms")
        return FileManager.default.isExecutableFile(atPath: u.path) ? u : nil
    }

    /// Whether AgentTrainer can start this kind of server itself.
    func canStart(_ kind: LabelServerConfig.Kind) -> Bool {
        switch kind {
        case .splash: splashApp != nil && !splashModels.isEmpty
        case .lmStudio: lmsTool != nil
        case .ollama: ollamaApp != nil
        case .custom: false
        }
    }

    /// The models Splash has downloaded, vision models first.
    var splashModels: [SplashModel] {
        let dir = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Application Support/Splash/models")
        let fm = FileManager.default
        var out: [SplashModel] = []
        for owner in (try? fm.contentsOfDirectory(atPath: dir.path)) ?? [] where !owner.hasPrefix(".") {
            for name in (try? fm.contentsOfDirectory(atPath: dir.appendingPathComponent(owner).path)) ?? [] where !name.hasPrefix(".") {
                let link = dir.appendingPathComponent(owner).appendingPathComponent(name)
                let vision = fm.fileExists(atPath: link.resolvingSymlinksInPath().appendingPathComponent("vision").path)
                out.append(SplashModel(id: "\(owner)/\(name)", link: link, vision: vision))
            }
        }
        return out.sorted { ($0.vision ? 0 : 1, $0.id) < ($1.vision ? 0 : 1, $1.id) }
    }

    private var splashPick = UserDefaults.standard.string(forKey: "labelSplashModel")

    /// The Splash model Start uses: the one picked here, else Splash's own choice, else the first vision model.
    var splashStartModel: SplashModel? {
        get {
            let all = splashModels
            let picked = splashPick ?? UserDefaults(suiteName: "ai.inco.splash")?.string(forKey: "model")
            return all.first { $0.id == picked && $0.vision } ?? all.first { $0.vision }
        }
        set {
            splashPick = newValue?.id
            UserDefaults.standard.set(newValue?.id, forKey: "labelSplashModel")
        }
    }

    /// Starts the chosen kind of server and waits until it answers (a big model takes a minute or two to load).
    func start() async {
        guard !starting else { return }
        starting = true; startError = nil
        defer { starting = false }
        let kind = config.kind
        do {
            switch kind {
            case .splash: try startSplash()
            case .lmStudio:
                guard let lms = lmsTool else { throw StartError("LM Studio's command-line tool isn't installed.") }
                try Self.run(lms, ["server", "start", "--port", String(LabelServerClient(config).base?.port ?? 1234)])
            case .ollama:
                guard let app = ollamaApp else { throw StartError("Ollama isn't installed.") }
                let cfg = NSWorkspace.OpenConfiguration()
                cfg.activates = false
                _ = try await NSWorkspace.shared.openApplication(at: app, configuration: cfg)
            case .custom: throw StartError("Start this server where it runs.")
            }
            let deadline = Date().addingTimeInterval(kind == .splash ? 300 : 60)
            while Date() < deadline {
                if kind == .splash, let p = splashProcess, !p.isRunning { throw StartError("Splash stopped while loading the model. \(Self.tail(splashLog))") }
                if let list = try? await LabelServerClient(config).models(timeout: 2), !list.isEmpty {
                    models = list
                    status = .online
                    if kind == .splash, let m = splashStartModel { settings.stored.labelServer.model = m.repo }
                    running.insert(kind)
                    return
                }
                try await Task.sleep(for: .seconds(1))
            }
            throw StartError("The server didn't answer in time.")
        } catch {
            startError = error.localizedDescription
            await refresh()
        }
    }

    /// Stops the Splash server AgentTrainer started, giving its memory back.
    func stopStartedServer() {
        splashProcess?.terminate()
        splashProcess = nil
        Task { await refresh() }
    }

    private var splashLog: URL { FileManager.default.temporaryDirectory.appendingPathComponent("agenttrainer-splash-server.log") }

    /// Runs Splash's own server for the chosen model, the way the Splash app does. It stops by
    /// itself when AgentTrainer quits, so the model's memory never stays taken.
    private func startSplash() throws {
        guard let app = splashApp else { throw StartError("Splash isn't installed.") }
        guard let m = splashStartModel else { throw StartError("Splash has no model that can see images. Download one in Splash first.") }
        let res = app.appendingPathComponent("Contents/Resources/splash")
        let python = res.appendingPathComponent("python/bin/python3"), engine = res.appendingPathComponent("engine/splash")
        guard FileManager.default.isExecutableFile(atPath: python.path) else { throw StartError("This version of Splash can't be started from here. Start its server in Splash.") }
        let port = LabelServerClient(config).base?.port ?? 8000
        let p = Process()
        p.executableURL = python
        p.arguments = ["-m", "server.server", m.link.path, "--model", m.repo, "--port", String(port), "--binary", engine.path]
        p.currentDirectoryURL = res
        var env = ProcessInfo.processInfo.environment
        env["SPLASH_APP_PID"] = String(getpid())
        p.environment = env
        FileManager.default.createFile(atPath: splashLog.path, contents: nil)
        let log = try FileHandle(forWritingTo: splashLog)
        p.standardOutput = log; p.standardError = log
        try p.run()
        splashProcess = p
    }

    private static func run(_ tool: URL, _ args: [String]) throws {
        let p = Process()
        p.executableURL = tool
        p.arguments = args
        p.standardOutput = FileHandle.nullDevice; p.standardError = FileHandle.nullDevice
        try p.run()
        p.waitUntilExit()
    }

    private static func tail(_ log: URL) -> String {
        let lines = ((try? String(contentsOf: log, encoding: .utf8)) ?? "").split(separator: "\n").suffix(2)
        return lines.joined(separator: " ")
    }

    struct StartError: LocalizedError {
        let message: String
        init(_ m: String) { message = m }
        var errorDescription: String? { message }
    }

    // MARK: Testing

    /// Sends one picture and reports how long the answer took.
    func test(image: Data?) async {
        guard !testing else { return }
        testing = true; testResult = nil
        defer { testing = false }
        guard let image = image ?? Self.testImage() else { testResult = "No picture to test with."; return }
        let t = Date()
        do {
            let reply = try await AutoLabeler(client: client()).test(image: image)
            testResult = String(format: "Answered in %.1f s: “%@”", Date().timeIntervalSince(t), reply.replacingOccurrences(of: "\n", with: " "))
        } catch {
            testResult = error.localizedDescription
        }
    }

    /// A plain picture for testing when the library has no recordings.
    private static func testImage() -> Data? {
        let img = NSImage(size: NSSize(width: 256, height: 144), flipped: false) { r in
            NSColor.systemBlue.setFill(); r.fill()
            NSColor.systemYellow.setFill(); NSBezierPath(ovalIn: NSRect(x: 100, y: 44, width: 56, height: 56)).fill()
            return true
        }
        guard let tiff = img.tiffRepresentation, let rep = NSBitmapImageRep(data: tiff) else { return nil }
        return rep.representation(using: .jpeg, properties: [.compressionFactor: 0.8])
    }
}
