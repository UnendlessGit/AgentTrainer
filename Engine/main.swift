import ATCore
import ATLanguage
import ATModel
import ATTraining
import Foundation

/// The training engine runs in its own process so heavy GPU work can't take the app down and
/// all of its memory is returned to the system when the job ends.
final class EngineService: NSObject, EngineServiceProtocol {
    weak var connection: NSXPCConnection?
    private var trainer: Trainer?
    private var jobID: String?
    private let lock = NSLock()
    /// Unanswered `holdPriority` requests; answered when the job ends (see the protocol).
    private var priorityHolds: [() -> Void] = []

    init(connection: NSXPCConnection) {
        self.connection = connection
    }

    private var client: EngineClientProtocol? {
        connection?.remoteObjectProxyWithErrorHandler { _ in } as? EngineClientProtocol
    }

    func holdPriority(reply: @escaping () -> Void) {
        lock.lock()
        guard trainer != nil || rlTrainer != nil else { lock.unlock(); reply(); return }
        priorityHolds.append(reply)
        lock.unlock()
    }

    /// Call with `lock` held, after the job is cleared.
    private func releasePriorityHoldsLocked() -> [() -> Void] {
        let r = priorityHolds; priorityHolds = []; return r
    }

    func ping(reply: @escaping (String) -> Void) {
        reply("engine pid \(getpid()): " + MLXSmokeTest.run())
    }

    func submit(_ request: Data, reply: @escaping (Data?, String?) -> Void) {
        guard let job = try? JSONDecoder().decode(EngineJob.self, from: request) else { reply(nil, "Invalid request"); return }
        switch job {
        case .train(let req): startTraining(req, reply: reply)
        case .reinforce(let req): startReinforcement(req, reply: reply)
        }
    }

    private var rlTrainer: RLTrainer?

    /// Reinforcement learning: the trainer stays loaded and learns from each batch of episodes the
    /// app sends (`control(_, "rl-update" + JSON)`), until `stop`.
    private func startReinforcement(_ req: RLSessionRequest, reply: @escaping (Data?, String?) -> Void) {
        lock.lock()
        if trainer != nil || rlTrainer != nil { lock.unlock(); reply(nil, "A training job is already running."); return }
        let client = self.client
        let t = RLTrainer(request: req) { event in client?.receive(event.encoded()) }
        rlTrainer = t
        jobID = req.jobID.uuidString
        lock.unlock()
        let thread = Thread { [weak self] in
            t.run()
            self?.lock.lock()
            self?.rlTrainer = nil
            self?.jobID = nil
            let holds = self?.releasePriorityHoldsLocked() ?? []
            self?.lock.unlock()
            holds.forEach { $0() }
        }
        thread.qualityOfService = .userInitiated
        thread.stackSize = 16 << 20
        thread.name = "agenttrainer.reinforcement"
        thread.start()
        reply(req.jobID.uuidString.data(using: .utf8), nil)
    }

    private func startTraining(_ req: TrainingRequest, reply: @escaping (Data?, String?) -> Void) {
        lock.lock()
        if trainer != nil || rlTrainer != nil { lock.unlock(); reply(nil, "A training job is already running."); return }
        let client = self.client
        let t = Trainer(request: req, encoderFactory: { LanguageModels.instructionEncoder(pretrainedRoot: req.pretrainedRoot) }) { event in
            client?.receive(event.encoded())
        }
        trainer = t
        jobID = req.jobID.uuidString
        lock.unlock()
        let thread = Thread { [weak self] in
            t.run()
            self?.lock.lock()
            self?.trainer = nil
            self?.jobID = nil
            let holds = self?.releasePriorityHoldsLocked() ?? []
            self?.lock.unlock()
            holds.forEach { $0() }
        }
        thread.qualityOfService = .userInitiated
        thread.stackSize = 16 << 20
        thread.name = "agenttrainer.training"
        thread.start()
        reply(req.jobID.uuidString.data(using: .utf8), nil)
    }

    func control(_ jobID: String, command: String, reply: @escaping (Bool) -> Void) {
        lock.lock()
        let t = trainer
        if let rl = rlTrainer {
            lock.unlock()
            if command.hasPrefix("rl-update"), let json = command.dropFirst("rl-update".count).data(using: .utf8),
               let r = try? JSONDecoder().decode(RLUpdateRequest.self, from: Data(json)) {
                rl.enqueue(r); reply(true)
            } else if command == "stop" {
                rl.stop(); reply(true)
            } else {
                reply(false)
            }
            return
        }
        lock.unlock()
        guard let t else { reply(false); return }
        switch command {
        case "pause": t.pause()
        case "resume": t.resume()
        case "stop": t.stop()
        case "checkpoint": t.checkpointNow()
        default: reply(false); return
        }
        reply(true)
    }

    /// The app went away: stop cleanly so the latest progress is checkpointed.
    func connectionLost() {
        lock.lock(); let t = trainer, rl = rlTrainer; lock.unlock()
        t?.stop()
        rl?.stop()
    }
}

final class ServiceDelegate: NSObject, NSXPCListenerDelegate {
    func listener(_ listener: NSXPCListener, shouldAcceptNewConnection connection: NSXPCConnection) -> Bool {
        connection.setCodeSigningRequirement(EngineXPC.clientRequirement)
        connection.exportedInterface = NSXPCInterface(with: EngineServiceProtocol.self)
        connection.remoteObjectInterface = NSXPCInterface(with: EngineClientProtocol.self)
        let service = EngineService(connection: connection)
        connection.exportedObject = service
        connection.invalidationHandler = { service.connectionLost() }
        connection.interruptionHandler = { service.connectionLost() }
        connection.resume()
        return true
    }
}

let delegate = ServiceDelegate()
let listener = NSXPCListener.service()
listener.delegate = delegate
listener.resume()
