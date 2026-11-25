import AppKit
import Carbon.HIToolbox

/// System-wide shortcuts via Carbon hot keys (work in full-screen games, need no permission).
@MainActor
final class HotkeyCenter {
    static let shared = HotkeyCenter()
    private var refs: [UInt32: EventHotKeyRef] = [:]
    private var actions: [UInt32: () -> Void] = [:]
    private var handler: EventHandlerRef?

    private init() {
        var spec = EventTypeSpec(eventClass: OSType(kEventClassKeyboard), eventKind: UInt32(kEventHotKeyPressed))
        InstallEventHandler(GetApplicationEventTarget(), { _, event, _ in
            var id = EventHotKeyID()
            GetEventParameter(event, EventParamName(kEventParamDirectObject), EventParamType(typeEventHotKeyID), nil,
                              MemoryLayout<EventHotKeyID>.size, nil, &id)
            let key = id.id
            DispatchQueue.main.async { MainActor.assumeIsolated { HotkeyCenter.shared.actions[key]?() } }
            return noErr
        }, 1, &spec, nil, &handler)
    }

    func register(_ id: UInt32, _ hotkey: Hotkey, action: @escaping () -> Void) {
        unregister(id)
        if hotkey.mouseButton != nil {
            mouse[id] = (hotkey, action)
            startMouseMonitors()
            return
        }
        var ref: EventHotKeyRef?
        let hkID = EventHotKeyID(signature: OSType(0x4147_5452), id: id)
        if RegisterEventHotKey(UInt32(hotkey.keyCode), hotkey.carbonModifiers, hkID, GetApplicationEventTarget(), 0, &ref) == noErr, let ref {
            refs[id] = ref
            actions[id] = action
        }
    }

    func unregister(_ id: UInt32) {
        if let r = refs.removeValue(forKey: id) { UnregisterEventHotKey(r) }
        actions[id] = nil
        mouse[id] = nil
    }

    // MARK: Mouse buttons

    /// Shortcuts on mouse buttons, watched everywhere (other apps and AgentTrainer's own windows).
    /// The click still reaches the app under the pointer.
    private var mouse: [UInt32: (hotkey: Hotkey, action: () -> Void)] = [:]
    private var globalMonitor: Any?, localMonitor: Any?

    private func startMouseMonitors() {
        guard globalMonitor == nil else { return }
        let mask: NSEvent.EventTypeMask = [.leftMouseDown, .rightMouseDown, .otherMouseDown]
        globalMonitor = NSEvent.addGlobalMonitorForEvents(matching: mask) { e in
            MainActor.assumeIsolated { HotkeyCenter.shared.mouseDown(e) }
        }
        localMonitor = NSEvent.addLocalMonitorForEvents(matching: mask) { e in
            // while a shortcut is being chosen in Settings, clicks are for that
            if HotkeyCenter.shared.paused { return e }
            HotkeyCenter.shared.mouseDown(e)
            return e
        }
    }

    /// Settings › Shortcuts is capturing a new shortcut: don't fire the old ones.
    var paused = false

    private func mouseDown(_ e: NSEvent) {
        guard !paused else { return }
        let f = e.modifierFlags.intersection(.deviceIndependentFlagsMask)
        for (_, m) in mouse where m.hotkey.mouseButton == e.buttonNumber
            && f.contains(.command) == m.hotkey.command && f.contains(.shift) == m.hotkey.shift
            && f.contains(.option) == m.hotkey.option && f.contains(.control) == m.hotkey.control {
            m.action()
        }
    }
}
