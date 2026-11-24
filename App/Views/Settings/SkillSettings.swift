import AppKit
import SwiftUI
import UniformTypeIdentifiers

/// Settings › AI Skill: the agenttrainer-rl skill AgentTrainer ships. Tell Claude or Codex what the
/// AI should be rewarded and punished for, and it builds the game side of RL Training (the data
/// bar, rewards, episodes) in Roblox, a web game, Unity, Unreal, Godot or anything else.
struct SkillSettings: View {
    @State private var message: String?
    @State private var failed = false
    @State private var refresh = 0

    static var zip: URL? { Bundle.main.url(forResource: "agenttrainer-rl", withExtension: "zip") }
    static let name = "agenttrainer-rl"

    private struct Target {
        let app: String
        let folder: String
    }

    private static let claude = Target(app: "Claude Code", folder: ".claude/skills")
    private static let codex = Target(app: "Codex", folder: ".codex/skills")

    var body: some View {
        VStack(alignment: .leading, spacing: 22) {
            Panel {
                VStack(alignment: .leading, spacing: 12) {
                    Text("Set up RL Training in any game by describing it").font(Theme.font(16, .semibold))
                    Text("Tell Claude or Codex, in your own words, what the AI should be rewarded for, what it shouldn't get anything for and what should cost it. The skill designs the rewards and when each attempt ends, adds AgentTrainer's data bar to your game (Roblox, web, Unity, Unreal, Godot and more), tests it, and tells you which RL Training settings to use.")
                        .font(Theme.font(13)).foregroundStyle(Theme.muted).fixedSize(horizontal: false, vertical: true)
                    Text("“Reward the car for going around the track and passing checkpoints, punish hitting walls, end the run if it flips.”")
                        .font(Theme.font(13)).foregroundStyle(Theme.text2)
                        .padding(12).frame(maxWidth: .infinity, alignment: .leading)
                        .background(Theme.raised, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            Rows(title: "Install", footer: Self.zip == nil ? "This build doesn't include the skill (scripts/package-skill.sh makes it)." : "Installing again replaces the older copy (it goes to the Trash). Start a new session afterwards so the skill is picked up.") {
                targetRow(Self.claude)
                targetRow(Self.codex)
                Row(title: "Claude app (desktop or web)", detail: "Save the .zip, then upload it in Claude: Settings › Capabilities › Skills.") {
                    Button("Save .zip…") { saveZip() }.buttonStyle(.atSmall)
                }
            }
            .disabled(Self.zip == nil)
            if let m = message {
                Text(m).font(Theme.font(13)).foregroundStyle(failed ? Theme.dangerText : Theme.text2)
                    .fixedSize(horizontal: false, vertical: true)
                    .transition(.opacity)
            }
        }
        .id(refresh)
    }

    private func targetRow(_ t: Target) -> some View {
        let installed = FileManager.default.fileExists(atPath: destination(t).appendingPathComponent("SKILL.md").path)
        return Row(title: t.app, detail: "~/\(t.folder)/\(Self.name)") {
            HStack(spacing: 10) {
                if installed { Text("Installed").font(Theme.font(13)).foregroundStyle(Theme.live) }
                Button(installed ? "Reinstall" : "Install") { install(t) }
                    .buttonStyle(installed ? .atSmall : .atSmallPrimary)
            }
        }
    }

    private func destination(_ t: Target) -> URL {
        FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(t.folder, isDirectory: true)
            .appendingPathComponent(Self.name, isDirectory: true)
    }

    /// Unpacks the skill into ~/<folder>/agenttrainer-rl, replacing an older copy (moved to the Trash).
    private func install(_ t: Target) {
        guard let zip = Self.zip else { return }
        let fm = FileManager.default
        let dest = destination(t)
        let tmp = fm.temporaryDirectory.appendingPathComponent("agenttrainer-skill-\(UUID().uuidString)", isDirectory: true)
        defer { try? fm.removeItem(at: tmp) }
        do {
            try fm.createDirectory(at: tmp, withIntermediateDirectories: true)
            let p = Process()
            p.executableURL = URL(fileURLWithPath: "/usr/bin/ditto")
            p.arguments = ["-x", "-k", zip.path, tmp.path]
            try p.run()
            p.waitUntilExit()
            guard p.terminationStatus == 0 else { throw CocoaError(.fileReadCorruptFile) }
            try fm.createDirectory(at: dest.deletingLastPathComponent(), withIntermediateDirectories: true)
            if (try? fm.destinationOfSymbolicLink(atPath: dest.path)) != nil {
                try fm.removeItem(at: dest) // a link (e.g. to a source checkout): replace just the link
            } else if fm.fileExists(atPath: dest.path) {
                try fm.trashItem(at: dest, resultingItemURL: nil)
            }
            try fm.moveItem(at: tmp.appendingPathComponent(Self.name), to: dest)
            show("Installed for \(t.app). Open \(t.app) in your game's project and describe what the AI should be rewarded and punished for.", failed: false)
        } catch {
            show("Couldn't install the skill for \(t.app): \(error.localizedDescription)", failed: true)
        }
        refresh += 1
    }

    private func saveZip() {
        guard let zip = Self.zip else { return }
        let panel = NSSavePanel()
        panel.nameFieldStringValue = "\(Self.name).zip"
        panel.allowedContentTypes = [.zip]
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            if FileManager.default.fileExists(atPath: url.path) { try FileManager.default.removeItem(at: url) }
            try FileManager.default.copyItem(at: zip, to: url)
            show("Saved \(url.lastPathComponent). Upload it in Claude: Settings › Capabilities › Skills.", failed: false)
        } catch {
            show("Couldn't save the skill: \(error.localizedDescription)", failed: true)
        }
    }

    private func show(_ text: String, failed: Bool) {
        withAnimation(Theme.snappy) { message = text; self.failed = failed }
    }
}
