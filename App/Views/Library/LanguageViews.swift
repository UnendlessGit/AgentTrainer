import ATCore
import ATLanguage
import SwiftUI

/// "Auto Label" in a recording's instructions: opens the Auto Label sheet, or shows the progress
/// while this recording is being labelled.
struct AutoLabelButton: View {
    let app: AppModel
    let recording: LibraryRecording

    var body: some View {
        let labels = app.labels
        if labels.isLabelling(recording.url) {
            Button { app.autoLabelTarget = AutoLabelTarget(recordings: labels.recordings) } label: {
                HStack(spacing: 6) {
                    ProgressView().controlSize(.small)
                    Text("Labelling \(Int(labels.progress.fraction * 100))%").font(Theme.font(12, .medium)).monospacedDigit()
                }
            }
            .buttonStyle(.atSmall)
            .help(labels.progress.status)
        } else {
            Button { app.autoLabelTarget = AutoLabelTarget(recordings: [recording.url]) } label: { Label("Auto Label", systemImage: "sparkles") }
                .buttonStyle(.atSmall)
                .help("Let a vision-language model on your model server watch this recording and write its instructions")
        }
    }
}

struct LanguageDownloadsRows: View {
    let app: AppModel
    var body: some View {
        HubDownloadRow(app: app, model: LanguageModels.embeddingGemma, purpose: "Reads instructions for the models.")
    }
}

/// Pretrained vision encoders a model can use as its eyes (Models › Vision & language).
struct EncoderDownloadsRows: View {
    let app: AppModel
    var body: some View {
        ForEach(VisionEncoderKind.allCases.filter(\.isViT), id: \.self) { k in
            if let m = LanguageModels.visionEncoders[k] { HubDownloadRow(app: app, model: m, purpose: "Frozen eyes for models (Vision & language › Eyes).") }
        }
    }
}

struct HubDownloadRow: View {
    let app: AppModel
    let model: LanguageModels.HubModel
    let purpose: String
    var body: some View {
        let m = model
        let st = app.hub.state(m)
        Row(title: m.title, detail: "\(purpose) \(m.repo) · \(m.license)\(st.error.map { " · \($0)" } ?? "")") {
            if st.done {
                HStack(spacing: 10) {
                    Text("Ready").font(Theme.font(13)).foregroundStyle(Theme.live)
                    Button("Delete") { app.hub.delete(m) }.buttonStyle(.atSmallDestructive)
                }
            } else if st.running {
                HStack(spacing: 10) {
                    ProgressView(value: st.fraction).tint(Theme.text).frame(width: 120)
                    Button("Cancel") { app.hub.cancel(m) }.buttonStyle(.atSmall)
                }
            } else if app.hub.lmStudioCopy(m) != nil {
                Button("Use LM Studio's copy") { app.hub.importFromLMStudio(m) }.buttonStyle(.atSmallPrimary)
                    .help("LM Studio already has this model. Using its files is instant and takes no extra space.")
            } else {
                Button("Download ~\(m.approximateBytes.bytesText)") { app.hub.start(m) }.buttonStyle(.atSmallPrimary)
            }
        }
    }
}
