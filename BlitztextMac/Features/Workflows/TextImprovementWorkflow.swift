import Foundation
import AppKit
import Observation

@Observable
@MainActor
final class TextImprovementWorkflow: Workflow {
    let type = WorkflowType.textImprover
    var phase: WorkflowPhase = .idle {
        didSet { onPhaseChange?(phase) }
    }
    var onOutput: WorkflowOutputHandler?
    var onPhaseChange: WorkflowPhaseChangeHandler?

    private let recorder = AudioRecorder()
    private let settings: TextImprovementSettings
    private let language: String
    private let localModelName: String
    private var processingTask: Task<Void, Never>?

    init(settings: TextImprovementSettings, language: String = "de", localModelName: String) {
        self.settings = settings
        self.language = language
        self.localModelName = localModelName
    }

    // MARK: - Recording State

    var isRecording: Bool { recorder.isRecording }
    var audioLevel: Float { recorder.audioLevel }

    // MARK: - Workflow Protocol

    func start() {
        phase = .running("Aufnahme läuft ...")
        recorder.startRecording()

        if let error = recorder.errorMessage {
            phase = .error(error)
        }
    }

    func stop() {
        if recorder.isRecording {
            recorder.stopRecording()
            guard !TranscriptionQualityService.shouldRejectRecording(duration: recorder.lastRecordingDuration) else {
                recorder.discardRecording()
                phase = .error("Keine Aufnahme erkannt.")
                return
            }
            processRecording()
        } else {
            processingTask?.cancel()
            phase = .idle
        }
    }

    func reset() {
        processingTask?.cancel()
        if recorder.isRecording {
            recorder.stopRecording()
        }
        recorder.discardRecording()
        phase = .idle
    }

    // MARK: - Two-Phase Processing: Transkription (lokal, WhisperKit) → Textverbesserung (Apple Intelligence)

    private func processRecording() {
        guard let url = recorder.recordingURL else {
            phase = .error("Keine Aufnahme vorhanden.")
            return
        }

        phase = .running("Wird transkribiert ...")
        let recordingDuration = recorder.lastRecordingDuration
        let capturedModelName = localModelName

        processingTask = Task {
            defer {
                try? FileManager.default.removeItem(at: url)
            }

            do {
                // Phase 1: Transkription (lokal, WhisperKit)
                let rawText = try await LocalTranscriptionService.shared.transcribe(
                    audioURL: url,
                    language: language,
                    modelName: capturedModelName
                )
                let cleanedRawText = TranscriptionQualityService.cleanedTranscript(rawText)
                guard !TranscriptionQualityService.isLikelyArtifact(cleanedRawText, recordingDuration: recordingDuration) else {
                    phase = .error("Keine Aufnahme erkannt.")
                    return
                }

                if Task.isCancelled { return }

                // Phase 2: Apple Intelligence improvement
                phase = .running("Text wird verbessert ...")

                #if canImport(FoundationModels)
                if #available(macOS 26.0, *) {
                    let improved = try await LLMService.improveWithFoundationModels(
                        text: cleanedRawText,
                        settings: settings
                    )
                    let cleanedImproved = TranscriptionQualityService.cleanedTranscript(improved)
                    phase = .done(cleanedImproved)
                    onOutput?(cleanedImproved)
                } else {
                    phase = .error("Apple Intelligence erfordert macOS 26.")
                }
                #else
                phase = .error("Apple Intelligence ist auf diesem Gerät nicht verfügbar.")
                #endif
            } catch {
                phase = .error(error.localizedDescription)
            }
        }
    }
}
