import Foundation
import AppKit
import Observation

@Observable
@MainActor
final class DampfAblassenWorkflow: Workflow {
    let type = WorkflowType.dampfAblassen
    var phase: WorkflowPhase = .idle {
        didSet { onPhaseChange?(phase) }
    }
    var onOutput: WorkflowOutputHandler?
    var onPhaseChange: WorkflowPhaseChangeHandler?

    private let recorder = AudioRecorder()
    private let settings: DampfAblassenSettings
    private let customTerms: [String]
    private let language: String
    private let localModelName: String
    private let useLocalBackend: Bool
    private var processingTask: Task<Void, Never>?

    init(settings: DampfAblassenSettings, customTerms: [String] = [], language: String = "de", localModelName: String = "", useLocalBackend: Bool = false) {
        self.settings = settings
        self.customTerms = customTerms
        self.language = language
        self.localModelName = localModelName
        self.useLocalBackend = useLocalBackend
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

    // MARK: - Two-Phase Processing

    private func processRecording() {
        guard let url = recorder.recordingURL else {
            phase = .error("Keine Aufnahme vorhanden.")
            return
        }

        phase = .running("Wird transkribiert ...")
        let recordingDuration = recorder.lastRecordingDuration
        let vocabularyHints = recordingDuration >= 0.9 ? customTerms : []
        let capturedSettings = settings
        let capturedLanguage = language
        let capturedModelName = localModelName
        let capturedUseLocal = useLocalBackend

        processingTask = Task {
            defer {
                try? FileManager.default.removeItem(at: url)
            }

            do {
                // Phase 1: Transkription
                let rawText: String
                if capturedUseLocal {
                    rawText = try await LocalTranscriptionService.shared.transcribe(
                        audioURL: url,
                        language: capturedLanguage,
                        modelName: capturedModelName
                    )
                } else {
                    rawText = try await TranscriptionService.transcribe(
                        audioURL: url,
                        customTerms: vocabularyHints,
                        language: capturedLanguage
                    )
                }

                let cleanedRawText = TranscriptionQualityService.cleanedTranscript(rawText)
                guard !TranscriptionQualityService.isLikelyArtifact(cleanedRawText, recordingDuration: recordingDuration) else {
                    phase = .error("Keine Aufnahme erkannt.")
                    return
                }

                if Task.isCancelled { return }

                // Phase 2: Textverarbeitung
                phase = .running("Wird umformuliert ...")

                if capturedUseLocal {
                    #if canImport(FoundationModels)
                    if #available(macOS 26.0, *) {
                        let answer = try await LLMService.dampfAblassenWithFoundationModels(
                            text: cleanedRawText,
                            settings: capturedSettings
                        )
                        let cleanedAnswer = TranscriptionQualityService.cleanedTranscript(answer)
                        guard cleanedAnswer != "KEINE_AUFNAHME_ERKANNT" else {
                            phase = .error("Keine Aufnahme erkannt.")
                            return
                        }
                        phase = .done(cleanedAnswer)
                        onOutput?(cleanedAnswer)
                    } else {
                        phase = .error("Apple Intelligence erfordert macOS 26.")
                    }
                    #else
                    phase = .error("Apple Intelligence ist auf diesem Gerät nicht verfügbar.")
                    #endif
                } else {
                    let answer = try await LLMService.dampfAblassen(
                        text: cleanedRawText,
                        systemPrompt: capturedSettings.systemPrompt
                    )
                    let cleanedAnswer = TranscriptionQualityService.cleanedTranscript(answer)
                    guard cleanedAnswer != "KEINE_AUFNAHME_ERKANNT" else {
                        phase = .error("Keine Aufnahme erkannt.")
                        return
                    }
                    phase = .done(cleanedAnswer)
                    onOutput?(cleanedAnswer)
                }
            } catch {
                phase = .error(error.localizedDescription)
            }
        }
    }
}
