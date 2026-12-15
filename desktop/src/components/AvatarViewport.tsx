import { useEffect, useRef, useState, type ChangeEvent } from "react";
import { DiagnosticsPopover } from "./DiagnosticsPopover";
import {
  IconActivity,
  IconCollapse,
  IconMic,
  IconMicOff,
  IconSliders,
  IconStop,
  IconVolume,
  IconVolumeOff,
} from "./Icons";
import type { CameraPreset } from "../avatar/vrmSceneManager";
import type {
  EmotionUpdateData,
  ExpressionControlMode,
  HudDisplayMode,
  VoiceConnectionState,
  VoiceVadStatus,
} from "../types/assistant";

interface AvatarViewportProps {
  onMountContainer: (el: HTMLDivElement) => void;
  models: string[];
  selectedModel: string;
  onSelectModel: (url: string, label: string) => void;
  onUploadCustomVrm: (file: File) => void;
  onSelectCameraPreset: (preset: CameraPreset) => void;
  onReturnIdle: () => void;
  loadingModel: boolean;
  loadError: string | null;
  emotionState: EmotionUpdateData;
  activeAnimation: string;
  expressionMode: ExpressionControlMode;
  affectionMin?: number;
  affectionMax?: number;
  voiceConnState: VoiceConnectionState;
  vadStatus: VoiceVadStatus;
  mouthLevel: number;
  hudMode: HudDisplayMode;
  showStageToolbar: boolean;
  focusMode: boolean;
  diagnosticsOpen: boolean;
  onToggleDiagnostics: () => void;
  micActive: boolean;
  ttsEnabled: boolean;
  isSpeakingOrStreaming: boolean;
  onToggleMic: () => void;
  onToggleTts: () => void;
  onStopSpeaking: () => void;
  onExitFocusMode: () => void;
  hidden?: boolean;
}

const VAD_SHORT_LABELS: Record<VoiceVadStatus, string> = {
  idle: "Voice sẵn sàng",
  listening: "Đang nghe",
  speaking: "Đang nói...",
  thinking: "Đang nghĩ...",
  tts: "AI đang nói",
};

export function AvatarViewport({
  onMountContainer,
  models,
  selectedModel,
  onSelectModel,
  onUploadCustomVrm,
  onSelectCameraPreset,
  onReturnIdle,
  loadingModel,
  loadError,
  emotionState,
  activeAnimation,
  expressionMode,
  affectionMin = 0,
  affectionMax = 100,
  voiceConnState,
  vadStatus,
  mouthLevel,
  hudMode,
  showStageToolbar,
  focusMode,
  diagnosticsOpen,
  onToggleDiagnostics,
  micActive,
  ttsEnabled,
  isSpeakingOrStreaming,
  onToggleMic,
  onToggleTts,
  onStopSpeaking,
  onExitFocusMode,
  hidden = false,
}: AvatarViewportProps) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [stageMenuOpen, setStageMenuOpen] = useState(false);

  useEffect(() => {
    if (hostRef.current) {
      onMountContainer(hostRef.current);
    }
  }, [onMountContainer]);

  const handleFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (file) {
      onUploadCustomVrm(file);
    }
    event.target.value = "";
  };

  const showCompanionBadge = hudMode !== "hidden";
  const showFullDiagnostics = hudMode === "full" || diagnosticsOpen;

  return (
    <section
      className={`stage-pane ${focusMode ? "focused" : ""} ${hidden ? "stage-hidden" : ""
        }`}
      aria-hidden={hidden}
    >
      <div ref={hostRef} className="stage-canvas-host" />

      {showCompanionBadge && (
        <div className="stage-overlay-top-left">
          <div className="companion-pill">
            <span
              className={`mood-dot mood-${(
                emotionState.assistant_mood || "neutral"
              ).toLowerCase()}`}
            />
            <span className="companion-mood-text">
              {emotionState.assistant_mood}
            </span>
            {voiceConnState === "connected" && (
              <>
                <span className="pill-divider" />
                <span className="companion-voice-text">
                  {VAD_SHORT_LABELS[vadStatus]}
                </span>
              </>
            )}
            <button
              type="button"
              className={`pill-icon-toggle ${showFullDiagnostics ? "active" : ""}`}
              onClick={onToggleDiagnostics}
              title="Bật/tắt bảng chẩn đoán chi tiết"
              aria-label="Chẩn đoán chi tiết"
            >
              <IconActivity size={13} />
            </button>
          </div>

          {showFullDiagnostics && (
            <DiagnosticsPopover
              emotionState={emotionState}
              activeAnimation={activeAnimation}
              expressionMode={expressionMode}
              affectionMin={affectionMin}
              affectionMax={affectionMax}
              voiceConnState={voiceConnState}
              vadStatus={vadStatus}
              mouthLevel={mouthLevel}
              onClose={diagnosticsOpen ? onToggleDiagnostics : undefined}
            />
          )}
        </div>
      )}

      {focusMode && (
        <div className="focus-floating-bar">
          <button
            type="button"
            className={`btn btn-icon-label ${micActive ? "active" : ""}`}
            onClick={onToggleMic}
            title={micActive ? "Tắt Mic" : "Bật Mic"}
          >
            {micActive ? <IconMic size={14} /> : <IconMicOff size={14} />}
            <span>{micActive ? "Mic Bật" : "Mic"}</span>
          </button>
          <button
            type="button"
            className={`btn btn-icon-label ${ttsEnabled ? "active" : ""}`}
            onClick={onToggleTts}
            title={ttsEnabled ? "Tắt Loa TTS" : "Bật Loa TTS"}
          >
            {ttsEnabled ? <IconVolume size={14} /> : <IconVolumeOff size={14} />}
            <span>Loa</span>
          </button>
          {(isSpeakingOrStreaming || vadStatus === "tts") && (
            <button
              type="button"
              className="btn danger btn-icon-label"
              onClick={onStopSpeaking}
            >
              <IconStop size={13} />
              <span>Dừng</span>
            </button>
          )}
          <button
            type="button"
            className="btn primary btn-icon-label"
            onClick={onExitFocusMode}
          >
            <IconCollapse size={14} />
            <span>Mở bảng Chat</span>
          </button>
        </div>
      )}

      {loadingModel && (
        <div className="stage-overlay-msg">Đang tải VRM model...</div>
      )}

      {loadError && !loadingModel && (
        <div className="stage-overlay-msg error">{loadError}</div>
      )}

      {showStageToolbar && (
        <div className="stage-controls-anchor">
          {stageMenuOpen && (
            <div className="stage-quick-popover">
              <div className="stage-popover-row">
                <span className="muted-text">VRM Model</span>
                <select
                  className="select stage-model-select"
                  value={selectedModel}
                  onChange={(e) => {
                    const name = e.target.value;
                    onSelectModel(`/models/${encodeURIComponent(name)}`, name);
                  }}
                >
                  {models.map((name) => (
                    <option key={name} value={name}>
                      {name}
                    </option>
                  ))}
                </select>
                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".vrm"
                  hidden
                  onChange={handleFileChange}
                />
                <button
                  type="button"
                  className="btn"
                  onClick={() => fileInputRef.current?.click()}
                >
                  Nạp .vrm
                </button>
              </div>
            </div>
          )}

          <div className="stage-compact-dock">
            <button
              type="button"
              className="dock-btn"
              onClick={() => onSelectCameraPreset("full")}
            >
              Toàn thân
            </button>
            <button
              type="button"
              className="dock-btn"
              onClick={() => onSelectCameraPreset("upper")}
            >
              Nửa trên
            </button>
            <button
              type="button"
              className="dock-btn"
              onClick={() => onSelectCameraPreset("face")}
            >
              Cận mặt
            </button>
            <span className="dock-sep" />
            <button type="button" className="dock-btn" onClick={onReturnIdle}>
              Idle
            </button>
            <button
              type="button"
              className={`dock-btn ${stageMenuOpen ? "active" : ""}`}
              onClick={() => setStageMenuOpen((prev) => !prev)}
              title="Đổi VRM Model"
            >
              <IconSliders size={13} />
              <span>Model</span>
            </button>
          </div>
        </div>
      )}
    </section>
  );
}
