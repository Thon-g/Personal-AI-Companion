import { useEffect, useRef, type ChangeEvent } from "react";
import type { CameraPreset } from "../avatar/vrmSceneManager";
import type {
  EmotionUpdateData,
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
  expressionMode: "auto" | "manual";
  affectionMin?: number;
  affectionMax?: number;
  voiceConnState: VoiceConnectionState;
  vadStatus: VoiceVadStatus;
  mouthLevel: number;
  hudMode: HudDisplayMode;
  showStageToolbar: boolean;
  focusMode: boolean;
  micActive: boolean;
  ttsEnabled: boolean;
  isSpeakingOrStreaming: boolean;
  onToggleMic: () => void;
  onToggleTts: () => void;
  onStopSpeaking: () => void;
  onExitFocusMode: () => void;
}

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
  micActive,
  ttsEnabled,
  isSpeakingOrStreaming,
  onToggleMic,
  onToggleTts,
  onStopSpeaking,
  onExitFocusMode,
}: AvatarViewportProps) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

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

  return (
    <section className={`stage-pane ${focusMode ? "focused" : ""}`}>
      <div ref={hostRef} className="stage-canvas-host" />

      {hudMode === "full" && (
        <div className="stage-hud">
          <div className="hud-card">
            <div className="hud-row">
              <span className="hud-label">Assistant Mood</span>
              <span className="hud-value">{emotionState.assistant_mood}</span>
            </div>
            <div className="hud-row">
              <span className="hud-label">User Emotion</span>
              <span className="hud-value">
                {emotionState.user_emotion || emotionState.emotion} (
                {Math.round((emotionState.emotion_intensity ?? 0) * 100)}%)
              </span>
            </div>
            <div className="hud-row">
              <span className="hud-label">Relationship</span>
              <span className="hud-value">
                {emotionState.relationship_tier} ({emotionState.affection_points}/
                {affectionMax})
                {(emotionState.positive_streak ?? 0) >= 2
                  ? ` [+${emotionState.positive_streak}]`
                  : (emotionState.negative_streak ?? 0) >= 2
                  ? ` [-${emotionState.negative_streak}]`
                  : ""}
              </span>
            </div>
            <div className="affection-bar-track">
              <div
                className="affection-bar-fill"
                style={{
                  width: `${Math.max(
                    0,
                    Math.min(
                      100,
                      ((emotionState.affection_points - affectionMin) /
                        Math.max(1, affectionMax - affectionMin)) *
                        100
                    )
                  )}%`,
                }}
              />
            </div>
          </div>

          <div className="hud-card">
            <div className="hud-row">
              <span className="hud-label">Animation</span>
              <span className="hud-value">{activeAnimation || "Chưa phát"}</span>
            </div>
            <div className="hud-row">
              <span className="hud-label">Facial Sync</span>
              <span className="hud-value">
                {expressionMode === "auto" ? "Tự động" : "Thủ công"}
              </span>
            </div>
            <div className="hud-row">
              <span className="hud-label">WebRTC Voice</span>
              <span className="hud-value">
                {voiceConnState === "connected" ? vadStatus : voiceConnState} (
                {Math.round(mouthLevel * 100)}%)
              </span>
            </div>
          </div>
        </div>
      )}

      {hudMode === "minimal" && (
        <div className="stage-hud">
          <div className="hud-card">
            <div className="hud-row">
              <span className="hud-label">Mood</span>
              <span className="hud-value">{emotionState.assistant_mood}</span>
            </div>
            <div className="hud-row">
              <span className="hud-label">Mic / Voice</span>
              <span className="hud-value">
                {micActive ? "Mic Bật" : "Mic Tắt"} |{" "}
                {voiceConnState === "connected" ? vadStatus : "Offline"}
              </span>
            </div>
          </div>
        </div>
      )}

      {focusMode && (
        <div className="focus-floating-bar">
          <button
            type="button"
            className={`btn ${micActive ? "active" : ""}`}
            onClick={onToggleMic}
          >
            {micActive ? "Tắt Mic" : "Bật Mic"}
          </button>
          <button
            type="button"
            className={`btn ${ttsEnabled ? "active" : ""}`}
            onClick={onToggleTts}
          >
            Loa: {ttsEnabled ? "Bật" : "Tắt"}
          </button>
          {(isSpeakingOrStreaming || vadStatus === "tts") && (
            <button type="button" className="btn danger" onClick={onStopSpeaking}>
              Dừng nói
            </button>
          )}
          <button type="button" className="btn primary" onClick={onExitFocusMode}>
            Mở bảng Chat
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
        <div className="stage-bottom-bar">
          <div className="stage-group">
            <select
              className="select stage-model-select"
              value={selectedModel}
              onChange={(e) => {
                const name = e.target.value;
                onSelectModel(`/models/${encodeURIComponent(name)}`, name);
              }}
              title="Chọn VRM model"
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

          <div className="stage-group">
            <button
              type="button"
              className="btn"
              onClick={() => onSelectCameraPreset("full")}
            >
              Toàn thân
            </button>
            <button
              type="button"
              className="btn"
              onClick={() => onSelectCameraPreset("upper")}
            >
              Nửa trên
            </button>
            <button
              type="button"
              className="btn"
              onClick={() => onSelectCameraPreset("face")}
            >
              Cận mặt
            </button>
            <button type="button" className="btn" onClick={onReturnIdle}>
              Về Idle
            </button>
          </div>
        </div>
      )}
    </section>
  );
}
