import { IconClose } from "./Icons";
import type {
  EmotionUpdateData,
  ExpressionControlMode,
  VoiceConnectionState,
  VoiceVadStatus,
} from "../types/assistant";

interface DiagnosticsPopoverProps {
  emotionState: EmotionUpdateData;
  activeAnimation: string;
  expressionMode: ExpressionControlMode;
  affectionMin: number;
  affectionMax: number;
  voiceConnState: VoiceConnectionState;
  vadStatus: VoiceVadStatus;
  mouthLevel: number;
  onClose?: () => void;
}

export function DiagnosticsPopover({
  emotionState,
  activeAnimation,
  expressionMode,
  affectionMin,
  affectionMax,
  voiceConnState,
  vadStatus,
  mouthLevel,
  onClose,
}: DiagnosticsPopoverProps) {
  const pct = Math.max(
    0,
    Math.min(
      100,
      ((emotionState.affection_points - affectionMin) /
        Math.max(1, affectionMax - affectionMin)) *
      100
    )
  );

  return (
    <div className="diagnostics-card" role="region" aria-label="AI Diagnostics">
      <div className="diagnostics-header">
        <span className="diagnostics-title">Diagnostics</span>
        {onClose && (
          <button
            type="button"
            className="btn-ghost-icon"
            onClick={onClose}
            aria-label="Đóng chẩn đoán"
          >
            <IconClose size={13} />
          </button>
        )}
      </div>

      <div className="diag-grid">
        <div className="hud-row">
          <span className="hud-label">Assistant Mood</span>
          <span className="hud-value">{emotionState.assistant_mood}</span>
        </div>
        <div className="hud-row">
          <span className="hud-label">Facial Sync</span>
          <span className="hud-value">
            {emotionState.facial_expression || emotionState.assistant_mood} (
            {expressionMode === "auto" ? "auto" : "manual"})
          </span>
        </div>
        <div className="hud-row">
          <span className="hud-label">User Emotion</span>
          <span className="hud-value">
            {emotionState.user_emotion || emotionState.emotion} (
            {Math.round((emotionState.emotion_intensity ?? 0) * 100)}%)
          </span>
        </div>
        <div className="hud-row">
          <span className="hud-label">Attitude / Target</span>
          <span className="hud-value">
            {emotionState.user_attitude || "neutral"} ·{" "}
            {emotionState.attitude_target || "unclear"}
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
          <div className="affection-bar-fill" style={{ width: `${pct}%` }} />
        </div>
        <div className="hud-row" style={{ marginTop: 6 }}>
          <span className="hud-label">Animation</span>
          <span className="hud-value">{activeAnimation || "Idle"}</span>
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
  );
}
