import type {
  ExpressionControlMode,
  ExpressionStateSnapshot,
} from "../types/assistant";

interface ExpressionInspectorProps {
  snapshot: ExpressionStateSnapshot;
  onChangeMode: (mode: ExpressionControlMode) => void;
  onApplyPreset: (preset: string) => void;
  onChangeWeight: (name: string, weight: number) => void;
  onResetManual: () => void;
  onToggleAutoBlink: (enabled: boolean) => void;
  onToggleLookAt: (enabled: boolean) => void;
}

const MOOD_PRESETS = [
  "neutral",
  "happy",
  "excited",
  "curious",
  "sad",
  "annoyed",
  "angry",
];

const VISEME_NAMES = new Set(["aa", "ih", "ou", "ee", "oh"]);
const EYE_NAMES = new Set(["blink", "blinkLeft", "blinkRight"]);

export function ExpressionInspector({
  snapshot,
  onChangeMode,
  onApplyPreset,
  onChangeWeight,
  onResetManual,
  onToggleAutoBlink,
  onToggleLookAt,
}: ExpressionInspectorProps) {
  const emotionExpressions = snapshot.availableExpressions.filter(
    (name) =>
      !VISEME_NAMES.has(name) &&
      !EYE_NAMES.has(name) &&
      !name.startsWith("look")
  );
  const visemeExpressions = snapshot.availableExpressions.filter((name) =>
    VISEME_NAMES.has(name)
  );
  const eyeExpressions = snapshot.availableExpressions.filter((name) =>
    EYE_NAMES.has(name)
  );

  const displayedWeight = (name: string): number => {
    if (snapshot.mode === "manual") {
      return snapshot.manualWeights[name] ?? snapshot.weights[name] ?? 0;
    }
    return snapshot.weights[name] ?? 0;
  };

  return (
    <div className="panel-scroll">
      <div className="section-card">
        <div className="section-header">
          <span className="section-title">Chế độ điều khiển khuôn mặt</span>
          <div className="stage-group">
            <button
              type="button"
              className={`btn ${snapshot.mode === "auto" ? "active" : ""}`}
              onClick={() => onChangeMode("auto")}
            >
              Tự động theo Assistant
            </button>
            <button
              type="button"
              className={`btn ${snapshot.mode === "manual" ? "active" : ""}`}
              onClick={() => onChangeMode("manual")}
            >
              Chỉnh thủ công
            </button>
          </div>
        </div>
        <div className="muted-text">
          Ở chế độ Tự động, nét mặt đồng bộ theo assistant_mood trong suốt vòng
          đời animation và tự động hoàn nguyên về trung tính cùng lúc animation kết
          thúc quay về Idle.
        </div>
      </div>

      <div className="section-card">
        <div className="section-header">
          <span className="section-title">Preset cảm xúc nhanh</span>
          <button type="button" className="btn" onClick={onResetManual}>
            Đặt về 0
          </button>
        </div>
        <div className="chip-grid">
          {MOOD_PRESETS.map((preset) => (
            <button
              key={preset}
              type="button"
              className={`btn ${
                snapshot.mode === "manual" && snapshot.activeMood === preset
                  ? "active"
                  : ""
              }`}
              onClick={() => onApplyPreset(preset)}
            >
              {preset}
            </button>
          ))}
        </div>
      </div>

      <div className="section-card">
        <div className="section-header">
          <span className="section-title">Hành vi mắt tự nhiên</span>
        </div>
        <div className="stage-group">
          <button
            type="button"
            className={`btn ${snapshot.autoBlinkEnabled ? "active" : ""}`}
            onClick={() => onToggleAutoBlink(!snapshot.autoBlinkEnabled)}
          >
            Auto Blink: {snapshot.autoBlinkEnabled ? "Bật" : "Tắt"}
          </button>
          <button
            type="button"
            className={`btn ${snapshot.lookAtEnabled ? "active" : ""}`}
            onClick={() => onToggleLookAt(!snapshot.lookAtEnabled)}
          >
            LookAt Camera: {snapshot.lookAtEnabled ? "Bật" : "Tắt"}
          </button>
        </div>
      </div>

      <div className="section-card">
        <div className="section-header">
          <span className="section-title">
            Biểu cảm & Blendshapes ({emotionExpressions.length})
          </span>
        </div>
        {emotionExpressions.length === 0 ? (
          <div className="muted-text">Chưa phát hiện VRM expression nào.</div>
        ) : (
          emotionExpressions.map((name) => {
            const val = displayedWeight(name);
            return (
              <div key={name} className="slider-row">
                <span className="slider-name" title={name}>
                  {name}
                </span>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.01}
                  value={Number(val.toFixed(2))}
                  onChange={(e) => onChangeWeight(name, Number(e.target.value))}
                  className="slider-range"
                />
                <span className="slider-num">{val.toFixed(2)}</span>
              </div>
            );
          })
        )}
      </div>

      {eyeExpressions.length > 0 && (
        <div className="section-card">
          <div className="section-header">
            <span className="section-title">Nháy mắt thủ công</span>
          </div>
          {eyeExpressions.map((name) => {
            const val = displayedWeight(name);
            return (
              <div key={name} className="slider-row">
                <span className="slider-name">{name}</span>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.01}
                  value={Number(val.toFixed(2))}
                  onChange={(e) => onChangeWeight(name, Number(e.target.value))}
                  className="slider-range"
                />
                <span className="slider-num">{val.toFixed(2)}</span>
              </div>
            );
          })}
        </div>
      )}

      {visemeExpressions.length > 0 && (
        <div className="section-card">
          <div className="section-header">
            <span className="section-title">
              Khẩu hình miệng (Visemes cho Bước 9 Voice)
            </span>
          </div>
          {visemeExpressions.map((name) => {
            const val = displayedWeight(name);
            return (
              <div key={name} className="slider-row">
                <span className="slider-name">{name}</span>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.01}
                  value={Number(val.toFixed(2))}
                  onChange={(e) => onChangeWeight(name, Number(e.target.value))}
                  className="slider-range"
                />
                <span className="slider-num">{val.toFixed(2)}</span>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
