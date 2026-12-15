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
  onToggleAutoBlink?: (enabled: boolean) => void;
  onToggleLookAt?: (enabled: boolean) => void;
  hideEyeToggles?: boolean;
}

const MOOD_PRESETS = [
  "neutral",
  "happy",
  "excited",
  "curious",
  "caring",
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
  hideEyeToggles = false,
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
    <div className="panel-sections">
      <div className="panel-section">
        <div className="section-header">
          <span className="section-title">Chế độ đồng bộ khuôn mặt</span>
          <div className="segmented-control">
            <button
              type="button"
              className={`seg-btn ${snapshot.mode === "auto" ? "active" : ""}`}
              onClick={() => onChangeMode("auto")}
            >
              Tự động
            </button>
            <button
              type="button"
              className={`seg-btn ${snapshot.mode === "manual" ? "active" : ""}`}
              onClick={() => onChangeMode("manual")}
            >
              Thủ công
            </button>
          </div>
        </div>
        <p className="muted-text" style={{ margin: 0 }}>
          Chế độ Tự động đồng bộ theo tâm trạng và tự hoàn nguyên khi
          animation kết thúc quay về Idle.
        </p>
      </div>

      <div className="panel-section">
        <div className="section-header">
          <span className="section-title">Xem trước biểu cảm nhanh</span>
          <button type="button" className="btn" onClick={onResetManual}>
            Đặt về 0
          </button>
        </div>
        <div className="chip-grid">
          {MOOD_PRESETS.map((preset) => (
            <button
              key={preset}
              type="button"
              className={`btn ${snapshot.mode === "manual" && snapshot.activeMood === preset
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

      {!hideEyeToggles && onToggleAutoBlink && onToggleLookAt && (
        <div className="panel-section">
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
      )}

      <div className="panel-section">
        <div className="section-header">
          <span className="section-title">
            Blendshapes ({emotionExpressions.length})
          </span>
        </div>
        {emotionExpressions.length === 0 ? (
          <div className="muted-text">Chưa phát hiện VRM expression nào.</div>
        ) : (
          <div className="slider-stack">
            {emotionExpressions.map((name) => {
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
            })}
          </div>
        )}
      </div>

      {eyeExpressions.length > 0 && (
        <div className="panel-section">
          <div className="section-header">
            <span className="section-title">Nháy mắt thủ công</span>
          </div>
          <div className="slider-stack">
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
        </div>
      )}

      {visemeExpressions.length > 0 && (
        <div className="panel-section">
          <div className="section-header">
            <span className="section-title">Khẩu hình miệng (Visemes)</span>
          </div>
          <div className="slider-stack">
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
        </div>
      )}
    </div>
  );
}
