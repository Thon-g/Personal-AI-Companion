import { useRef, useState, type ChangeEvent } from "react";
import { ExpressionInspector } from "./ExpressionInspector";
import type { CameraPreset } from "../avatar/vrmSceneManager";
import type {
  ExpressionControlMode,
  ExpressionStateSnapshot,
} from "../types/assistant";

type CharacterSubTab = "model" | "expressions" | "animations";

interface CharacterPanelProps {
  models: string[];
  selectedModel: string;
  onSelectModel: (url: string, label: string) => void;
  onUploadCustomVrm: (file: File) => void;
  onSelectCameraPreset: (preset: CameraPreset) => void;
  onReturnIdle: () => void;
  animations: string[];
  defaultIdle: string;
  activeAnimation: string;
  onPlayAnimation: (animationPath: string, loop?: boolean) => void;
  snapshot: ExpressionStateSnapshot;
  onChangeMode: (mode: ExpressionControlMode) => void;
  onApplyPreset: (preset: string) => void;
  onChangeWeight: (name: string, weight: number) => void;
  onResetManual: () => void;
  onToggleAutoBlink: (enabled: boolean) => void;
  onToggleLookAt: (enabled: boolean) => void;
}

function groupAnimationsByCategory(animations: string[]): Array<[string, string[]]> {
  const groups = new Map<string, string[]>();
  for (const anim of animations) {
    const slashIdx = anim.indexOf("/");
    const category = slashIdx > 0 ? anim.slice(0, slashIdx).toUpperCase() : "OTHER";
    const list = groups.get(category) ?? [];
    list.push(anim);
    groups.set(category, list);
  }
  return Array.from(groups.entries());
}

export function CharacterPanel({
  models,
  selectedModel,
  onSelectModel,
  onUploadCustomVrm,
  onSelectCameraPreset,
  onReturnIdle,
  animations,
  defaultIdle,
  activeAnimation,
  onPlayAnimation,
  snapshot,
  onChangeMode,
  onApplyPreset,
  onChangeWeight,
  onResetManual,
  onToggleAutoBlink,
  onToggleLookAt,
}: CharacterPanelProps) {
  const [subTab, setSubTab] = useState<CharacterSubTab>("model");
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const groupedAnimations = groupAnimationsByCategory(animations);

  const handleFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (file) {
      onUploadCustomVrm(file);
    }
    event.target.value = "";
  };

  return (
    <div className="panel-body">
      <div className="subtab-bar">
        <div className="segmented-control">
          <button
            type="button"
            className={`seg-btn ${subTab === "model" ? "active" : ""}`}
            onClick={() => setSubTab("model")}
          >
            Model & Camera
          </button>
          <button
            type="button"
            className={`seg-btn ${subTab === "expressions" ? "active" : ""}`}
            onClick={() => setSubTab("expressions")}
          >
            Biểu cảm
          </button>
          <button
            type="button"
            className={`seg-btn ${subTab === "animations" ? "active" : ""}`}
            onClick={() => setSubTab("animations")}
          >
            Animation
          </button>
        </div>
      </div>

      <div className="panel-scroll">
        {subTab === "model" && (
          <div className="panel-sections">
            <div className="panel-section">
              <div className="section-header">
                <span className="section-title">VRM Model ({models.length})</span>
                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".vrm"
                  hidden
                  onChange={handleFileChange}
                />
                <button
                  type="button"
                  className="btn primary"
                  onClick={() => fileInputRef.current?.click()}
                >
                  Tải file .vrm
                </button>
              </div>
              <div className="chip-grid">
                {models.map((name) => (
                  <button
                    key={name}
                    type="button"
                    className={`btn ${selectedModel === name ? "active" : ""}`}
                    onClick={() =>
                      onSelectModel(`/models/${encodeURIComponent(name)}`, name)
                    }
                  >
                    {name}
                  </button>
                ))}
              </div>
            </div>

            <div className="panel-section">
              <div className="section-header">
                <span className="section-title">Góc máy & Tư thế</span>
                <button type="button" className="btn" onClick={onReturnIdle}>
                  Về Idle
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
              </div>
            </div>

            <div className="panel-section">
              <div className="section-header">
                <span className="section-title">Hành vi mắt & ánh nhìn</span>
              </div>
              <div className="toggle-row">
                <span>Tự động chớp mắt (Auto Blink)</span>
                <button
                  type="button"
                  className={`btn ${snapshot.autoBlinkEnabled ? "active" : ""}`}
                  onClick={() => onToggleAutoBlink(!snapshot.autoBlinkEnabled)}
                >
                  {snapshot.autoBlinkEnabled ? "Bật" : "Tắt"}
                </button>
              </div>
              <div className="toggle-row">
                <span>Hướng mắt nhìn theo Camera</span>
                <button
                  type="button"
                  className={`btn ${snapshot.lookAtEnabled ? "active" : ""}`}
                  onClick={() => onToggleLookAt(!snapshot.lookAtEnabled)}
                >
                  {snapshot.lookAtEnabled ? "Bật" : "Tắt"}
                </button>
              </div>
            </div>
          </div>
        )}

        {subTab === "expressions" && (
          <ExpressionInspector
            snapshot={snapshot}
            onChangeMode={onChangeMode}
            onApplyPreset={onApplyPreset}
            onChangeWeight={onChangeWeight}
            onResetManual={onResetManual}
            hideEyeToggles
          />
        )}

        {subTab === "animations" && (
          <div className="panel-sections">
            <div className="panel-section">
              <div className="section-header">
                <span className="section-title">
                  Animation Catalog ({animations.length})
                </span>
                <button type="button" className="btn" onClick={onReturnIdle}>
                  Về Idle
                </button>
              </div>
              <div className="muted-text">
                Idle mặc định: <strong>{defaultIdle || "NEU/Idle.fbx"}</strong> ·
                Đang phát: <strong>{activeAnimation || "Chưa phát"}</strong>
              </div>
            </div>

            {animations.length === 0 ? (
              <div className="panel-section">
                <div className="muted-text">
                  Chưa lấy được danh sách animation từ Backend.
                </div>
              </div>
            ) : (
              groupedAnimations.map(([category, items]) => (
                <div key={category} className="panel-section">
                  <div className="section-header">
                    <span className="section-title">
                      Nhóm {category} ({items.length})
                    </span>
                  </div>
                  <div className="chip-grid">
                    {items.map((anim) => {
                      const label = anim.includes("/")
                        ? anim.slice(anim.indexOf("/") + 1)
                        : anim;
                      return (
                        <button
                          key={anim}
                          type="button"
                          className={`btn ${activeAnimation === anim ? "active" : ""}`}
                          onClick={() => onPlayAnimation(anim)}
                          title={anim}
                        >
                          {label}
                        </button>
                      );
                    })}
                  </div>
                </div>
              ))
            )}
          </div>
        )}
      </div>
    </div>
  );
}
