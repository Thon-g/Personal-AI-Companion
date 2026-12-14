import { useState } from "react";
import type {
  AgentConfigResponse,
  AgentToolsResponse,
  HudDisplayMode,
  UIDisplaySettings,
  VoiceStatusResponse,
} from "../types/assistant";

interface SystemDrawerProps {
  config: AgentConfigResponse | null;
  toolsOverview: AgentToolsResponse | null;
  voiceStatus: VoiceStatusResponse | null;
  backendUrl: string;
  onChangeBackendUrl: (url: string) => void;
  onRefreshSystem: () => void;
  onPlayAnimation: (animationPath: string, loop?: boolean) => void;
  activeAnimation: string;
  affectionOverride: string;
  onChangeAffectionOverride: (value: string) => void;
  uiSettings: UIDisplaySettings;
  onUpdateUiSettings: (patch: Partial<UIDisplaySettings>) => void;
  onResetUiSettings: () => void;
}

export function SystemDrawer({
  config,
  toolsOverview,
  voiceStatus,
  backendUrl,
  onChangeBackendUrl,
  onRefreshSystem,
  onPlayAnimation,
  activeAnimation,
  affectionOverride,
  onChangeAffectionOverride,
  uiSettings,
  onUpdateUiSettings,
  onResetUiSettings,
}: SystemDrawerProps) {
  const [urlDraft, setUrlDraft] = useState(backendUrl);
  const animations = config?.animations ?? [];

  return (
    <div className="panel-scroll">
      <div className="section-card">
        <div className="section-header">
          <span className="section-title">Kết nối Backend & Tùy chọn Test</span>
          <button type="button" className="btn" onClick={onRefreshSystem}>
            Tải lại
          </button>
        </div>
        <div className="stage-group">
          <input
            className="input"
            style={{ flex: 1 }}
            placeholder="Để trống để dùng Vite proxy (/api -> localhost:8000)"
            value={urlDraft}
            onChange={(e) => setUrlDraft(e.target.value)}
          />
          <button
            type="button"
            className="btn primary"
            onClick={() => onChangeBackendUrl(urlDraft)}
          >
            Áp dụng
          </button>
        </div>

        <div className="stage-group">
          <span className="muted-text">Override affection (0-100, trống = lấy từ DB):</span>
          <input
            className="input compact-num-input"
            type="number"
            min={0}
            max={100}
            value={affectionOverride}
            onChange={(e) => onChangeAffectionOverride(e.target.value)}
          />
        </div>
      </div>

      <div className="section-card">
        <div className="section-header">
          <span className="section-title">Cài đặt giao diện & Focus 3D</span>
          <button type="button" className="btn" onClick={onResetUiSettings}>
            Mặc định
          </button>
        </div>
        <div className="toggle-row">
          <span>Hiển thị HUD trên sân khấu 3D</span>
          <div className="stage-group">
            {(["full", "minimal", "hidden"] as HudDisplayMode[]).map((mode) => (
              <button
                key={mode}
                type="button"
                className={`btn ${uiSettings.hudMode === mode ? "active" : ""}`}
                onClick={() => onUpdateUiSettings({ hudMode: mode })}
              >
                {mode === "full"
                  ? "Đầy đủ"
                  : mode === "minimal"
                  ? "Tối giản"
                  : "Ẩn"}
              </button>
            ))}
          </div>
        </div>
        <div className="toggle-row">
          <span>Phóng to Avatar 3D (ẩn bảng phải)</span>
          <button
            type="button"
            className={`btn ${uiSettings.focusMode ? "active" : ""}`}
            onClick={() =>
              onUpdateUiSettings({ focusMode: !uiSettings.focusMode })
            }
          >
            {uiSettings.focusMode ? "Đang bật" : "Đang tắt"}
          </button>
        </div>
        <div className="toggle-row">
          <span>Thanh công cụ sân khấu dưới đáy</span>
          <button
            type="button"
            className={`btn ${uiSettings.showStageToolbar ? "active" : ""}`}
            onClick={() =>
              onUpdateUiSettings({
                showStageToolbar: !uiSettings.showStageToolbar,
              })
            }
          >
            {uiSettings.showStageToolbar ? "Hiện" : "Ẩn"}
          </button>
        </div>
        <div className="toggle-row">
          <span>Thanh Phiên chat & Provider ở Chat</span>
          <button
            type="button"
            className={`btn ${uiSettings.showChatMetaToolbar ? "active" : ""}`}
            onClick={() =>
              onUpdateUiSettings({
                showChatMetaToolbar: !uiSettings.showChatMetaToolbar,
              })
            }
          >
            {uiSettings.showChatMetaToolbar ? "Hiện" : "Ẩn"}
          </button>
        </div>
        <div className="toggle-row">
          <span>Thanh nút Voice mở rộng (Loa / Ngắt lời)</span>
          <button
            type="button"
            className={`btn ${uiSettings.showVoiceControlsBar ? "active" : ""}`}
            onClick={() =>
              onUpdateUiSettings({
                showVoiceControlsBar: !uiSettings.showVoiceControlsBar,
              })
            }
          >
            {uiSettings.showVoiceControlsBar ? "Hiện" : "Tối giản"}
          </button>
        </div>
      </div>

      <div className="section-card">
        <div className="section-header">
          <span className="section-title">Voice Pipeline (WebRTC)</span>
          <span className="muted-text">
            {voiceStatus?.enabled ? "Đã bật" : "Đang tắt"}
          </span>
        </div>
        {voiceStatus ? (
          <div className="list-item">
            <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
              <strong>
                STT: {voiceStatus.stt_provider} ({voiceStatus.stt_model})
              </strong>
              <span className="muted-text">
                TTS: {voiceStatus.tts_provider} | Voice refs:{" "}
                {voiceStatus.voice_reference_count} | Active sessions:{" "}
                {voiceStatus.active_sessions}
              </span>
            </div>
          </div>
        ) : (
          <div className="muted-text">Chưa lấy được trạng thái Voice Pipeline.</div>
        )}
      </div>

      <div className="section-card">
        <div className="section-header">
          <span className="section-title">
            Kiểm thử Animation ({animations.length})
          </span>
          <span className="muted-text">
            Idle mặc định: {config?.default_idle || "NEU/Idle.fbx"}
          </span>
        </div>
        {animations.length === 0 ? (
          <div className="muted-text">Chưa lấy được danh sách animation từ Backend.</div>
        ) : (
          <div className="chip-grid">
            {animations.map((anim) => (
              <button
                key={anim}
                type="button"
                className={`btn ${activeAnimation === anim ? "active" : ""}`}
                onClick={() => onPlayAnimation(anim)}
              >
                {anim}
              </button>
            ))}
          </div>
        )}
      </div>

      <div className="section-card">
        <div className="section-header">
          <span className="section-title">
            MCP Tools ({toolsOverview?.tools.length ?? 0})
          </span>
          <span className="muted-text">
            MCP: {toolsOverview?.enabled ? "Bật" : "Tắt"}
          </span>
        </div>
        {toolsOverview?.servers.map((srv) => (
          <div key={srv.name} className="list-item">
            <div>
              <strong>
                Server: {srv.name} ({srv.transport})
              </strong>
              <div className="muted-text">
                Trạng thái: {srv.connected ? "Connected" : "Disconnected"} |{" "}
                {srv.tool_count} tools
                {srv.error ? ` | Error: ${srv.error}` : ""}
              </div>
            </div>
          </div>
        ))}
        {toolsOverview?.tools.map((tool) => (
          <div key={tool.name} className="list-item">
            <div style={{ display: "flex", flexDirection: "column", gap: 3 }}>
              <strong>
                {tool.name} [{tool.server}]
              </strong>
              <span className="muted-text">{tool.description}</span>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
