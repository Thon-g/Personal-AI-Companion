import { useEffect, useRef, useState, type ChangeEvent } from "react";
import { IconClose, IconRefresh } from "./Icons";
import type {
  AgentConfigResponse,
  AgentToolsResponse,
  AppSection,
  EmotionUpdateData,
  ExpressionControlMode,
  ExpressionStateSnapshot,
  HudDisplayMode,
  SettingsGroup,
  UIDisplaySettings,
  VoiceConnectionState,
  VoiceStatusResponse,
  VoiceVadStatus,
} from "../types/assistant";

interface SettingsModalProps {
  open: boolean;
  onClose: () => void;
  config: AgentConfigResponse | null;
  toolsOverview: AgentToolsResponse | null;
  voiceStatus: VoiceStatusResponse | null;
  backendOnline: boolean;
  backendUrl: string;
  onChangeBackendUrl: (url: string) => void;
  onRefreshSystem: () => void;
  selectedProvider: string;
  onSelectProvider: (provider: string) => void;
  models: string[];
  selectedModel: string;
  onSelectModel: (url: string, label: string) => void;
  onUploadCustomVrm: (file: File) => void;
  expressionSnapshot: ExpressionStateSnapshot;
  onChangeExpressionMode: (mode: ExpressionControlMode) => void;
  onToggleAutoBlink: (enabled: boolean) => void;
  onToggleLookAt: (enabled: boolean) => void;
  activeSessionId: string;
  emotionState: EmotionUpdateData;
  activeAnimation: string;
  affectionOverride: string;
  onChangeAffectionOverride: (value: string) => void;
  voiceConnState: VoiceConnectionState;
  micActive: boolean;
  ttsEnabled: boolean;
  bargeInEnabled: boolean;
  vadStatus: VoiceVadStatus;
  mouthLevel: number;
  onToggleMic: () => void;
  onToggleVoiceConnection: () => void;
  onToggleTts: () => void;
  onToggleBargeIn: () => void;
  uiSettings: UIDisplaySettings;
  onUpdateUiSettings: (patch: Partial<UIDisplaySettings>) => void;
  onResetUiSettings: () => void;
  diagnosticsOpen: boolean;
  onToggleDiagnostics: () => void;
  onNavigateSection: (section: AppSection) => void;
}

const SETTINGS_GROUPS: Array<{ id: SettingsGroup; label: string }> = [
  { id: "general", label: "General" },
  { id: "ai", label: "AI & Models" },
  { id: "voice", label: "Voice & Audio" },
  { id: "memory", label: "Memory & Relationship" },
  { id: "avatar", label: "Avatar & Animation" },
  { id: "integrations", label: "Integrations" },
  { id: "developer", label: "Advanced / Developer" },
];

export function SettingsModal(props: SettingsModalProps) {
  const {
    open,
    onClose,
    config,
    toolsOverview,
    voiceStatus,
    backendOnline,
    backendUrl,
    onChangeBackendUrl,
    onRefreshSystem,
    selectedProvider,
    onSelectProvider,
    models,
    selectedModel,
    onSelectModel,
    onUploadCustomVrm,
    expressionSnapshot,
    onChangeExpressionMode,
    onToggleAutoBlink,
    onToggleLookAt,
    activeSessionId,
    emotionState,
    activeAnimation,
    affectionOverride,
    onChangeAffectionOverride,
    voiceConnState,
    micActive,
    ttsEnabled,
    bargeInEnabled,
    vadStatus,
    mouthLevel,
    onToggleMic,
    onToggleVoiceConnection,
    onToggleTts,
    onToggleBargeIn,
    uiSettings,
    onUpdateUiSettings,
    onResetUiSettings,
    diagnosticsOpen,
    onToggleDiagnostics,
    onNavigateSection,
  } = props;

  const [activeGroup, setActiveGroup] = useState<SettingsGroup>("general");
  const [mobileExpandedGroup, setMobileExpandedGroup] =
    useState<SettingsGroup | null>("general");
  const [urlDraft, setUrlDraft] = useState(backendUrl);
  const [audioInputs, setAudioInputs] = useState<MediaDeviceInfo[]>([]);
  const [audioOutputs, setAudioOutputs] = useState<MediaDeviceInfo[]>([]);
  const [selectedInputId, setSelectedInputId] = useState("");
  const [selectedOutputId, setSelectedOutputId] = useState("");
  const vrmFileRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    setUrlDraft(backendUrl);
  }, [backendUrl]);

  useEffect(() => {
    if (!open) return;
    const handleKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", handleKey);
    return () => window.removeEventListener("keydown", handleKey);
  }, [onClose, open]);

  useEffect(() => {
    if (!open || activeGroup !== "voice") return;
    if (typeof navigator === "undefined" || !navigator.mediaDevices?.enumerateDevices) {
      return;
    }
    void navigator.mediaDevices
      .enumerateDevices()
      .then((devices) => {
        setAudioInputs(devices.filter((d) => d.kind === "audioinput"));
        setAudioOutputs(devices.filter((d) => d.kind === "audiooutput"));
      })
      .catch(() => {
        // Device enumeration optional in restricted WebViews
      });
  }, [activeGroup, open]);

  if (!open) return null;

  const providers = config?.providers ?? [];

  const handleVrmChange = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (file) {
      onUploadCustomVrm(file);
    }
    event.target.value = "";
  };

  const renderGroupContent = (groupId: SettingsGroup) => {
    switch (groupId) {
      case "general":
        return (
          <div className="settings-stack">
            <div className="settings-row">
              <div className="settings-row-info">
                <strong>Ngôn ngữ giao diện</strong>
                <span className="muted-text">
                  Ưu tiên hiển thị ngôn ngữ điều khiển.
                </span>
              </div>
              <select
                className="select"
                value={uiSettings.language ?? "vi"}
                onChange={(e) =>
                  onUpdateUiSettings({
                    language: e.target.value as "vi" | "en",
                  })
                }
              >
                <option value="vi">Tiếng Việt</option>
                <option value="en">English</option>
              </select>
            </div>

            <div className="settings-row">
              <div className="settings-row-info">
                <strong>Theme</strong>
                <span className="muted-text">Minimal Dark Navy AI Companion UI</span>
              </div>
              <span className="tag-badge">Dark Minimal</span>
            </div>

            <div className="settings-row">
              <div className="settings-row-info">
                <strong>Thanh Phiên trò chuyện ở đầu Chat</strong>
                <span className="muted-text">
                  Cho phép chuyển nhanh hoặc tạo phiên trò chuyện mới.
                </span>
              </div>
              <button
                type="button"
                className={`btn ${uiSettings.showChatMetaToolbar ? "active" : ""}`}
                onClick={() =>
                  onUpdateUiSettings({
                    showChatMetaToolbar: !uiSettings.showChatMetaToolbar,
                  })
                }
              >
                {uiSettings.showChatMetaToolbar ? "Đang hiện" : "Đang ẩn"}
              </button>
            </div>

            <div className="settings-row">
              <div className="settings-row-info">
                <strong>Thanh điều khiển nhanh dưới Avatar</strong>
                <span className="muted-text">Góc máy, Idle và đổi nhanh model.</span>
              </div>
              <button
                type="button"
                className={`btn ${uiSettings.showStageToolbar ? "active" : ""}`}
                onClick={() =>
                  onUpdateUiSettings({
                    showStageToolbar: !uiSettings.showStageToolbar,
                  })
                }
              >
                {uiSettings.showStageToolbar ? "Đang hiện" : "Đang ẩn"}
              </button>
            </div>

            <div className="settings-row">
              <div className="settings-row-info">
                <strong>Khôi phục cài đặt giao diện</strong>
                <span className="muted-text">Đưa bố cục và HUD về cấu hình tối giản mặc định.</span>
              </div>
              <button type="button" className="btn" onClick={onResetUiSettings}>
                Đặt lại mặc định
              </button>
            </div>
          </div>
        );

      case "ai":
        return (
          <div className="settings-stack">
            <div className="settings-row">
              <div className="settings-row-info">
                <strong>AI Provider đang dùng</strong>
                <span className="muted-text">
                  Chọn nhà cung cấp LLM cho các lượt trò chuyện tiếp theo.
                </span>
              </div>
              <select
                className="select"
                value={selectedProvider}
                onChange={(e) => onSelectProvider(e.target.value)}
              >
                {providers.length === 0 ? (
                  <>
                    <option value="gemini">gemini</option>
                    <option value="ollama">ollama</option>
                  </>
                ) : (
                  providers.map((opt) => (
                    <option key={opt.id} value={opt.id}>
                      {opt.id} ({opt.model})
                    </option>
                  ))
                )}
              </select>
            </div>

            <div className="settings-subcard">
              <span className="section-title">Models cấu hình từ Backend</span>
              {providers.length === 0 ? (
                <div className="muted-text">Chưa tải được danh sách providers.</div>
              ) : (
                <div className="item-stack">
                  {providers.map((prov) => (
                    <div key={prov.id} className="list-item">
                      <div className="list-item-main">
                        <strong>{prov.id}</strong>
                        <span className="muted-text">Model: {prov.model}</span>
                      </div>
                      <span className="status-pill">
                        <span
                          className={`status-dot ${prov.configured ? "online" : "offline"
                            }`}
                        />
                        {prov.configured ? "Configured" : "Not configured"}
                      </span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        );

      case "voice":
        return (
          <div className="settings-stack">
            <div className="settings-row">
              <div className="settings-row-info">
                <strong>Kết nối WebRTC Voice</strong>
                <span className="muted-text">
                  {voiceStatus
                    ? `STT: ${voiceStatus.stt_provider} (${voiceStatus.stt_model}) · TTS: ${voiceStatus.tts_provider}`
                    : "Voice realtime pipeline"}
                </span>
              </div>
              <button
                type="button"
                className={`btn ${voiceConnState === "connected" ? "active" : "primary"}`}
                onClick={onToggleVoiceConnection}
                disabled={voiceConnState === "connecting"}
              >
                {voiceConnState === "connecting"
                  ? "Đang kết nối..."
                  : voiceConnState === "connected"
                    ? "Ngắt kết nối"
                    : "Kết nối Voice"}
              </button>
            </div>

            <div className="settings-row">
              <div className="settings-row-info">
                <strong>Microphone</strong>
                <span className="muted-text">Thu âm kèm chống vọng AEC và Silero VAD.</span>
              </div>
              <button
                type="button"
                className={`btn ${micActive ? "active" : ""}`}
                onClick={onToggleMic}
              >
                {micActive ? "Đang bật" : "Đang tắt"}
              </button>
            </div>

            <div className="settings-row">
              <div className="settings-row-info">
                <strong>Phát giọng nói</strong>
                <span className="muted-text">Đọc phản hồi tự động bằng âm thanh.</span>
              </div>
              <button
                type="button"
                className={`btn ${ttsEnabled ? "active" : ""}`}
                onClick={onToggleTts}
              >
                {ttsEnabled ? "Bật" : "Tắt"}
              </button>
            </div>

            <div className="settings-row">
              <div className="settings-row-info">
                <strong>Ngắt lời tự nhiên (Barge-in)</strong>
                <span className="muted-text">Tự dừng TTS khi người dùng cất tiếng nói.</span>
              </div>
              <button
                type="button"
                className={`btn ${bargeInEnabled ? "active" : ""}`}
                onClick={onToggleBargeIn}
              >
                {bargeInEnabled ? "Bật" : "Tắt"}
              </button>
            </div>

            <div className="settings-row">
              <div className="settings-row-info">
                <strong>Nút mở rộng trên thanh Voice</strong>
                <span className="muted-text">Hiển thị Loa & Ngắt lời ngay trong Chat khi Voice kết nối.</span>
              </div>
              <button
                type="button"
                className={`btn ${uiSettings.showVoiceControlsBar ? "active" : ""}`}
                onClick={() =>
                  onUpdateUiSettings({
                    showVoiceControlsBar: !uiSettings.showVoiceControlsBar,
                  })
                }
              >
                {uiSettings.showVoiceControlsBar ? "Đang hiện" : "Tối giản"}
              </button>
            </div>

            {audioInputs.length > 0 && (
              <div className="settings-row">
                <div className="settings-row-info">
                  <strong>Thiết bị Microphone hệ thống</strong>
                </div>
                <select
                  className="select"
                  value={selectedInputId}
                  onChange={(e) => setSelectedInputId(e.target.value)}
                >
                  {audioInputs.map((d, idx) => (
                    <option key={d.deviceId || idx} value={d.deviceId}>
                      {d.label || `Microphone ${idx + 1}`}
                    </option>
                  ))}
                </select>
              </div>
            )}

            {audioOutputs.length > 0 && (
              <div className="settings-row">
                <div className="settings-row-info">
                  <strong>Thiết bị âm thanh đầu ra</strong>
                </div>
                <select
                  className="select"
                  value={selectedOutputId}
                  onChange={(e) => setSelectedOutputId(e.target.value)}
                >
                  {audioOutputs.map((d, idx) => (
                    <option key={d.deviceId || idx} value={d.deviceId}>
                      {d.label || `Speaker ${idx + 1}`}
                    </option>
                  ))}
                </select>
              </div>
            )}
          </div>
        );

      case "memory":
        return (
          <div className="settings-stack">
            <div className="settings-row">
              <div className="settings-row-info">
                <strong>Trạng thái thiện cảm hiện tại</strong>
                <span className="muted-text">
                  Tier: {emotionState.relationship_tier} · Điểm:{" "}
                  {emotionState.affection_points}/
                  {config?.affection_max ?? 100}
                </span>
              </div>
              <span className="tag-badge">
                +{emotionState.positive_streak ?? 0} / -
                {emotionState.negative_streak ?? 0}
              </span>
            </div>

            <div className="settings-row">
              <div className="settings-row-info">
                <strong>Override Affection Points (Test)</strong>
                <span className="muted-text">
                  Để trống để sử dụng giá trị lưu trữ từ PostgreSQL / Checkpointer.
                </span>
              </div>
              <input
                className="input compact-num-input"
                type="number"
                min={config?.affection_min ?? 0}
                max={config?.affection_max ?? 100}
                placeholder="Auto"
                value={affectionOverride}
                onChange={(e) => onChangeAffectionOverride(e.target.value)}
              />
            </div>

            <div className="settings-row">
              <div className="settings-row-info">
                <strong>Phạm vi điểm từ Backend</strong>
                <span className="muted-text">
                  Tối thiểu {config?.affection_min ?? 0} · Tối đa{" "}
                  {config?.affection_max ?? 100}
                </span>
              </div>
            </div>
          </div>
        );

      case "avatar":
        return (
          <div className="settings-stack">
            <div className="settings-row">
              <div className="settings-row-info">
                <strong>Avatar VRM hiện tại</strong>
                <span className="muted-text">Chọn từ thư viện hoặc nạp file .vrm riêng.</span>
              </div>
              <div className="stage-group">
                <select
                  className="select stage-model-select"
                  value={selectedModel}
                  onChange={(e) => {
                    const name = e.target.value;
                    onSelectModel(`/models/${encodeURIComponent(name)}`, name);
                  }}
                >
                  {models.map((m) => (
                    <option key={m} value={m}>
                      {m}
                    </option>
                  ))}
                </select>
                <input
                  ref={vrmFileRef}
                  type="file"
                  accept=".vrm"
                  hidden
                  onChange={handleVrmChange}
                />
                <button
                  type="button"
                  className="btn"
                  onClick={() => vrmFileRef.current?.click()}
                >
                  Nạp .vrm
                </button>
              </div>
            </div>

            <div className="settings-row">
              <div className="settings-row-info">
                <strong>Animation Idle mặc định</strong>
                <span className="muted-text">Cấu hình từ catalog phía Backend.</span>
              </div>
              <span className="tag-badge">
                {config?.default_idle || "NEU/Idle.fbx"}
              </span>
            </div>

            <div className="settings-row">
              <div className="settings-row-info">
                <strong>Đồng bộ biểu cảm khuôn mặt</strong>
                <span className="muted-text">Tự động đồng bộ với mood của AI hoặc khóa chỉnh tay.</span>
              </div>
              <div className="segmented-control">
                <button
                  type="button"
                  className={`seg-btn ${expressionSnapshot.mode === "auto" ? "active" : ""
                    }`}
                  onClick={() => onChangeExpressionMode("auto")}
                >
                  Tự động
                </button>
                <button
                  type="button"
                  className={`seg-btn ${expressionSnapshot.mode === "manual" ? "active" : ""
                    }`}
                  onClick={() => onChangeExpressionMode("manual")}
                >
                  Thủ công
                </button>
              </div>
            </div>

            <div className="settings-row">
              <div className="settings-row-info">
                <strong>Auto Blink & LookAt Camera</strong>
                <span className="muted-text">Chuyển động mắt tự nhiên cho VRM.</span>
              </div>
              <div className="stage-group">
                <button
                  type="button"
                  className={`btn ${expressionSnapshot.autoBlinkEnabled ? "active" : ""
                    }`}
                  onClick={() =>
                    onToggleAutoBlink(!expressionSnapshot.autoBlinkEnabled)
                  }
                >
                  Blink: {expressionSnapshot.autoBlinkEnabled ? "Bật" : "Tắt"}
                </button>
                <button
                  type="button"
                  className={`btn ${expressionSnapshot.lookAtEnabled ? "active" : ""
                    }`}
                  onClick={() => onToggleLookAt(!expressionSnapshot.lookAtEnabled)}
                >
                  LookAt: {expressionSnapshot.lookAtEnabled ? "Bật" : "Tắt"}
                </button>
              </div>
            </div>

            <div className="settings-row">
              <div className="settings-row-info">
                <strong>Mức hiển thị trạng thái trên Avatar</strong>
              </div>
              <div className="segmented-control">
                {(["minimal", "full", "hidden"] as HudDisplayMode[]).map((mode) => (
                  <button
                    key={mode}
                    type="button"
                    className={`seg-btn ${uiSettings.hudMode === mode ? "active" : ""
                      }`}
                    onClick={() => onUpdateUiSettings({ hudMode: mode })}
                  >
                    {mode === "minimal"
                      ? "Tối giản"
                      : mode === "full"
                        ? "Chi tiết"
                        : "Ẩn"}
                  </button>
                ))}
              </div>
            </div>
          </div>
        );

      case "integrations":
        return (
          <div className="settings-stack">
            <div className="settings-row">
              <div className="settings-row-info">
                <strong>Backend API Endpoint</strong>
                <span className="muted-text">
                  Để trống để dùng Vite proxy (/api -&gt; localhost:8000), hoặc đặt URL riêng khi đóng gói Tauri.
                </span>
              </div>
            </div>
            <div className="stage-group">
              <input
                className="input"
                style={{ flex: 1 }}
                placeholder="http://localhost:8000"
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
              <button
                type="button"
                className="btn btn-icon-label"
                onClick={onRefreshSystem}
              >
                <IconRefresh size={13} />
                <span>Kiểm tra</span>
              </button>
            </div>

            <div className="settings-row">
              <div className="settings-row-info">
                <strong>MCP Servers & Tools</strong>
                <span className="muted-text">
                  {toolsOverview?.servers.length ?? 0} server(s) ·{" "}
                  {toolsOverview?.tools.length ?? 0} tools
                </span>
              </div>
              <button
                type="button"
                className="btn"
                onClick={() => {
                  onNavigateSection("tools");
                  onClose();
                }}
              >
                Mở tab Tools
              </button>
            </div>
          </div>
        );

      case "developer":
        return (
          <div className="settings-stack">
            <div className="settings-row">
              <div className="settings-row-info">
                <strong>Backend Status & Thread</strong>
                <span className="muted-text">
                  {backendOnline ? "Connected" : "Offline"} · Session:{" "}
                  <code>{activeSessionId}</code>
                </span>
              </div>
              <button
                type="button"
                className="btn btn-icon-label"
                onClick={onRefreshSystem}
              >
                <IconRefresh size={13} />
                <span>Tải lại</span>
              </button>
            </div>

            <div className="settings-row">
              <div className="settings-row-info">
                <strong>Overlay Diagnostics trên sân khấu</strong>
                <span className="muted-text">Hiển thị nhanh thẻ thông số kỹ thuật trên góc Avatar.</span>
              </div>
              <button
                type="button"
                className={`btn ${diagnosticsOpen ? "active" : ""}`}
                onClick={onToggleDiagnostics}
              >
                {diagnosticsOpen ? "Đang bật" : "Đang tắt"}
              </button>
            </div>

            <div className="settings-subcard">
              <span className="section-title">Emotion & Attitude Telemetry</span>
              <div className="diag-grid">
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
                    {emotionState.attitude_target || "unclear"} (
                    {Math.round((emotionState.attitude_confidence ?? 0) * 100)}%)
                  </span>
                </div>
                <div className="hud-row">
                  <span className="hud-label">Intent / Response Style</span>
                  <span className="hud-value">
                    {emotionState.intent || "chat"} · {emotionState.response_style}
                  </span>
                </div>
                <div className="hud-row">
                  <span className="hud-label">Mood / Facial Expr</span>
                  <span className="hud-value">
                    {emotionState.assistant_mood} ·{" "}
                    {emotionState.facial_expression || emotionState.assistant_mood}
                  </span>
                </div>
                <div className="hud-row">
                  <span className="hud-label">Animation & Cooldown</span>
                  <span className="hud-value">
                    {activeAnimation || "Idle"} · cd:{" "}
                    {emotionState.animation_cooldown_remaining ?? 0}
                  </span>
                </div>
                <div className="hud-row">
                  <span className="hud-label">WebRTC Voice</span>
                  <span className="hud-value">
                    {voiceConnState} ({vadStatus}) · mouth{" "}
                    {Math.round(mouthLevel * 100)}%
                  </span>
                </div>
              </div>
            </div>
          </div>
        );
    }
  };

  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="Cài đặt"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="settings-modal">
        <div className="settings-modal-header">
          <div>
            <h2 className="settings-modal-title">Settings</h2>
            <p className="muted-text" style={{ margin: 0 }}>
              Quản lý AI Provider, Voice, Nhân vật, Thiện cảm và Chẩn đoán hệ thống
            </p>
          </div>
          <button
            type="button"
            className="btn-circle"
            onClick={onClose}
            aria-label="Đóng Settings"
          >
            <IconClose size={16} />
          </button>
        </div>

        {/* Desktop Layout: Sidebar + Detail Pane */}
        <div className="settings-desktop-body">
          <aside className="settings-sidebar" aria-label="Nhóm cài đặt">
            {SETTINGS_GROUPS.map((group) => (
              <button
                key={group.id}
                type="button"
                className={`settings-nav-item ${activeGroup === group.id ? "active" : ""
                  }`}
                onClick={() => setActiveGroup(group.id)}
              >
                {group.label}
              </button>
            ))}
          </aside>

          <div className="settings-content">
            <h3 className="settings-section-heading">
              {SETTINGS_GROUPS.find((g) => g.id === activeGroup)?.label}
            </h3>
            {renderGroupContent(activeGroup)}
          </div>
        </div>

        {/* Mobile / Compact Layout: Accordion List */}
        <div className="settings-mobile-body">
          {SETTINGS_GROUPS.map((group) => {
            const expanded = mobileExpandedGroup === group.id;
            return (
              <div key={group.id} className="accordion-item">
                <button
                  type="button"
                  className={`accordion-trigger ${expanded ? "active" : ""}`}
                  onClick={() => {
                    const next = expanded ? null : group.id;
                    setMobileExpandedGroup(next);
                    if (next) setActiveGroup(next);
                  }}
                  aria-expanded={expanded}
                >
                  <span>{group.label}</span>
                  <span className="muted-text">{expanded ? "−" : "+"}</span>
                </button>
                {expanded && (
                  <div className="accordion-content">
                    {renderGroupContent(group.id)}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
