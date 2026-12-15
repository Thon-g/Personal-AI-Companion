import type { ReactNode } from "react";
import {
  IconActivity,
  IconCharacter,
  IconChat,
  IconCollapse,
  IconExpand,
  IconKnowledge,
  IconSettings,
  IconTools,
} from "./Icons";
import type {
  AppSection,
  EmotionUpdateData,
} from "../types/assistant";

interface TopBarProps {
  activeSection: AppSection;
  onSelectSection: (section: AppSection) => void;
  backendOnline: boolean;
  focusMode: boolean;
  onToggleFocusMode: () => void;
  diagnosticsOpen: boolean;
  onToggleDiagnostics: () => void;
  settingsOpen: boolean;
  onOpenSettings: () => void;
  emotionState: EmotionUpdateData;
}

const NAV_ITEMS: Array<{
  id: AppSection;
  label: string;
  renderIcon: () => ReactNode;
}> = [
    { id: "chat", label: "Chat", renderIcon: () => <IconChat size={15} /> },
    {
      id: "character",
      label: "Character",
      renderIcon: () => <IconCharacter size={15} />,
    },
    {
      id: "knowledge",
      label: "Knowledge",
      renderIcon: () => <IconKnowledge size={15} />,
    },
    { id: "tools", label: "Tools", renderIcon: () => <IconTools size={15} /> },
  ];

export function TopBar({
  activeSection,
  onSelectSection,
  backendOnline,
  focusMode,
  onToggleFocusMode,
  diagnosticsOpen,
  onToggleDiagnostics,
  settingsOpen,
  onOpenSettings,
  emotionState,
}: TopBarProps) {
  return (
    <header className="topbar">
      <div className="topbar-left">
        {/* <div className="brand-block">
          <span className="brand-title">Sora</span>
        </div> */}

        <span
          className="status-pill"
          title={backendOnline ? "Backend đang kết nối" : "Mất kết nối Backend"}
        >
          <span className={`status-dot ${backendOnline ? "online" : "offline"}`} />
          <span className="status-label-text">
            {backendOnline ? "Online" : "Offline"}
          </span>
        </span>
      </div>

      <nav className="nav-tabs" aria-label="Điều hướng chính">
        {NAV_ITEMS.map((item) => {
          const isActive = !focusMode && activeSection === item.id;
          return (
            <button
              key={item.id}
              type="button"
              className={`nav-tab ${isActive ? "active" : ""}`}
              onClick={() => onSelectSection(item.id)}
            >
              {item.renderIcon()}
              <span>{item.label}</span>
            </button>
          );
        })}
      </nav>

      <div className="topbar-right">
        <button
          type="button"
          className={`icon-pill-btn ${diagnosticsOpen ? "active" : ""}`}
          onClick={onToggleDiagnostics}
          title="Mở bảng chẩn đoán trạng thái Sora"
        >
          <IconActivity size={14} />
          <span className="hide-on-sm">
            {emotionState.assistant_mood} · {emotionState.affection_points}
          </span>
        </button>

        <button
          type="button"
          className={`btn btn-icon-label ${focusMode ? "active" : ""}`}
          onClick={onToggleFocusMode}
          title={focusMode ? "Thoát chế độ Focus 3D" : "Phóng to Avatar 3D"}
        >
          {focusMode ? <IconCollapse size={14} /> : <IconExpand size={14} />}
          <span className="hide-on-xs">{focusMode ? "Thoát 3D" : "Focus 3D"}</span>
        </button>

        <button
          type="button"
          className={`btn btn-icon-label ${settingsOpen ? "active" : ""}`}
          onClick={onOpenSettings}
          title="Cài đặt hệ thống"
          aria-label="Mở Cài đặt"
        >
          <IconSettings size={15} />
          <span className="hide-on-sm">Settings</span>
        </button>
      </div>
    </header>
  );
}
