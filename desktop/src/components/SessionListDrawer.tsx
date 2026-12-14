import { useState } from "react";
import type { ChatSessionSummary } from "../types/assistant";

interface SessionListDrawerProps {
  sessions: ChatSessionSummary[];
  activeSessionId: string;
  loading: boolean;
  disabled: boolean;
  onSelectSession: (sessionId: string) => void;
  onCreateSession: () => void;
  onRenameSession: (sessionId: string, title: string) => Promise<void>;
  onDeleteSession: (sessionId: string) => Promise<void>;
  onClose: () => void;
}

function formatUpdatedAt(isoString: string): string {
  if (!isoString) return "";
  const date = new Date(isoString);
  if (Number.isNaN(date.getTime())) return "";
  return date.toLocaleString("vi-VN", {
    day: "2-digit",
    month: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function SessionListDrawer({
  sessions,
  activeSessionId,
  loading,
  disabled,
  onSelectSession,
  onCreateSession,
  onRenameSession,
  onDeleteSession,
  onClose,
}: SessionListDrawerProps) {
  const [editingId, setEditingId] = useState<string | null>(null);
  const [titleDraft, setTitleDraft] = useState("");
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [busyId, setBusyId] = useState<string | null>(null);

  const handleStartRename = (session: ChatSessionSummary) => {
    setConfirmDeleteId(null);
    setEditingId(session.session_id);
    setTitleDraft(session.title);
  };

  const handleSaveRename = async (sessionId: string) => {
    const clean = titleDraft.trim();
    if (!clean) return;
    setBusyId(sessionId);
    try {
      await onRenameSession(sessionId, clean);
      setEditingId(null);
    } finally {
      setBusyId(null);
    }
  };

  const handleConfirmDelete = async (sessionId: string) => {
    setBusyId(sessionId);
    try {
      await onDeleteSession(sessionId);
      setConfirmDeleteId(null);
    } finally {
      setBusyId(null);
    }
  };

  return (
    <div className="session-drawer">
      <div className="session-drawer-header">
        <span className="section-title">
          Danh sách phiên trò chuyện ({sessions.length})
        </span>
        <div className="stage-group">
          <button
            type="button"
            className="btn primary"
            onClick={onCreateSession}
            disabled={disabled}
          >
            + Chat mới
          </button>
          <button type="button" className="btn" onClick={onClose}>
            Đóng
          </button>
        </div>
      </div>

      <div className="session-list">
        {loading && sessions.length === 0 ? (
          <div className="muted-text">Đang tải danh sách phiên...</div>
        ) : sessions.length === 0 ? (
          <div className="muted-text">
            Chưa có phiên nào được lưu. Nhấn &quot;+ Chat mới&quot; hoặc gửi tin nhắn đầu tiên.
          </div>
        ) : (
          sessions.map((session) => {
            const isActive = session.session_id === activeSessionId;
            const isEditing = editingId === session.session_id;
            const isConfirmingDelete = confirmDeleteId === session.session_id;
            const isBusy = busyId === session.session_id;

            return (
              <div
                key={session.session_id}
                className={`session-item ${isActive ? "active" : ""}`}
              >
                {isEditing ? (
                  <div className="session-edit-row">
                    <input
                      className="input session-rename-input"
                      value={titleDraft}
                      onChange={(e) => setTitleDraft(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter") {
                          void handleSaveRename(session.session_id);
                        } else if (e.key === "Escape") {
                          setEditingId(null);
                        }
                      }}
                      autoFocus
                      disabled={isBusy}
                    />
                    <button
                      type="button"
                      className="btn primary"
                      onClick={() => void handleSaveRename(session.session_id)}
                      disabled={isBusy || !titleDraft.trim()}
                    >
                      Lưu
                    </button>
                    <button
                      type="button"
                      className="btn"
                      onClick={() => setEditingId(null)}
                      disabled={isBusy}
                    >
                      Hủy
                    </button>
                  </div>
                ) : (
                  <>
                    <button
                      type="button"
                      className="session-item-main"
                      onClick={() => onSelectSession(session.session_id)}
                      disabled={disabled || isBusy}
                    >
                      <span className="session-item-title" title={session.title}>
                        {session.title}
                      </span>
                      <span className="session-item-meta">
                        {session.message_count} tin | {session.last_mood} |{" "}
                        {session.affection_points}đ
                        {session.updated_at
                          ? ` | ${formatUpdatedAt(session.updated_at)}`
                          : ""}
                      </span>
                    </button>

                    <div className="session-item-actions">
                      <button
                        type="button"
                        className="btn"
                        onClick={() => handleStartRename(session)}
                        disabled={disabled || isBusy}
                      >
                        Đổi tên
                      </button>
                      {isConfirmingDelete ? (
                        <>
                          <button
                            type="button"
                            className="btn danger"
                            onClick={() => void handleConfirmDelete(session.session_id)}
                            disabled={disabled || isBusy}
                          >
                            Xác nhận
                          </button>
                          <button
                            type="button"
                            className="btn"
                            onClick={() => setConfirmDeleteId(null)}
                            disabled={isBusy}
                          >
                            Thôi
                          </button>
                        </>
                      ) : (
                        <button
                          type="button"
                          className="btn danger"
                          onClick={() => setConfirmDeleteId(session.session_id)}
                          disabled={disabled || isBusy}
                        >
                          Xóa
                        </button>
                      )}
                    </div>
                  </>
                )}
              </div>
            );
          })
        )}
      </div>
    </div>
  );
}
