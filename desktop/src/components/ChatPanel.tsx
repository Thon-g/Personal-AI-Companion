import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import {
  IconHistory,
  IconMic,
  IconMicOff,
  IconPhoneCall,
  IconPlus,
  IconSend,
  IconStop,
  IconVolume,
  IconVolumeOff,
} from "./Icons";
import { SessionListDrawer } from "./SessionListDrawer";
import type {
  ChatSessionSummary,
  UIMessage,
  VoiceConnectionState,
  VoiceVadStatus,
} from "../types/assistant";

interface ChatPanelProps {
  messages: UIMessage[];
  sessions: ChatSessionSummary[];
  activeSessionId: string;
  sessionsLoading: boolean;
  historyLoading: boolean;
  hasMoreHistory: boolean;
  historyTotalCount: number;
  draft: string;
  onChangeDraft: (value: string) => void;
  onSelectSession: (sessionId: string) => void;
  onCreateSession: () => void;
  onRenameSession: (sessionId: string, title: string) => Promise<void>;
  onDeleteSession: (sessionId: string) => Promise<void>;
  onLoadOlderMessages: () => void;
  onSendMessage: (content: string) => void;
  onStopStreaming: () => void;
  isStreaming: boolean;
  errorBanner: string | null;
  voiceConnState: VoiceConnectionState;
  micActive: boolean;
  ttsEnabled: boolean;
  bargeInEnabled: boolean;
  vadStatus: VoiceVadStatus;
  partialTranscript?: string;
  showChatMetaToolbar?: boolean;
  showVoiceControlsBar?: boolean;
  onToggleMic: () => void;
  onToggleVoiceConnection: () => void;
  onToggleTts: () => void;
  onToggleBargeIn: () => void;
}

const VAD_LABELS: Record<VoiceVadStatus, string> = {
  idle: "Sẵn sàng",
  listening: "Đang nghe",
  speaking: "Đang nói...",
  thinking: "Đang xử lý...",
  tts: "AI đang nói",
};

export function ChatPanel({
  messages,
  sessions,
  activeSessionId,
  sessionsLoading,
  historyLoading,
  hasMoreHistory,
  historyTotalCount,
  draft,
  onChangeDraft,
  onSelectSession,
  onCreateSession,
  onRenameSession,
  onDeleteSession,
  onLoadOlderMessages,
  onSendMessage,
  onStopStreaming,
  isStreaming,
  errorBanner,
  voiceConnState,
  micActive,
  ttsEnabled,
  bargeInEnabled,
  vadStatus,
  partialTranscript = "",
  showChatMetaToolbar = true,
  showVoiceControlsBar = true,
  onToggleMic,
  onToggleVoiceConnection,
  onToggleTts,
  onToggleBargeIn,
}: ChatPanelProps) {
  const [drawerOpen, setDrawerOpen] = useState(false);
  const bottomRef = useRef<HTMLDivElement | null>(null);
  const lastTailKeyRef = useRef("");

  useEffect(() => {
    const last = messages[messages.length - 1];
    const nextKey = last ? `${last.id}:${last.content.length}` : "";
    if (nextKey && nextKey !== lastTailKeyRef.current) {
      bottomRef.current?.scrollIntoView({ behavior: "smooth" });
    }
    lastTailKeyRef.current = nextKey;
  }, [messages]);

  const activeSummary = sessions.find((s) => s.session_id === activeSessionId);

  const handleSubmit = () => {
    const clean = draft.trim();
    if (!clean || (isStreaming && voiceConnState !== "connected")) return;
    onSendMessage(clean);
    onChangeDraft("");
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      handleSubmit();
    }
  };

  const showActiveVoiceStrip =
    voiceConnState === "connected" ||
    voiceConnState === "connecting" ||
    voiceConnState === "error";

  return (
    <div className="panel-body">
      {showChatMetaToolbar && (
        <div className="chat-header">
          <div className="chat-session-controls">
            <select
              className="select session-select"
              value={activeSessionId}
              onChange={(e) => onSelectSession(e.target.value)}
              disabled={isStreaming || sessionsLoading}
              title={activeSummary?.title ?? activeSessionId}
              aria-label="Chọn phiên trò chuyện"
            >
              {!activeSummary && (
                <option value={activeSessionId}>
                  {activeSessionId === "default"
                    ? "Phiên mặc định"
                    : `Phiên ${activeSessionId.slice(0, 8)}`}
                </option>
              )}
              {sessions.map((sess) => (
                <option key={sess.session_id} value={sess.session_id}>
                  {sess.title} ({sess.message_count})
                </option>
              ))}
            </select>

            <button
              type="button"
              className={`btn btn-icon-label ${drawerOpen ? "active" : ""}`}
              onClick={() => setDrawerOpen((prev) => !prev)}
              title="Quản lý danh sách phiên trò chuyện"
            >
              <IconHistory size={14} />
              <span>Phiên ({sessions.length})</span>
            </button>

            <button
              type="button"
              className="btn primary btn-icon-label"
              onClick={onCreateSession}
              disabled={isStreaming}
              title="Tạo cuộc trò chuyện mới"
            >
              <IconPlus size={14} />
              <span>Mới</span>
            </button>
          </div>
        </div>
      )}

      {showChatMetaToolbar && drawerOpen && (
        <SessionListDrawer
          sessions={sessions}
          activeSessionId={activeSessionId}
          loading={sessionsLoading}
          disabled={isStreaming}
          onSelectSession={(sid) => {
            onSelectSession(sid);
            setDrawerOpen(false);
          }}
          onCreateSession={() => {
            onCreateSession();
            setDrawerOpen(false);
          }}
          onRenameSession={onRenameSession}
          onDeleteSession={onDeleteSession}
          onClose={() => setDrawerOpen(false)}
        />
      )}

      <div className="chat-messages">
        {hasMoreHistory && (
          <div className="history-load-more-row">
            <button
              type="button"
              className="btn"
              onClick={onLoadOlderMessages}
              disabled={historyLoading}
            >
              {historyLoading
                ? "Đang tải..."
                : `Tải thêm tin nhắn cũ (${Math.max(
                  0,
                  historyTotalCount - messages.length
                )} còn lại)`}
            </button>
          </div>
        )}

        {historyLoading && messages.length === 0 && (
          <div className="chat-empty">Đang tải lịch sử hội thoại...</div>
        )}

        {!historyLoading && messages.length === 0 && (
          <div className="chat-empty">
            <div className="chat-empty-title">Bắt đầu trò chuyện với AI</div>
            <p className="chat-empty-desc">
              Nhắn tin hoặc bật Micro để giao tiếp giọng nói trực tiếp. Biểu cảm,
              chuyển động 3D và công cụ hỗ trợ sẽ tự động đồng bộ theo ngữ cảnh.
            </p>
          </div>
        )}

        {messages.map((msg) => (
          <div key={msg.id} className={`msg-row ${msg.role}`}>
            <div className="msg-meta">
              {msg.role === "user" ? "Bạn" : "AI"}
              {msg.source === "voice" ? " · Voice" : ""}
              {msg.streaming ? " · Đang trả lời..." : ""}
            </div>
            <div className="msg-bubble">
              {msg.content || (msg.streaming ? "..." : "")}
            </div>
            {(msg.toolsUsed?.length || msg.toolResults?.length) ? (
              <div className="tool-trace-list">
                {msg.toolsUsed?.map((tc, index) => (
                  <span key={`${msg.id}-tc-${index}`} className="tool-pill">
                    {tc.name}
                  </span>
                ))}
                {msg.toolResults?.map((tr, index) => (
                  <span
                    key={`${msg.id}-tr-${index}`}
                    className={`tool-pill ${tr.status === "error" ? "error" : ""}`}
                    title={tr.content}
                  >
                    {tr.name}: {tr.status}
                  </span>
                ))}
              </div>
            ) : null}
          </div>
        ))}

        {partialTranscript && (
          <div className="msg-row user">
            <div className="msg-meta">Bạn · Đang nhận dạng...</div>
            <div className="msg-bubble msg-bubble-pending">
              {partialTranscript}
            </div>
          </div>
        )}
        <div ref={bottomRef} />
      </div>

      {errorBanner && <div className="chat-error-banner">{errorBanner}</div>}

      <div className="chat-composer">
        {showActiveVoiceStrip && (
          <div className="voice-inline-strip">
            <span className="voice-inline-status">
              <span
                className={`status-dot ${voiceConnState === "connected" ? "online" : "offline"
                  }`}
              />
              {voiceConnState === "connected"
                ? VAD_LABELS[vadStatus]
                : voiceConnState === "connecting"
                  ? "Đang kết nối Voice..."
                  : "Lỗi kết nối Voice"}
            </span>
            {showVoiceControlsBar && (
              <div className="voice-inline-actions">
                <button
                  type="button"
                  className={`btn-xs ${ttsEnabled ? "active" : ""}`}
                  onClick={onToggleTts}
                  title="Bật/tắt âm thanh TTS"
                >
                  {ttsEnabled ? <IconVolume size={12} /> : <IconVolumeOff size={12} />}
                  <span>Loa</span>
                </button>
                <button
                  type="button"
                  className={`btn-xs ${bargeInEnabled ? "active" : ""}`}
                  onClick={onToggleBargeIn}
                  title="Cho phép ngắt lời khi đang nói"
                >
                  Ngắt lời: {bargeInEnabled ? "Bật" : "Tắt"}
                </button>
              </div>
            )}
          </div>
        )}

        <div className="chat-input-row">
          <div className="composer-voice-cluster">
            <button
              type="button"
              className={`btn-circle ${micActive ? "active-pulse" : ""}`}
              onClick={onToggleMic}
              title={micActive ? "Tắt Micro" : "Bật Micro nói chuyện"}
              aria-label={micActive ? "Tắt Micro" : "Bật Micro"}
            >
              {micActive ? <IconMic size={16} /> : <IconMicOff size={16} />}
            </button>
            <button
              type="button"
              className={`btn-circle ${voiceConnState === "connected" ? "active" : ""
                }`}
              onClick={onToggleVoiceConnection}
              disabled={voiceConnState === "connecting"}
              title={
                voiceConnState === "connected"
                  ? "Ngắt chế độ Voice thời gian thực"
                  : "Kết nối chế độ Voice thời gian thực"
              }
              aria-label="Chế độ Voice thời gian thực"
            >
              <IconPhoneCall size={15} />
            </button>
          </div>

          <textarea
            className="chat-textarea"
            rows={1}
            placeholder="Nhắn tin..."
            value={draft}
            onChange={(e) => onChangeDraft(e.target.value)}
            onKeyDown={handleKeyDown}
            disabled={isStreaming && voiceConnState !== "connected"}
          />

          {isStreaming || vadStatus === "tts" ? (
            <button
              type="button"
              className="btn danger composer-send-btn"
              onClick={onStopStreaming}
              title={vadStatus === "tts" ? "Dừng nói" : "Dừng phản hồi"}
              aria-label={vadStatus === "tts" ? "Dừng nói" : "Dừng phản hồi"}
            >
              <IconStop size={14} />
              <span className="hide-on-xs">Dừng</span>
            </button>
          ) : (
            <button
              type="button"
              className="btn primary composer-send-btn"
              onClick={handleSubmit}
              disabled={!draft.trim()}
              title="Gửi tin nhắn"
              aria-label="Gửi tin nhắn"
            >
              <IconSend size={14} />
              <span className="hide-on-xs">Gửi</span>
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
