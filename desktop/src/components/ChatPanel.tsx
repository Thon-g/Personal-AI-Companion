import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import { SessionListDrawer } from "./SessionListDrawer";
import type {
  ChatSessionSummary,
  ProviderOption,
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
  onSelectSession: (sessionId: string) => void;
  onCreateSession: () => void;
  onRenameSession: (sessionId: string, title: string) => Promise<void>;
  onDeleteSession: (sessionId: string) => Promise<void>;
  onLoadOlderMessages: () => void;
  onSendMessage: (content: string) => void;
  onStopStreaming: () => void;
  isStreaming: boolean;
  providers: ProviderOption[];
  selectedProvider: string;
  onSelectProvider: (provider: string) => void;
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
  tts: "Sora đang nói",
};

export function ChatPanel({
  messages,
  sessions,
  activeSessionId,
  sessionsLoading,
  historyLoading,
  hasMoreHistory,
  historyTotalCount,
  onSelectSession,
  onCreateSession,
  onRenameSession,
  onDeleteSession,
  onLoadOlderMessages,
  onSendMessage,
  onStopStreaming,
  isStreaming,
  providers,
  selectedProvider,
  onSelectProvider,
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
  const [draft, setDraft] = useState("");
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
    if (!clean || isStreaming) return;
    onSendMessage(clean);
    setDraft("");
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      handleSubmit();
    }
  };

  return (
    <div className="panel-body">
      {showChatMetaToolbar && (
        <div className="chat-toolbar">
          <div className="stage-group session-toolbar-group">
            <select
              className="select session-select"
              value={activeSessionId}
              onChange={(e) => onSelectSession(e.target.value)}
              disabled={isStreaming || sessionsLoading}
              title={activeSummary?.title ?? activeSessionId}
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
              className="btn primary"
              onClick={onCreateSession}
              disabled={isStreaming}
            >
              + Chat mới
            </button>
            <button
              type="button"
              className={`btn ${drawerOpen ? "active" : ""}`}
              onClick={() => setDrawerOpen((prev) => !prev)}
            >
              Phiên ({sessions.length})
            </button>
          </div>

          <div className="stage-group">
            <span className="muted-text">Provider:</span>
            <select
              className="select"
              value={selectedProvider}
              onChange={(e) => onSelectProvider(e.target.value)}
              disabled={isStreaming}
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

      <div className="voice-bar">
        <div className="stage-group">
          <button
            type="button"
            className={`btn ${micActive ? "active" : ""}`}
            onClick={onToggleMic}
            title="Bật/tắt Micro WebRTC kèm chống vọng AEC và Silero VAD"
          >
            {micActive ? "Tắt Mic" : "Bật Mic"}
          </button>
          {showVoiceControlsBar && (
            <>
              <button
                type="button"
                className={`btn ${voiceConnState === "connected" ? "active" : ""}`}
                onClick={onToggleVoiceConnection}
                disabled={voiceConnState === "connecting"}
              >
                {voiceConnState === "connecting"
                  ? "Đang kết nối..."
                  : voiceConnState === "connected"
                  ? "Ngắt Voice"
                  : "Kết nối Voice"}
              </button>
              <button
                type="button"
                className={`btn ${ttsEnabled ? "active" : ""}`}
                onClick={onToggleTts}
              >
                Loa TTS: {ttsEnabled ? "Bật" : "Tắt"}
              </button>
              <button
                type="button"
                className={`btn ${bargeInEnabled ? "active" : ""}`}
                onClick={onToggleBargeIn}
              >
                Ngắt lời: {bargeInEnabled ? "Bật" : "Tắt"}
              </button>
            </>
          )}
        </div>
        <span className="status-pill">
          <span
            className={`status-dot ${
              voiceConnState === "connected" ? "online" : "offline"
            }`}
          />
          {voiceConnState === "connected"
            ? VAD_LABELS[vadStatus]
            : "Voice Offline"}
        </span>
      </div>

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
                : `Tải thêm tin nhắn cũ (còn ${Math.max(
                    0,
                    historyTotalCount - messages.length
                  )} tin)`}
            </button>
          </div>
        )}

        {historyLoading && messages.length === 0 && (
          <div className="chat-empty">Đang tải lịch sử hội thoại...</div>
        )}

        {!historyLoading && messages.length === 0 && (
          <div className="chat-empty">
            Bắt đầu trò chuyện với Sora bằng tiếng Việt hoặc tiếng Anh. Cảm xúc,
            biểu cảm khuôn mặt, animation 3D và MCP tools sẽ phản ứng trực tiếp theo từng lượt chat.
          </div>
        )}

        {messages.map((msg) => (
          <div key={msg.id} className={`msg-row ${msg.role}`}>
            <div className="msg-meta">
              {msg.role === "user" ? "Bạn" : "Sora"}
              {msg.source === "voice" ? " (Voice)" : ""}
              {msg.streaming ? " (đang trả lời...)" : ""}
            </div>
            <div className="msg-bubble">
              {msg.content || (msg.streaming ? "..." : "")}
            </div>
            {(msg.toolsUsed?.length || msg.toolResults?.length) ? (
              <div className="tool-trace-list">
                {msg.toolsUsed?.map((tc, index) => (
                  <span key={`${msg.id}-tc-${index}`} className="tool-pill">
                    tool: {tc.name}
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
            <div className="msg-meta">Bạn (đang nhận dạng...)</div>
            <div className="msg-bubble" style={{ opacity: 0.78 }}>
              {partialTranscript}
            </div>
          </div>
        )}
        <div ref={bottomRef} />
      </div>

      {errorBanner && (
        <div
          style={{
            padding: "8px 16px",
            background: "rgba(248, 113, 113, 0.12)",
            color: "#fca5a5",
            fontSize: 12,
            borderTop: "1px solid rgba(248, 113, 113, 0.3)",
          }}
        >
          {errorBanner}
        </div>
      )}

      <div className="chat-composer">
        <div className="chat-input-row">
          <textarea
            className="chat-textarea"
            placeholder="Nhập tin nhắn cho Sora... (Enter để gửi, Shift+Enter xuống dòng)"
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={handleKeyDown}
            disabled={isStreaming && voiceConnState !== "connected"}
          />
          {isStreaming || vadStatus === "tts" ? (
            <button type="button" className="btn danger" onClick={onStopStreaming}>
              {vadStatus === "tts" ? "Dừng nói" : "Dừng"}
            </button>
          ) : (
            <button
              type="button"
              className="btn primary"
              onClick={handleSubmit}
              disabled={!draft.trim()}
            >
              Gửi
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
