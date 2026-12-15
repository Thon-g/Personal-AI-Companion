import type {
  AgentConfigResponse,
  AgentToolsResponse,
  ChatMessagePayload,
  ChatSessionStatus,
  ChatSessionSummary,
  EmotionUpdateData,
  KnowledgeDocument,
  KnowledgeSearchResult,
  PaginatedChatMessages,
  ToolCallItem,
  ToolResultData,
  VoiceStatusResponse,
} from "../types/assistant";

export interface StreamAgentHandlers {
  onEmotionUpdate?: (data: EmotionUpdateData) => void;
  onPlayAnimation?: (animation: string) => void;
  onToolCall?: (tools: ToolCallItem[]) => void;
  onToolResult?: (result: ToolResultData) => void;
  onTextChunk?: (chunk: string) => void;
  onDone?: (data: {
    thread_id: string;
    content: string;
    assistant_mood: string;
    affection_points: number;
    relationship_tier: string;
    tools_used?: string[];
  }) => void;
  onError?: (message: string) => void;
}

export class BackendClient {
  private baseUrl: string;

  constructor(baseUrl = "") {
    this.baseUrl = baseUrl.replace(/\/+$/, "");
  }

  setBaseUrl(baseUrl: string): void {
    this.baseUrl = baseUrl.replace(/\/+$/, "");
  }

  getBaseUrl(): string {
    return this.baseUrl;
  }

  private apiUrl(path: string): string {
    return `${this.baseUrl}${path}`;
  }

  resolveApiUrl(path: string): string {
    return this.apiUrl(path);
  }

  resolveBackendAnimationUrl(assetPath: string): string {
    const clean = assetPath.replace(/^\/+/, "");
    return this.apiUrl(`/api/agent/animations/file/${encodeURI(clean)}`);
  }

  async checkHealth(): Promise<boolean> {
    try {
      const response = await fetch(this.apiUrl("/health"));
      return response.ok;
    } catch {
      return false;
    }
  }

  async getConfig(): Promise<AgentConfigResponse> {
    const response = await fetch(this.apiUrl("/api/agent/config"));
    if (!response.ok) {
      throw new Error(`Failed to fetch config (${response.status})`);
    }
    return (await response.json()) as AgentConfigResponse;
  }

  async getTools(): Promise<AgentToolsResponse> {
    const response = await fetch(this.apiUrl("/api/agent/tools"));
    if (!response.ok) {
      throw new Error(`Failed to fetch tools (${response.status})`);
    }
    return (await response.json()) as AgentToolsResponse;
  }

  async getVoiceStatus(): Promise<VoiceStatusResponse> {
    const response = await fetch(this.apiUrl("/api/voice/status"));
    if (!response.ok) {
      throw new Error(`Failed to fetch voice status (${response.status})`);
    }
    return (await response.json()) as VoiceStatusResponse;
  }

  async resetThread(threadId: string): Promise<void> {
    const response = await fetch(
      this.apiUrl(`/api/agent/threads/${encodeURIComponent(threadId)}`),
      { method: "DELETE" }
    );
    if (!response.ok) {
      throw new Error(`Failed to reset thread (${response.status})`);
    }
  }

  async listChatSessions(
    status?: ChatSessionStatus,
    limit = 50,
    offset = 0
  ): Promise<ChatSessionSummary[]> {
    const params = new URLSearchParams({
      limit: String(limit),
      offset: String(offset),
    });
    if (status) {
      params.set("status", status);
    }
    const response = await fetch(
      this.apiUrl(`/api/chat/sessions?${params.toString()}`)
    );
    if (!response.ok) {
      throw new Error(`Failed to list chat sessions (${response.status})`);
    }
    return (await response.json()) as ChatSessionSummary[];
  }

  async createChatSession(title?: string): Promise<ChatSessionSummary> {
    const bodyPayload: Record<string, unknown> = {};
    if (title && title.trim()) {
      bodyPayload.title = title.trim();
    }
    const response = await fetch(this.apiUrl("/api/chat/sessions"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(bodyPayload),
    });
    if (!response.ok) {
      const detail = await response.text().catch(() => "");
      throw new Error(detail || `Failed to create chat session (${response.status})`);
    }
    return (await response.json()) as ChatSessionSummary;
  }

  async updateChatSession(
    sessionId: string,
    patch: { title?: string; status?: ChatSessionStatus }
  ): Promise<ChatSessionSummary> {
    const response = await fetch(
      this.apiUrl(`/api/chat/sessions/${encodeURIComponent(sessionId)}`),
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(patch),
      }
    );
    if (!response.ok) {
      const detail = await response.text().catch(() => "");
      throw new Error(detail || `Failed to update chat session (${response.status})`);
    }
    return (await response.json()) as ChatSessionSummary;
  }

  async getChatSessionMessages(
    sessionId: string,
    page = 1,
    limit = 30
  ): Promise<PaginatedChatMessages> {
    const params = new URLSearchParams({
      page: String(page),
      limit: String(limit),
    });
    const response = await fetch(
      this.apiUrl(
        `/api/chat/sessions/${encodeURIComponent(sessionId)}/messages?${params.toString()}`
      )
    );
    if (!response.ok) {
      const detail = await response.text().catch(() => "");
      throw new Error(detail || `Failed to load session history (${response.status})`);
    }
    return (await response.json()) as PaginatedChatMessages;
  }

  async deleteChatSession(sessionId: string): Promise<void> {
    const response = await fetch(
      this.apiUrl(`/api/chat/sessions/${encodeURIComponent(sessionId)}`),
      { method: "DELETE" }
    );
    if (!response.ok) {
      const detail = await response.text().catch(() => "");
      throw new Error(detail || `Failed to delete chat session (${response.status})`);
    }
  }

  async streamAgentChat(
    params: {
      messages: ChatMessagePayload[];
      threadId: string;
      affectionPoints?: number;
      provider?: string;
    },
    handlers: StreamAgentHandlers,
    signal?: AbortSignal
  ): Promise<void> {
    const bodyPayload: Record<string, unknown> = {
      messages: params.messages,
      thread_id: params.threadId,
    };
    if (typeof params.affectionPoints === "number") {
      bodyPayload.affection_points = params.affectionPoints;
    }
    if (params.provider) {
      bodyPayload.provider = params.provider;
    }

    const response = await fetch(this.apiUrl("/api/agent/stream"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(bodyPayload),
      signal,
    });

    if (!response.ok || !response.body) {
      const detail = await response.text().catch(() => "");
      throw new Error(detail || `Stream request failed (${response.status})`);
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    const dispatchBlock = (rawBlock: string) => {
      const lines = rawBlock.split("\n");
      let eventName = "message";
      const dataLines: string[] = [];

      for (const line of lines) {
        if (line.startsWith("event:")) {
          eventName = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataLines.push(line.slice(5).trimStart());
        }
      }
      if (dataLines.length === 0) return;

      const rawData = dataLines.join("\n");
      let parsed: Record<string, unknown>;
      try {
        parsed = JSON.parse(rawData) as Record<string, unknown>;
      } catch {
        return;
      }

      switch (eventName) {
        case "emotion_update":
          handlers.onEmotionUpdate?.(parsed as unknown as EmotionUpdateData);
          break;
        case "play_animation":
          if (typeof parsed.animation === "string") {
            handlers.onPlayAnimation?.(parsed.animation);
          }
          break;
        case "tool_call":
          if (Array.isArray(parsed.tools)) {
            handlers.onToolCall?.(parsed.tools as ToolCallItem[]);
          }
          break;
        case "tool_result":
          handlers.onToolResult?.(parsed as unknown as ToolResultData);
          break;
        case "text_chunk":
          if (typeof parsed.content === "string") {
            handlers.onTextChunk?.(parsed.content);
          }
          break;
        case "done":
          handlers.onDone?.(
            parsed as unknown as Parameters<NonNullable<StreamAgentHandlers["onDone"]>>[0]
          );
          break;
        case "error":
          handlers.onError?.(
            typeof parsed.message === "string" ? parsed.message : "Unknown stream error"
          );
          break;
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");
      let separatorIdx = buffer.indexOf("\n\n");
      while (separatorIdx !== -1) {
        const block = buffer.slice(0, separatorIdx);
        buffer = buffer.slice(separatorIdx + 2);
        if (block.trim()) {
          dispatchBlock(block);
        }
        separatorIdx = buffer.indexOf("\n\n");
      }
    }

    buffer += decoder.decode().replace(/\r\n/g, "\n");
    if (buffer.trim()) {
      dispatchBlock(buffer);
    }
  }

  async listKnowledge(): Promise<KnowledgeDocument[]> {
    const response = await fetch(this.apiUrl("/api/knowledge/"));
    if (!response.ok) {
      throw new Error(`Failed to list knowledge (${response.status})`);
    }
    return (await response.json()) as KnowledgeDocument[];
  }

  async uploadKnowledge(file: File): Promise<KnowledgeDocument> {
    const formData = new FormData();
    formData.append("file", file);
    const response = await fetch(this.apiUrl("/api/knowledge/upload"), {
      method: "POST",
      body: formData,
    });
    if (!response.ok) {
      const detail = await response.text().catch(() => "");
      throw new Error(detail || `Upload failed (${response.status})`);
    }
    return (await response.json()) as KnowledgeDocument;
  }

  async searchKnowledge(query: string, topK = 5): Promise<KnowledgeSearchResult[]> {
    const qs = new URLSearchParams({ query, top_k: String(topK) });
    const response = await fetch(this.apiUrl(`/api/knowledge/search?${qs.toString()}`));
    if (!response.ok) {
      throw new Error(`Knowledge search failed (${response.status})`);
    }
    return (await response.json()) as KnowledgeSearchResult[];
  }

  async deleteKnowledge(documentId: string): Promise<void> {
    const response = await fetch(
      this.apiUrl(`/api/knowledge/${encodeURIComponent(documentId)}`),
      { method: "DELETE" }
    );
    if (!response.ok) {
      throw new Error(`Delete knowledge failed (${response.status})`);
    }
  }
}

function resolveDefaultBackendUrl(): string {
  const configured = import.meta.env.VITE_BACKEND_URL;
  if (configured) {
    return configured;
  }
  if (
    typeof window !== "undefined" &&
    (window.location.hostname === "tauri.localhost" ||
      window.location.protocol === "tauri:")
  ) {
    return "http://localhost:8000";
  }
  return "";
}

export const backendClient = new BackendClient(resolveDefaultBackendUrl());
