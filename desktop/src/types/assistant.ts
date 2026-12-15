export type ChatRole = "user" | "assistant" | "system";

export type RelationshipTier = "cold" | "neutral" | "warm" | "close";

export type EmotionMood =
  | "neutral"
  | "happy"
  | "excited"
  | "curious"
  | "sad"
  | "annoyed"
  | "angry";

export interface ChatMessagePayload {
  role: ChatRole;
  content: string;
}

export interface EmotionUpdateData {
  emotion: string;
  user_emotion?: string;
  user_attitude?: string;
  attitude_target?: string;
  intent?: string;
  attitude_confidence?: number;
  assistant_mood: EmotionMood | string;
  facial_expression?: string;
  emotion_intensity: number;
  affection_delta: number;
  affection_points: number;
  positive_streak?: number;
  negative_streak?: number;
  relationship_tier: RelationshipTier | string;
  response_style: string;
  animation_cooldown_remaining?: number;
}

export interface ToolCallItem {
  name: string;
  args: Record<string, unknown>;
}

export interface ToolResultData {
  name: string;
  status: string;
  content: string;
}

export interface ProviderOption {
  id: string;
  model: string;
  configured: boolean;
}

export interface AgentConfigResponse {
  active_provider: string;
  active_model: string;
  providers: ProviderOption[];
  animations: string[];
  default_idle: string;
  affection_min?: number;
  affection_max?: number;
}

export interface MCPToolInfo {
  name: string;
  description: string;
  server: string;
  available: boolean;
}

export interface MCPServerStatus {
  name: string;
  transport: string;
  connected: boolean;
  tool_count: number;
  error?: string | null;
}

export interface AgentToolsResponse {
  enabled: boolean;
  builtin_enabled: boolean;
  tools: MCPToolInfo[];
  servers: MCPServerStatus[];
}

export interface KnowledgeDocument {
  id: string;
  filename: string;
  content_type: string;
  chunk_count: number;
  metadata: Record<string, unknown>;
  created_at?: string | null;
}

export interface KnowledgeSearchResult {
  chunk: {
    id?: string | null;
    document_id: string;
    chunk_index: number;
    content: string;
    metadata: Record<string, unknown>;
  };
  filename: string;
  score: number;
}

export interface UIMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  toolsUsed?: ToolCallItem[];
  toolResults?: ToolResultData[];
  streaming?: boolean;
  source?: "text" | "voice";
  createdAt?: string;
}

export type ChatSessionStatus = "active" | "archived" | "closed";
export type ChatMessageSender = "user" | "assistant" | "system";

export interface ChatSessionSummary {
  session_id: string;
  profile_id: string;
  title: string;
  status: ChatSessionStatus;
  last_mood: string;
  affection_points: number;
  message_count: number;
  created_at: string;
  updated_at: string;
}

export interface ChatMessageMetadata {
  assistant_mood: string;
  user_emotion: string;
  emotion_intensity: number;
  affection_delta: number;
  affection_points: number;
  relationship_tier: string;
  animation: string;
  tools_used: string[];
  tool_calls: Array<{ name?: string; args?: Record<string, unknown> }>;
  tool_results: ToolResultData[];
  source: "text" | "voice";
  provider?: string;
  model?: string;
}

export interface StoredChatMessage {
  id: number | string;
  session_id: string;
  sender_type: ChatMessageSender;
  content: string;
  metadata: ChatMessageMetadata;
  created_at: string;
}

export interface PaginatedChatMessages {
  session_id: string;
  messages: StoredChatMessage[];
  page: number;
  limit: number;
  total_count: number;
  has_more: boolean;
}

export type ExpressionControlMode = "auto" | "manual";

export interface ExpressionStateSnapshot {
  mode: ExpressionControlMode;
  activeMood: string;
  availableExpressions: string[];
  weights: Record<string, number>;
  manualWeights: Record<string, number>;
  autoBlinkEnabled: boolean;
  lookAtEnabled: boolean;
}

export type VoiceConnectionState =
  | "disconnected"
  | "connecting"
  | "connected"
  | "error";

export type VoiceVadStatus = "idle" | "listening" | "speaking" | "thinking" | "tts";

export interface VoiceOfferResponse {
  session_id: string;
  sdp: string;
  type: "answer";
}

export interface VoiceStatusResponse {
  enabled: boolean;
  stt_provider: string;
  stt_model: string;
  tts_provider: string;
  voice_reference_count: number;
  active_sessions: number;
}

export type HudDisplayMode = "full" | "minimal" | "hidden";

export type AppSection = "chat" | "character" | "knowledge" | "tools";

export type SettingsGroup =
  | "general"
  | "ai"
  | "voice"
  | "memory"
  | "avatar"
  | "integrations"
  | "developer";

export type CompactViewPane = "split" | "avatar" | "panel";

export interface UIDisplaySettings {
  hudMode: HudDisplayMode;
  showStageToolbar: boolean;
  showChatMetaToolbar: boolean;
  showVoiceControlsBar: boolean;
  focusMode: boolean;
  rightPaneWidth: number;
  language?: "vi" | "en";
  compactPane?: CompactViewPane;
}
