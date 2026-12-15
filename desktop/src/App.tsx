import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type CSSProperties,
  type PointerEvent as ReactPointerEvent,
} from "react";
import { LOCAL_VRM_MODELS } from "virtual:local-models";
import { backendClient } from "./api/backendClient";
import { VrmSceneManager, type CameraPreset } from "./avatar/vrmSceneManager";
import { AvatarViewport } from "./components/AvatarViewport";
import { CharacterPanel } from "./components/CharacterPanel";
import { ChatPanel } from "./components/ChatPanel";
import { KnowledgePanel } from "./components/KnowledgePanel";
import { SettingsModal } from "./components/SettingsModal";
import { ToolsPanel } from "./components/ToolsPanel";
import { TopBar } from "./components/TopBar";
import { AudioLipSyncEngine } from "./voice/audioLipSync";
import { WebRTCVoiceClient } from "./voice/webrtcVoiceClient";
import type {
  AgentConfigResponse,
  AgentToolsResponse,
  AppSection,
  ChatSessionSummary,
  CompactViewPane,
  EmotionUpdateData,
  ExpressionControlMode,
  ExpressionStateSnapshot,
  StoredChatMessage,
  UIDisplaySettings,
  UIMessage,
  VoiceConnectionState,
  VoiceStatusResponse,
  VoiceVadStatus,
} from "./types/assistant";

const INITIAL_EMOTION: EmotionUpdateData = {
  emotion: "neutral",
  user_emotion: "neutral",
  user_attitude: "neutral",
  attitude_target: "unclear",
  intent: "chat",
  attitude_confidence: 0,
  assistant_mood: "neutral",
  facial_expression: "neutral",
  emotion_intensity: 0.5,
  affection_delta: 0,
  affection_points: 50,
  relationship_tier: "neutral",
  response_style: "neutral_polite",
};

const INITIAL_EXPRESSION_SNAPSHOT: ExpressionStateSnapshot = {
  mode: "auto",
  activeMood: "neutral",
  availableExpressions: [],
  weights: {},
  manualWeights: {},
  autoBlinkEnabled: true,
  lookAtEnabled: true,
};

function pickDefaultModel(models: string[]): string {
  if (models.includes("assistant.vrm")) return "assistant.vrm";
  if (models.includes("nezuko.vrm")) return "nezuko.vrm";
  return models[0] ?? "assistant.vrm";
}

const UI_SETTINGS_STORAGE_KEY = "sora_desktop_ui_settings_v2";
const ACTIVE_SESSION_STORAGE_KEY = "sora_desktop_active_session_v1";
const HISTORY_PAGE_SIZE = 30;

function loadStoredActiveSessionId(): string {
  if (typeof window === "undefined") return "default";
  try {
    const raw = window.localStorage.getItem(ACTIVE_SESSION_STORAGE_KEY);
    return raw && raw.trim() ? raw.trim() : "default";
  } catch {
    return "default";
  }
}

function saveStoredActiveSessionId(sessionId: string): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(ACTIVE_SESSION_STORAGE_KEY, sessionId);
  } catch {
    // Ignore storage quota errors
  }
}

function inferRelationshipTier(affectionPoints: number): string {
  if (affectionPoints < 25) return "cold";
  if (affectionPoints < 50) return "neutral";
  if (affectionPoints < 75) return "warm";
  return "close";
}

function mapStoredToUiMessage(msg: StoredChatMessage): UIMessage {
  const meta = msg.metadata;
  const rawCalls = meta?.tool_calls ?? [];
  const toolsUsed =
    rawCalls.length > 0
      ? rawCalls
          .filter((tc) => typeof tc?.name === "string" && tc.name.trim())
          .map((tc) => ({
            name: String(tc.name),
            args: (tc.args ?? {}) as Record<string, unknown>,
          }))
      : (meta?.tools_used ?? []).map((name) => ({ name, args: {} }));

  return {
    id: `stored-${msg.id}`,
    role: msg.sender_type === "user" ? "user" : "assistant",
    content: msg.content,
    toolsUsed: toolsUsed.length > 0 ? toolsUsed : undefined,
    toolResults: meta?.tool_results?.length ? meta.tool_results : undefined,
    source: meta?.source,
    createdAt: msg.created_at,
  };
}

const DEFAULT_UI_SETTINGS: UIDisplaySettings = {
  hudMode: "minimal",
  showStageToolbar: true,
  showChatMetaToolbar: true,
  showVoiceControlsBar: true,
  focusMode: false,
  rightPaneWidth: 440,
  language: "vi",
  compactPane: "split",
};

function clampRightPaneWidth(width: number): number {
  const maxWidth =
    typeof window !== "undefined"
      ? Math.max(340, Math.min(720, window.innerWidth - 320))
      : 720;
  return Math.max(320, Math.min(maxWidth, Math.round(width)));
}

function loadUiSettings(): UIDisplaySettings {
  if (typeof window === "undefined") {
    return DEFAULT_UI_SETTINGS;
  }
  try {
    const raw = window.localStorage.getItem(UI_SETTINGS_STORAGE_KEY);
    if (!raw) return DEFAULT_UI_SETTINGS;
    const parsed = JSON.parse(raw) as Partial<UIDisplaySettings>;
    const hudMode =
      parsed.hudMode === "full" ||
      parsed.hudMode === "minimal" ||
      parsed.hudMode === "hidden"
        ? parsed.hudMode
        : "minimal";
    const compactPane: CompactViewPane =
      parsed.compactPane === "avatar" || parsed.compactPane === "panel"
        ? parsed.compactPane
        : "split";
    return {
      hudMode,
      showStageToolbar: parsed.showStageToolbar ?? true,
      showChatMetaToolbar: parsed.showChatMetaToolbar ?? true,
      showVoiceControlsBar: parsed.showVoiceControlsBar ?? true,
      focusMode: Boolean(parsed.focusMode),
      rightPaneWidth: clampRightPaneWidth(
        typeof parsed.rightPaneWidth === "number" ? parsed.rightPaneWidth : 440
      ),
      language: parsed.language === "en" ? "en" : "vi",
      compactPane,
    };
  } catch {
    return DEFAULT_UI_SETTINGS;
  }
}

export function App() {
  const [activeSection, setActiveSection] = useState<AppSection>("chat");
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [diagnosticsOpen, setDiagnosticsOpen] = useState(false);

  const [backendOnline, setBackendOnline] = useState(false);
  const [backendUrl, setBackendUrl] = useState(backendClient.getBaseUrl());
  const [config, setConfig] = useState<AgentConfigResponse | null>(null);
  const [toolsOverview, setToolsOverview] = useState<AgentToolsResponse | null>(
    null
  );
  const [voiceStatus, setVoiceStatus] = useState<VoiceStatusResponse | null>(
    null
  );
  const [selectedProvider, setSelectedProvider] = useState("gemini");
  const [threadId, setThreadId] = useState<string>(() =>
    loadStoredActiveSessionId()
  );
  const [sessions, setSessions] = useState<ChatSessionSummary[]>([]);
  const [sessionsLoading, setSessionsLoading] = useState(false);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [historyPage, setHistoryPage] = useState(1);
  const [hasMoreHistory, setHasMoreHistory] = useState(false);
  const [historyTotalCount, setHistoryTotalCount] = useState(0);
  const [affectionOverride, setAffectionOverride] = useState("");

  const [messages, setMessages] = useState<UIMessage[]>([]);
  const [chatDraft, setChatDraft] = useState("");
  const [isStreaming, setIsStreaming] = useState(false);
  const [chatError, setChatError] = useState<string | null>(null);

  const [voiceConnState, setVoiceConnState] =
    useState<VoiceConnectionState>("disconnected");
  const [micActive, setMicActive] = useState(false);
  const [ttsEnabled, setTtsEnabled] = useState(true);
  const [bargeInEnabled, setBargeInEnabled] = useState(true);
  const [vadStatus, setVadStatus] = useState<VoiceVadStatus>("idle");
  const [partialTranscript, setPartialTranscript] = useState("");
  const [mouthLevel, setMouthLevel] = useState(0);
  const [uiSettings, setUiSettings] = useState<UIDisplaySettings>(() =>
    loadUiSettings()
  );
  const [isResizingPane, setIsResizingPane] = useState(false);
  const [isCompactViewport, setIsCompactViewport] = useState(() =>
    typeof window !== "undefined" ? window.innerWidth <= 960 : false
  );

  const [models] = useState<string[]>(LOCAL_VRM_MODELS);
  const [selectedModel, setSelectedModel] = useState<string>(() =>
    pickDefaultModel(LOCAL_VRM_MODELS)
  );
  const [loadingModel, setLoadingModel] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [emotionState, setEmotionState] =
    useState<EmotionUpdateData>(INITIAL_EMOTION);
  const [activeAnimation, setActiveAnimation] = useState("NEU/Idle.fbx");
  const [expressionSnapshot, setExpressionSnapshot] =
    useState<ExpressionStateSnapshot>(INITIAL_EXPRESSION_SNAPSHOT);

  const [canvasHost, setCanvasHost] = useState<HTMLDivElement | null>(null);
  const sceneManagerRef = useRef<VrmSceneManager | null>(null);
  const lipSyncRef = useRef<AudioLipSyncEngine | null>(null);
  const voiceClientRef = useRef<WebRTCVoiceClient | null>(null);
  const voiceTurnMsgMapRef = useRef<Map<number, string>>(new Map());
  const pendingVoiceMsgRef = useRef<{ msgId: string; afterGenId: number } | null>(
    null
  );
  const latestGenIdRef = useRef(0);
  const ttsActiveTurnRef = useRef(false);
  const customBlobUrlRef = useRef<string | null>(null);
  const abortControllerRef = useRef<AbortController | null>(null);
  const initialHydratedRef = useRef(false);
  const refreshSessionsRef = useRef<() => Promise<void>>(async () => {});

  useEffect(() => {
    const handleResize = () => {
      setIsCompactViewport(window.innerWidth <= 960);
      setUiSettings((prev) => ({
        ...prev,
        rightPaneWidth: clampRightPaneWidth(prev.rightPaneWidth),
      }));
    };
    window.addEventListener("resize", handleResize);
    return () => window.removeEventListener("resize", handleResize);
  }, []);

  const buildVoiceConfig = useCallback(() => {
    const parsedAffection =
      affectionOverride.trim() !== "" ? Number(affectionOverride) : undefined;
    return {
      threadId,
      provider: selectedProvider,
      affectionPoints: Number.isFinite(parsedAffection)
        ? parsedAffection
        : undefined,
      ttsEnabled,
      bargeInEnabled,
    };
  }, [affectionOverride, bargeInEnabled, selectedProvider, threadId, ttsEnabled]);

  const hydrateSessionHistory = useCallback(
    async (sessionId: string, knownSummary?: ChatSessionSummary) => {
      setHistoryLoading(true);
      setChatError(null);
      try {
        const paginated = await backendClient.getChatSessionMessages(
          sessionId,
          1,
          HISTORY_PAGE_SIZE
        );
        const uiMsgs = paginated.messages.map(mapStoredToUiMessage);
        setMessages(uiMsgs);
        setHistoryPage(paginated.page);
        setHasMoreHistory(paginated.has_more);
        setHistoryTotalCount(paginated.total_count);

        const lastAssistant = [...paginated.messages]
          .reverse()
          .find((m) => m.sender_type === "assistant");
        if (lastAssistant) {
          const meta = lastAssistant.metadata;
          setEmotionState({
            emotion: meta.user_emotion || "neutral",
            user_emotion: meta.user_emotion || "neutral",
            assistant_mood: meta.assistant_mood || "neutral",
            emotion_intensity: meta.emotion_intensity ?? 0.5,
            affection_delta: meta.affection_delta ?? 0,
            affection_points:
              meta.affection_points ??
              knownSummary?.affection_points ??
              INITIAL_EMOTION.affection_points,
            relationship_tier:
              meta.relationship_tier ||
              inferRelationshipTier(
                meta.affection_points ?? INITIAL_EMOTION.affection_points
              ),
            response_style: "neutral_polite",
          });
          sceneManagerRef.current?.expressions.applyAssistantState({
            assistantMood: meta.assistant_mood || "neutral",
            userEmotion: meta.user_emotion || "neutral",
            emotionIntensity: meta.emotion_intensity ?? 0.5,
            relationshipTier: meta.relationship_tier || "neutral",
          });
        } else {
          const pts =
            knownSummary?.affection_points ?? INITIAL_EMOTION.affection_points;
          const mood = knownSummary?.last_mood || "neutral";
          const tier = inferRelationshipTier(pts);
          setEmotionState({
            ...INITIAL_EMOTION,
            assistant_mood: mood,
            affection_points: pts,
            relationship_tier: tier,
          });
          sceneManagerRef.current?.expressions.applyAssistantState({
            assistantMood: mood,
            emotionIntensity: 0.5,
            relationshipTier: tier,
          });
        }
      } catch (err) {
        setMessages([]);
        setHistoryPage(1);
        setHasMoreHistory(false);
        setHistoryTotalCount(0);
        setChatError(
          err instanceof Error ? err.message : "Không thể tải lịch sử phiên"
        );
      } finally {
        setHistoryLoading(false);
      }
    },
    []
  );

  const refreshSessionsList = useCallback(async () => {
    try {
      const list = await backendClient.listChatSessions();
      setSessions(list);
    } catch {
      // Ignore transient refresh error
    }
  }, []);

  refreshSessionsRef.current = refreshSessionsList;

  const refreshSystem = useCallback(async () => {
    const healthy = await backendClient.checkHealth();
    setBackendOnline(healthy);
    if (!healthy) return;

    try {
      const [cfg, tools, vStatus] = await Promise.all([
        backendClient.getConfig(),
        backendClient.getTools(),
        backendClient.getVoiceStatus().catch(() => null),
      ]);
      setConfig(cfg);
      setToolsOverview(tools);
      setVoiceStatus(vStatus);
      setSelectedProvider(cfg.active_provider || "gemini");
      if (cfg.default_idle && sceneManagerRef.current) {
        sceneManagerRef.current.animations.setIdleAnimation(cfg.default_idle);
      }

      setSessionsLoading(true);
      try {
        let sessionList = await backendClient.listChatSessions();
        if (sessionList.length === 0) {
          const created = await backendClient.createChatSession();
          sessionList = [created];
        }
        setSessions(sessionList);

        if (!initialHydratedRef.current) {
          initialHydratedRef.current = true;
          const preferredId = loadStoredActiveSessionId();
          const matched =
            sessionList.find((s) => s.session_id === preferredId) ??
            sessionList[0];
          if (matched) {
            setThreadId(matched.session_id);
            saveStoredActiveSessionId(matched.session_id);
            await hydrateSessionHistory(matched.session_id, matched);
          }
        }
      } finally {
        setSessionsLoading(false);
      }
    } catch {
      // Keep current cached system state if one endpoint fails temporarily
    }
  }, [hydrateSessionHistory]);

  useEffect(() => {
    void refreshSystem();
  }, [refreshSystem]);

  useEffect(() => {
    if (!canvasHost) return;

    const manager = new VrmSceneManager();
    const lipSync = new AudioLipSyncEngine(manager.expressions);
    lipSync.setLevelListener((level) => setMouthLevel(level));
    sceneManagerRef.current = manager;
    lipSyncRef.current = lipSync;
    manager.animations.setFallbackUrlResolver((assetPath) =>
      backendClient.resolveBackendAnimationUrl(assetPath)
    );
    manager.animations.setListener((anim) => setActiveAnimation(anim));
    manager.animations.setExpressiveFinishedListener(() => {
      manager.expressions.resetToNeutral();
    });
    manager.expressions.setListener((snapshot) => setExpressionSnapshot(snapshot));
    manager.mount(canvasHost);

    const initialModel = pickDefaultModel(LOCAL_VRM_MODELS);
    setLoadingModel(true);
    setLoadError(null);
    void manager
      .loadVrm(`/models/${encodeURIComponent(initialModel)}`)
      .then(() => {
        setSelectedModel(initialModel);
      })
      .catch((err) => {
        setLoadError(
          err instanceof Error ? err.message : "Không thể tải VRM model"
        );
      })
      .finally(() => setLoadingModel(false));

    return () => {
      if (customBlobUrlRef.current) {
        URL.revokeObjectURL(customBlobUrlRef.current);
        customBlobUrlRef.current = null;
      }
      lipSync.dispose();
      lipSyncRef.current = null;
      manager.dispose();
      sceneManagerRef.current = null;
    };
  }, [canvasHost]);

  useEffect(() => {
    const client = new WebRTCVoiceClient();
    voiceClientRef.current = client;

    const resolveMessageIdForGen = (genId: number): string | undefined => {
      latestGenIdRef.current = Math.max(latestGenIdRef.current, genId);
      const existing = voiceTurnMsgMapRef.current.get(genId);
      if (existing) return existing;
      const pending = pendingVoiceMsgRef.current;
      if (pending && genId > pending.afterGenId) {
        voiceTurnMsgMapRef.current.set(genId, pending.msgId);
        pendingVoiceMsgRef.current = null;
        return pending.msgId;
      }
      return undefined;
    };

    client.setHandlers({
      onConnectionChange: (state) => {
        setVoiceConnState(state);
        if (state === "disconnected" || state === "error") {
          setMicActive(false);
          setVadStatus("idle");
          setPartialTranscript("");
          setIsStreaming(false);
          lipSyncRef.current?.resetMouth();
        }
      },
      onRemoteStream: (stream) => {
        lipSyncRef.current?.attachMediaStream(stream);
      },
      onVadState: (state) => {
        setVadStatus(state);
        if (state === "idle" || state === "listening") {
          setPartialTranscript("");
          lipSyncRef.current?.resetMouth();
        } else if (state === "speaking") {
          lipSyncRef.current?.resetMouth();
        } else if (state === "thinking") {
          if (!sceneManagerRef.current?.animations.isPlayingExpressiveAnimation()) {
            sceneManagerRef.current?.expressions.resetToNeutral();
          }
        }
      },
      onPartialTranscript: ({ text }) => {
        setPartialTranscript(text);
      },
      onTranscript: ({ text }, genId) => {
        setPartialTranscript("");
        ttsActiveTurnRef.current = false;
        latestGenIdRef.current = Math.max(latestGenIdRef.current, genId);
        const userMessage: UIMessage = {
          id: `voice-user-${genId}-${Date.now()}`,
          role: "user",
          content: text,
          source: "voice",
        };
        const assistantMsgId = `voice-assistant-${genId}-${Date.now() + 1}`;
        const assistantPlaceholder: UIMessage = {
          id: assistantMsgId,
          role: "assistant",
          content: "",
          toolsUsed: [],
          toolResults: [],
          streaming: true,
          source: "voice",
        };
        voiceTurnMsgMapRef.current.set(genId, assistantMsgId);
        pendingVoiceMsgRef.current = null;
        setMessages((prev) => [
          ...prev.map((m) => (m.streaming ? { ...m, streaming: false } : m)),
          userMessage,
          assistantPlaceholder,
        ]);
        setIsStreaming(true);
      },
      onEmotionUpdate: (data, genId) => {
        resolveMessageIdForGen(genId);
        setEmotionState(data);
        sceneManagerRef.current?.expressions.applyAssistantState({
          assistantMood: data.assistant_mood,
          facialExpression: data.facial_expression,
          userEmotion: data.user_emotion || data.emotion,
          emotionIntensity: data.emotion_intensity,
          relationshipTier: data.relationship_tier,
        });
      },
      onFacialExpression: (data, genId) => {
        resolveMessageIdForGen(genId);
        sceneManagerRef.current?.expressions.applyAssistantState({
          assistantMood: data.assistant_mood,
          userEmotion: data.user_emotion,
          emotionIntensity: data.emotion_intensity,
          relationshipTier: data.relationship_tier,
        });
      },
      onPlayAnimation: (animation, genId) => {
        resolveMessageIdForGen(genId);
        sceneManagerRef.current?.expressions.cancelAutoReset();
        void sceneManagerRef.current?.animations.play(animation);
      },
      onToolCall: (tools, genId) => {
        const targetId = resolveMessageIdForGen(genId);
        if (!targetId) return;
        setMessages((prev) =>
          prev.map((m) =>
            m.id === targetId
              ? { ...m, toolsUsed: [...(m.toolsUsed ?? []), ...tools] }
              : m
          )
        );
      },
      onToolResult: (result, genId) => {
        const targetId = resolveMessageIdForGen(genId);
        if (!targetId) return;
        setMessages((prev) =>
          prev.map((m) =>
            m.id === targetId
              ? { ...m, toolResults: [...(m.toolResults ?? []), result] }
              : m
          )
        );
      },
      onTextChunk: (chunk, genId) => {
        const targetId = resolveMessageIdForGen(genId);
        if (!targetId) return;
        setMessages((prev) =>
          prev.map((m) =>
            m.id === targetId ? { ...m, content: `${m.content}${chunk}` } : m
          )
        );
      },
      onTtsStart: () => {
        ttsActiveTurnRef.current = true;
        sceneManagerRef.current?.expressions.cancelAutoReset();
        setVadStatus("tts");
      },
      onTtsEnd: () => {
        ttsActiveTurnRef.current = false;
        lipSyncRef.current?.resetMouth();
        if (!sceneManagerRef.current?.animations.isPlayingExpressiveAnimation()) {
          sceneManagerRef.current?.expressions.scheduleAutoReset(1600);
        }
        setVadStatus((prev) => (prev === "tts" ? "listening" : prev));
      },
      onStopAudio: (genId) => {
        ttsActiveTurnRef.current = false;
        latestGenIdRef.current = Math.max(latestGenIdRef.current, genId);
        lipSyncRef.current?.resetMouth();
        sceneManagerRef.current?.expressions.resetToNeutral();
        void sceneManagerRef.current?.animations.returnToIdle(0.35);
        const pendingId = pendingVoiceMsgRef.current?.msgId;
        setMessages((prev) =>
          prev.map((m) =>
            m.streaming && m.id !== pendingId ? { ...m, streaming: false } : m
          )
        );
        if (!pendingVoiceMsgRef.current) {
          setIsStreaming(false);
        }
      },
      onDone: (done, genId) => {
        const targetId = resolveMessageIdForGen(genId);
        setEmotionState((prev) => ({
          ...prev,
          assistant_mood: done.assistant_mood,
          affection_points: done.affection_points,
          relationship_tier: done.relationship_tier,
        }));
        setMessages((prev) =>
          prev.map((m) =>
            m.id === targetId
              ? {
                  ...m,
                  content: m.content || done.content,
                  streaming: false,
                }
              : m
          )
        );
        setIsStreaming(false);
        void refreshSessionsRef.current();
        if (
          !ttsActiveTurnRef.current &&
          !(done as { tts_pending?: boolean }).tts_pending &&
          !sceneManagerRef.current?.animations.isPlayingExpressiveAnimation()
        ) {
          sceneManagerRef.current?.expressions.scheduleAutoReset(2400);
        }
      },
      onError: (msg) => {
        setChatError(msg);
        setIsStreaming(false);
        setMessages((prev) =>
          prev.map((m) => (m.streaming ? { ...m, streaming: false } : m))
        );
      },
    });

    return () => {
      void client.disconnect();
      voiceClientRef.current = null;
    };
  }, []);

  useEffect(() => {
    if (voiceClientRef.current?.isConnected()) {
      voiceClientRef.current.sendConfig(buildVoiceConfig());
    }
  }, [buildVoiceConfig]);

  useEffect(() => {
    try {
      window.localStorage.setItem(
        UI_SETTINGS_STORAGE_KEY,
        JSON.stringify(uiSettings)
      );
    } catch {
      // Ignore storage quota errors
    }
  }, [uiSettings]);

  const updateUiSettings = useCallback((patch: Partial<UIDisplaySettings>) => {
    setUiSettings((prev) => ({
      ...prev,
      ...patch,
      rightPaneWidth:
        patch.rightPaneWidth !== undefined
          ? clampRightPaneWidth(patch.rightPaneWidth)
          : prev.rightPaneWidth,
    }));
  }, []);

  const resetUiSettings = useCallback(() => {
    setUiSettings(DEFAULT_UI_SETTINGS);
  }, []);

  const handleSplitterPointerDown = useCallback(
    (event: ReactPointerEvent<HTMLDivElement>) => {
      event.preventDefault();
      setIsResizingPane(true);

      const handleMove = (moveEvent: PointerEvent) => {
        const nextWidth = clampRightPaneWidth(
          window.innerWidth - moveEvent.clientX
        );
        setUiSettings((prev) => ({ ...prev, rightPaneWidth: nextWidth }));
      };

      const handleUp = () => {
        setIsResizingPane(false);
        window.removeEventListener("pointermove", handleMove);
        window.removeEventListener("pointerup", handleUp);
      };

      window.addEventListener("pointermove", handleMove);
      window.addEventListener("pointerup", handleUp);
    },
    []
  );

  const handleLoadModel = useCallback(async (url: string, label: string) => {
    const manager = sceneManagerRef.current;
    if (!manager) return;
    setLoadingModel(true);
    setLoadError(null);
    try {
      await manager.loadVrm(url);
      setSelectedModel(label);
    } catch (err) {
      setLoadError(
        err instanceof Error ? err.message : "Không thể tải VRM model"
      );
    } finally {
      setLoadingModel(false);
    }
  }, []);

  const handleUploadCustomVrm = useCallback(
    (file: File) => {
      if (customBlobUrlRef.current) {
        URL.revokeObjectURL(customBlobUrlRef.current);
      }
      const blobUrl = URL.createObjectURL(file);
      customBlobUrlRef.current = blobUrl;
      void handleLoadModel(blobUrl, file.name);
    },
    [handleLoadModel]
  );

  const handleSendMessage = useCallback(
    async (content: string) => {
      if (isStreaming && !voiceClientRef.current?.isConnected()) return;
      setChatError(null);

      const userMessage: UIMessage = {
        id: `user-${Date.now()}`,
        role: "user",
        content,
      };
      const assistantMsgId = `assistant-${Date.now() + 1}`;
      const assistantPlaceholder: UIMessage = {
        id: assistantMsgId,
        role: "assistant",
        content: "",
        toolsUsed: [],
        toolResults: [],
        streaming: true,
      };

      const voiceClient = voiceClientRef.current;
      if (voiceClient?.isConnected()) {
        ttsActiveTurnRef.current = false;
        if (!sceneManagerRef.current?.animations.isPlayingExpressiveAnimation()) {
          sceneManagerRef.current?.expressions.resetToNeutral();
        }
        pendingVoiceMsgRef.current = {
          msgId: assistantMsgId,
          afterGenId: latestGenIdRef.current,
        };
        setMessages((prev) => [
          ...prev.map((m) => (m.streaming ? { ...m, streaming: false } : m)),
          userMessage,
          assistantPlaceholder,
        ]);
        setIsStreaming(true);
        const sent = voiceClient.sendUserMessage(content);
        if (sent) return;
        pendingVoiceMsgRef.current = null;
      }

      if (!sceneManagerRef.current?.animations.isPlayingExpressiveAnimation()) {
        sceneManagerRef.current?.expressions.resetToNeutral();
      }
      setMessages((prev) => [...prev, userMessage, assistantPlaceholder]);
      setIsStreaming(true);

      const controller = new AbortController();
      abortControllerRef.current = controller;

      const parsedAffection =
        affectionOverride.trim() !== "" ? Number(affectionOverride) : undefined;

      try {
        await backendClient.streamAgentChat(
          {
            messages: [{ role: "user", content }],
            threadId,
            affectionPoints: Number.isFinite(parsedAffection)
              ? parsedAffection
              : undefined,
            provider: selectedProvider,
          },
          {
            onEmotionUpdate: (data) => {
              setEmotionState(data);
              sceneManagerRef.current?.expressions.applyAssistantState({
                assistantMood: data.assistant_mood,
                facialExpression: data.facial_expression,
                userEmotion: data.user_emotion || data.emotion,
                emotionIntensity: data.emotion_intensity,
                relationshipTier: data.relationship_tier,
              });
            },
            onPlayAnimation: (animation) => {
              sceneManagerRef.current?.expressions.cancelAutoReset();
              void sceneManagerRef.current?.animations.play(animation);
            },
            onToolCall: (tools) => {
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantMsgId
                    ? { ...m, toolsUsed: [...(m.toolsUsed ?? []), ...tools] }
                    : m
                )
              );
            },
            onToolResult: (result) => {
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantMsgId
                    ? { ...m, toolResults: [...(m.toolResults ?? []), result] }
                    : m
                )
              );
            },
            onTextChunk: (chunk) => {
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantMsgId
                    ? { ...m, content: `${m.content}${chunk}` }
                    : m
                )
              );
            },
            onDone: (done) => {
              setEmotionState((prev) => ({
                ...prev,
                assistant_mood: done.assistant_mood,
                affection_points: done.affection_points,
                relationship_tier: done.relationship_tier,
              }));
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantMsgId
                    ? {
                        ...m,
                        content: m.content || done.content,
                        streaming: false,
                      }
                    : m
                )
              );
              if (!sceneManagerRef.current?.animations.isPlayingExpressiveAnimation()) {
                sceneManagerRef.current?.expressions.scheduleAutoReset(2200);
              }
              void refreshSessionsRef.current();
            },
            onError: (msg) => {
              setChatError(msg);
            },
          },
          controller.signal
        );
      } catch (err) {
        if ((err as Error).name !== "AbortError") {
          setChatError(
            err instanceof Error ? err.message : "Lỗi kết nối stream"
          );
        }
      } finally {
        abortControllerRef.current = null;
        setIsStreaming(false);
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantMsgId ? { ...m, streaming: false } : m
          )
        );
      }
    },
    [affectionOverride, isStreaming, selectedProvider, threadId]
  );

  const handleToggleMic = useCallback(async () => {
    const client = voiceClientRef.current;
    if (!client) return;
    setChatError(null);
    try {
      if (micActive) {
        await client.disableMic();
        setMicActive(false);
        setVadStatus((prev) => (prev === "tts" ? "tts" : "idle"));
        return;
      }
      if (client.isConnected()) {
        await client.enableMic();
      } else {
        await client.connect({
          withMic: true,
          config: buildVoiceConfig(),
        });
      }
      setMicActive(true);
      setVadStatus("listening");
    } catch (err) {
      setMicActive(false);
      setChatError(
        err instanceof Error ? err.message : "Không thể bật Micro WebRTC"
      );
    }
  }, [buildVoiceConfig, micActive]);

  const handleToggleVoiceConnection = useCallback(async () => {
    const client = voiceClientRef.current;
    if (!client) return;
    setChatError(null);
    try {
      if (voiceConnState === "connected" || voiceConnState === "connecting") {
        await client.disconnect();
        setMicActive(false);
        setVadStatus("idle");
        return;
      }
      await client.connect({
        withMic: false,
        config: buildVoiceConfig(),
      });
    } catch (err) {
      setChatError(
        err instanceof Error ? err.message : "Không thể kết nối WebRTC Voice"
      );
    }
  }, [buildVoiceConfig, voiceConnState]);

  const handleStopSpeakingOrStreaming = useCallback(() => {
    abortControllerRef.current?.abort();
    if (voiceClientRef.current?.isConnected()) {
      voiceClientRef.current.stopAudio();
    }
    ttsActiveTurnRef.current = false;
    lipSyncRef.current?.resetMouth();
    sceneManagerRef.current?.expressions.resetToNeutral();
    void sceneManagerRef.current?.animations.returnToIdle(0.35);
    setIsStreaming(false);
  }, []);

  const handleSelectSession = useCallback(
    async (sessionId: string) => {
      if (isStreaming) return;
      abortControllerRef.current?.abort();
      voiceClientRef.current?.stopAudio();
      setThreadId(sessionId);
      saveStoredActiveSessionId(sessionId);
      const summary = sessions.find((s) => s.session_id === sessionId);
      await hydrateSessionHistory(sessionId, summary);
    },
    [hydrateSessionHistory, isStreaming, sessions]
  );

  const handleCreateSession = useCallback(async () => {
    if (isStreaming) return;
    setChatError(null);
    try {
      voiceClientRef.current?.stopAudio();
      const created = await backendClient.createChatSession();
      setSessions((prev) => [
        created,
        ...prev.filter((s) => s.session_id !== created.session_id),
      ]);
      setThreadId(created.session_id);
      saveStoredActiveSessionId(created.session_id);
      setMessages([]);
      setHistoryPage(1);
      setHasMoreHistory(false);
      setHistoryTotalCount(0);
      setEmotionState(INITIAL_EMOTION);
      sceneManagerRef.current?.expressions.resetToNeutral();
      void sceneManagerRef.current?.animations.returnToIdle(0.35);
    } catch (err) {
      setChatError(
        err instanceof Error ? err.message : "Tạo phiên trò chuyện mới thất bại"
      );
    }
  }, [isStreaming]);

  const handleRenameSession = useCallback(
    async (sessionId: string, title: string) => {
      setChatError(null);
      try {
        const updated = await backendClient.updateChatSession(sessionId, {
          title,
        });
        setSessions((prev) =>
          prev.map((s) => (s.session_id === sessionId ? updated : s))
        );
      } catch (err) {
        setChatError(
          err instanceof Error ? err.message : "Đổi tên phiên thất bại"
        );
      }
    },
    []
  );

  const handleDeleteSession = useCallback(
    async (sessionId: string) => {
      setChatError(null);
      try {
        if (sessionId === threadId) {
          voiceClientRef.current?.stopAudio();
        }
        await backendClient.deleteChatSession(sessionId);
        const remaining = sessions.filter((s) => s.session_id !== sessionId);
        if (remaining.length > 0) {
          setSessions(remaining);
          if (sessionId === threadId) {
            const next = remaining[0];
            setThreadId(next.session_id);
            saveStoredActiveSessionId(next.session_id);
            await hydrateSessionHistory(next.session_id, next);
          }
        } else {
          const fresh = await backendClient.createChatSession();
          setSessions([fresh]);
          setThreadId(fresh.session_id);
          saveStoredActiveSessionId(fresh.session_id);
          setMessages([]);
          setHistoryPage(1);
          setHasMoreHistory(false);
          setHistoryTotalCount(0);
          setEmotionState(INITIAL_EMOTION);
          sceneManagerRef.current?.expressions.resetToNeutral();
        }
      } catch (err) {
        setChatError(err instanceof Error ? err.message : "Xóa phiên thất bại");
      }
    },
    [hydrateSessionHistory, sessions, threadId]
  );

  const handleLoadOlderMessages = useCallback(async () => {
    if (historyLoading || !hasMoreHistory) return;
    const nextPage = historyPage + 1;
    setHistoryLoading(true);
    try {
      const paginated = await backendClient.getChatSessionMessages(
        threadId,
        nextPage,
        HISTORY_PAGE_SIZE
      );
      const olderUi = paginated.messages.map(mapStoredToUiMessage);
      setMessages((prev) => [...olderUi, ...prev]);
      setHistoryPage(paginated.page);
      setHasMoreHistory(paginated.has_more);
      setHistoryTotalCount(paginated.total_count);
    } catch (err) {
      setChatError(
        err instanceof Error ? err.message : "Không thể tải thêm tin nhắn cũ"
      );
    } finally {
      setHistoryLoading(false);
    }
  }, [hasMoreHistory, historyLoading, historyPage, threadId]);

  const handleChangeBackendUrl = useCallback(
    (url: string) => {
      const clean = url.trim();
      setBackendUrl(clean);
      backendClient.setBaseUrl(clean);
      if (voiceClientRef.current && voiceConnState !== "disconnected") {
        void voiceClientRef.current.disconnect();
      }
      initialHydratedRef.current = false;
      void refreshSystem();
    },
    [refreshSystem, voiceConnState]
  );

  const handleSelectSection = useCallback(
    (section: AppSection) => {
      setActiveSection(section);
      if (uiSettings.focusMode) {
        updateUiSettings({ focusMode: false });
      }
    },
    [uiSettings.focusMode, updateUiSettings]
  );

  const availableModels = models.includes(selectedModel)
    ? models
    : [selectedModel, ...models];

  const compactPane = uiSettings.compactPane ?? "split";
  const hideStageInCompactMode =
    isCompactViewport &&
    !uiSettings.focusMode &&
    (activeSection === "knowledge" ||
      activeSection === "tools" ||
      compactPane === "panel");

  const workspaceClassNames = [
    "workspace",
    uiSettings.focusMode ? "focus-mode" : "",
    isCompactViewport &&
    !uiSettings.focusMode &&
    (activeSection === "chat" || activeSection === "character") &&
    compactPane === "avatar"
      ? "compact-avatar-only"
      : "",
    hideStageInCompactMode ? "compact-panel-only" : "",
  ]
    .filter(Boolean)
    .join(" ");

  return (
    <div className="app-shell">
      <TopBar
        activeSection={activeSection}
        onSelectSection={handleSelectSection}
        backendOnline={backendOnline}
        focusMode={uiSettings.focusMode}
        onToggleFocusMode={() =>
          updateUiSettings({ focusMode: !uiSettings.focusMode })
        }
        diagnosticsOpen={diagnosticsOpen}
        onToggleDiagnostics={() => setDiagnosticsOpen((prev) => !prev)}
        settingsOpen={settingsOpen}
        onOpenSettings={() => setSettingsOpen(true)}
        emotionState={emotionState}
      />

      {!uiSettings.focusMode &&
        (activeSection === "chat" || activeSection === "character") && (
          <div className="compact-switcher-bar">
            <span className="muted-text">
              {activeSection === "chat" ? "Bố cục hiển thị" : "Xem trước Character"}
            </span>
            <div className="segmented-control">
              <button
                type="button"
                className={`seg-btn ${compactPane === "split" ? "active" : ""}`}
                onClick={() => updateUiSettings({ compactPane: "split" })}
              >
                Chia đôi
              </button>
              <button
                type="button"
                className={`seg-btn ${compactPane === "avatar" ? "active" : ""}`}
                onClick={() => updateUiSettings({ compactPane: "avatar" })}
              >
                Avatar 3D
              </button>
              <button
                type="button"
                className={`seg-btn ${compactPane === "panel" ? "active" : ""}`}
                onClick={() => updateUiSettings({ compactPane: "panel" })}
              >
                {activeSection === "chat" ? "Chat" : "Bảng chỉnh"}
              </button>
            </div>
          </div>
        )}

      <main
        className={workspaceClassNames}
        style={
          !uiSettings.focusMode
            ? ({
                "--right-pane-width": `${uiSettings.rightPaneWidth}px`,
              } as CSSProperties)
            : undefined
        }
      >
        <AvatarViewport
          onMountContainer={setCanvasHost}
          models={availableModels}
          selectedModel={selectedModel}
          onSelectModel={(url, label) => void handleLoadModel(url, label)}
          onUploadCustomVrm={handleUploadCustomVrm}
          onSelectCameraPreset={(preset: CameraPreset) =>
            sceneManagerRef.current?.setCameraPreset(preset)
          }
          onReturnIdle={() => {
            sceneManagerRef.current?.expressions.resetToNeutral();
            void sceneManagerRef.current?.animations.returnToIdle(0.35);
          }}
          loadingModel={loadingModel}
          loadError={loadError}
          emotionState={emotionState}
          activeAnimation={activeAnimation}
          expressionMode={expressionSnapshot.mode}
          affectionMin={config?.affection_min ?? 0}
          affectionMax={config?.affection_max ?? 100}
          voiceConnState={voiceConnState}
          vadStatus={vadStatus}
          mouthLevel={mouthLevel}
          hudMode={uiSettings.hudMode}
          showStageToolbar={uiSettings.showStageToolbar}
          focusMode={uiSettings.focusMode}
          diagnosticsOpen={diagnosticsOpen}
          onToggleDiagnostics={() => setDiagnosticsOpen((prev) => !prev)}
          micActive={micActive}
          ttsEnabled={ttsEnabled}
          isSpeakingOrStreaming={isStreaming}
          onToggleMic={() => void handleToggleMic()}
          onToggleTts={() => setTtsEnabled((prev) => !prev)}
          onStopSpeaking={handleStopSpeakingOrStreaming}
          onExitFocusMode={() => updateUiSettings({ focusMode: false })}
          hidden={hideStageInCompactMode}
        />

        {!uiSettings.focusMode && (
          <>
            <div
              className={`workspace-splitter ${isResizingPane ? "dragging" : ""}`}
              onPointerDown={handleSplitterPointerDown}
              onDoubleClick={() => updateUiSettings({ rightPaneWidth: 440 })}
              title="Kéo để điều chỉnh tỷ lệ Avatar và bảng bên phải"
            />

            <aside className="right-pane">
              {activeSection === "chat" && (
                <ChatPanel
                  messages={messages}
                  sessions={sessions}
                  activeSessionId={threadId}
                  sessionsLoading={sessionsLoading}
                  historyLoading={historyLoading}
                  hasMoreHistory={hasMoreHistory}
                  historyTotalCount={historyTotalCount}
                  draft={chatDraft}
                  onChangeDraft={setChatDraft}
                  onSelectSession={(sid) => void handleSelectSession(sid)}
                  onCreateSession={() => void handleCreateSession()}
                  onRenameSession={handleRenameSession}
                  onDeleteSession={handleDeleteSession}
                  onLoadOlderMessages={() => void handleLoadOlderMessages()}
                  onSendMessage={(text) => void handleSendMessage(text)}
                  onStopStreaming={handleStopSpeakingOrStreaming}
                  isStreaming={isStreaming}
                  errorBanner={chatError}
                  voiceConnState={voiceConnState}
                  micActive={micActive}
                  ttsEnabled={ttsEnabled}
                  bargeInEnabled={bargeInEnabled}
                  vadStatus={vadStatus}
                  partialTranscript={partialTranscript}
                  showChatMetaToolbar={uiSettings.showChatMetaToolbar}
                  showVoiceControlsBar={uiSettings.showVoiceControlsBar}
                  onToggleMic={() => void handleToggleMic()}
                  onToggleVoiceConnection={() =>
                    void handleToggleVoiceConnection()
                  }
                  onToggleTts={() => setTtsEnabled((prev) => !prev)}
                  onToggleBargeIn={() => setBargeInEnabled((prev) => !prev)}
                />
              )}

              {activeSection === "character" && (
                <CharacterPanel
                  models={availableModels}
                  selectedModel={selectedModel}
                  onSelectModel={(url, label) => void handleLoadModel(url, label)}
                  onUploadCustomVrm={handleUploadCustomVrm}
                  onSelectCameraPreset={(preset: CameraPreset) =>
                    sceneManagerRef.current?.setCameraPreset(preset)
                  }
                  onReturnIdle={() => {
                    sceneManagerRef.current?.expressions.resetToNeutral();
                    void sceneManagerRef.current?.animations.returnToIdle(0.35);
                  }}
                  animations={config?.animations ?? []}
                  defaultIdle={config?.default_idle || "NEU/Idle.fbx"}
                  activeAnimation={activeAnimation}
                  onPlayAnimation={(anim, loop) =>
                    void sceneManagerRef.current?.animations.play(anim, loop)
                  }
                  snapshot={expressionSnapshot}
                  onChangeMode={(mode: ExpressionControlMode) =>
                    sceneManagerRef.current?.expressions.setMode(mode)
                  }
                  onApplyPreset={(preset) =>
                    sceneManagerRef.current?.expressions.applyManualPreset(preset)
                  }
                  onChangeWeight={(name, weight) =>
                    sceneManagerRef.current?.expressions.setManualExpression(
                      name,
                      weight
                    )
                  }
                  onResetManual={() =>
                    sceneManagerRef.current?.expressions.resetManualWeights()
                  }
                  onToggleAutoBlink={(enabled) => {
                    sceneManagerRef.current?.blink.setEnabled(enabled);
                    sceneManagerRef.current?.expressions.setAutoBlinkEnabled(
                      enabled
                    );
                  }}
                  onToggleLookAt={(enabled) =>
                    sceneManagerRef.current?.setLookAtEnabled(enabled)
                  }
                />
              )}

              {activeSection === "knowledge" && <KnowledgePanel />}

              {activeSection === "tools" && (
                <ToolsPanel
                  toolsOverview={toolsOverview}
                  onRefresh={() => void refreshSystem()}
                />
              )}
            </aside>
          </>
        )}
      </main>

      <SettingsModal
        open={settingsOpen}
        onClose={() => setSettingsOpen(false)}
        config={config}
        toolsOverview={toolsOverview}
        voiceStatus={voiceStatus}
        backendOnline={backendOnline}
        backendUrl={backendUrl}
        onChangeBackendUrl={handleChangeBackendUrl}
        onRefreshSystem={() => void refreshSystem()}
        selectedProvider={selectedProvider}
        onSelectProvider={setSelectedProvider}
        models={availableModels}
        selectedModel={selectedModel}
        onSelectModel={(url, label) => void handleLoadModel(url, label)}
        onUploadCustomVrm={handleUploadCustomVrm}
        expressionSnapshot={expressionSnapshot}
        onChangeExpressionMode={(mode) =>
          sceneManagerRef.current?.expressions.setMode(mode)
        }
        onToggleAutoBlink={(enabled) => {
          sceneManagerRef.current?.blink.setEnabled(enabled);
          sceneManagerRef.current?.expressions.setAutoBlinkEnabled(enabled);
        }}
        onToggleLookAt={(enabled) =>
          sceneManagerRef.current?.setLookAtEnabled(enabled)
        }
        activeSessionId={threadId}
        emotionState={emotionState}
        activeAnimation={activeAnimation}
        affectionOverride={affectionOverride}
        onChangeAffectionOverride={setAffectionOverride}
        voiceConnState={voiceConnState}
        micActive={micActive}
        ttsEnabled={ttsEnabled}
        bargeInEnabled={bargeInEnabled}
        vadStatus={vadStatus}
        mouthLevel={mouthLevel}
        onToggleMic={() => void handleToggleMic()}
        onToggleVoiceConnection={() => void handleToggleVoiceConnection()}
        onToggleTts={() => setTtsEnabled((prev) => !prev)}
        onToggleBargeIn={() => setBargeInEnabled((prev) => !prev)}
        uiSettings={uiSettings}
        onUpdateUiSettings={updateUiSettings}
        onResetUiSettings={resetUiSettings}
        diagnosticsOpen={diagnosticsOpen}
        onToggleDiagnostics={() => setDiagnosticsOpen((prev) => !prev)}
        onNavigateSection={handleSelectSection}
      />
    </div>
  );
}

export default App;
