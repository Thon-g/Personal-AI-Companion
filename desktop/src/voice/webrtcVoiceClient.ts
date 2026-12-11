import { backendClient } from "../api/backendClient";
import type {
  EmotionUpdateData,
  ToolCallItem,
  ToolResultData,
  VoiceConnectionState,
  VoiceOfferResponse,
  VoiceVadStatus,
} from "../types/assistant";

export interface VoiceClientConfig {
  threadId: string;
  provider?: string;
  affectionPoints?: number;
  ttsEnabled: boolean;
  bargeInEnabled: boolean;
  language?: string;
}

export interface VoiceClientHandlers {
  onConnectionChange?: (state: VoiceConnectionState) => void;
  onRemoteStream?: (stream: MediaStream) => void;
  onVadState?: (state: VoiceVadStatus, generationId: number) => void;
  onPartialTranscript?: (
    data: { text: string; language?: string | null },
    generationId: number
  ) => void;
  onTranscript?: (
    data: { text: string; language?: string | null },
    generationId: number
  ) => void;
  onEmotionUpdate?: (data: EmotionUpdateData, generationId: number) => void;
  onFacialExpression?: (
    data: {
      assistant_mood: string;
      user_emotion?: string;
      emotion_intensity?: number;
      relationship_tier?: string;
    },
    generationId: number
  ) => void;
  onPlayAnimation?: (animation: string, generationId: number) => void;
  onToolCall?: (tools: ToolCallItem[], generationId: number) => void;
  onToolResult?: (result: ToolResultData, generationId: number) => void;
  onTextChunk?: (content: string, generationId: number) => void;
  onTtsStart?: (generationId: number) => void;
  onTtsEnd?: (generationId: number) => void;
  onStopAudio?: (generationId: number) => void;
  onDone?: (
    data: {
      thread_id: string;
      content: string;
      assistant_mood: string;
      affection_points: number;
      relationship_tier: string;
    },
    generationId: number
  ) => void;
  onError?: (message: string) => void;
}

interface RawVoiceEnvelope {
  event?: string;
  generation_id?: number;
  data?: Record<string, unknown>;
}

export class WebRTCVoiceClient {
  private pc: RTCPeerConnection | null = null;
  private dc: RTCDataChannel | null = null;
  private audioSender: RTCRtpSender | null = null;
  private micStream: MediaStream | null = null;
  private remoteAudioEl: HTMLAudioElement | null = null;
  private sessionId: string | null = null;
  private connectionState: VoiceConnectionState = "disconnected";
  private connecting = false;
  private handlers: VoiceClientHandlers = {};

  setHandlers(handlers: VoiceClientHandlers): void {
    this.handlers = handlers;
  }

  getConnectionState(): VoiceConnectionState {
    return this.connectionState;
  }

  isConnected(): boolean {
    return (
      this.connectionState === "connected" &&
      this.pc !== null &&
      this.dc !== null &&
      this.dc.readyState === "open"
    );
  }

  hasMicActive(): boolean {
    return Boolean(
      this.micStream &&
        this.micStream.getAudioTracks().some((track) => track.readyState === "live")
    );
  }

  private setConnectionState(state: VoiceConnectionState): void {
    this.connectionState = state;
    this.handlers.onConnectionChange?.(state);
  }

  private async requestMicrophoneStream(): Promise<MediaStream> {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error(
        "Trình duyệt hoặc WebView hiện tại không hỗ trợ Micro (cần localhost hoặc HTTPS)."
      );
    }
    return navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
        channelCount: 1,
      },
    });
  }

  async connect(options: {
    withMic: boolean;
    config: VoiceClientConfig;
  }): Promise<void> {
    if (this.connecting) return;
    if (this.connectionState === "connected" && this.pc) {
      if (options.withMic && !this.hasMicActive()) {
        await this.enableMic();
      }
      this.sendConfig(options.config);
      return;
    }

    this.connecting = true;
    this.setConnectionState("connecting");

    let acquiredStream: MediaStream | null = null;
    let peer: RTCPeerConnection | null = null;

    try {
      if (options.withMic) {
        acquiredStream = await this.requestMicrophoneStream();
      }

      peer = new RTCPeerConnection({
        iceServers: [{ urls: "stun:stun.l.google.com:19302" }],
      });

      const channel = peer.createDataChannel("events", { ordered: true });
      this.bindDataChannel(channel);
      this.dc = channel;

      peer.ontrack = (event) => {
        const remoteStream = event.streams[0] ?? new MediaStream([event.track]);
        this.attachRemoteAudio(remoteStream);
        this.handlers.onRemoteStream?.(remoteStream);
      };

      peer.onconnectionstatechange = () => {
        if (!this.pc) return;
        const st = this.pc.connectionState;
        if (st === "connected") {
          this.setConnectionState("connected");
        } else if (st === "failed" || st === "closed") {
          this.setConnectionState("disconnected");
        }
      };

      if (acquiredStream) {
        this.micStream = acquiredStream;
        const [micTrack] = acquiredStream.getAudioTracks();
        this.audioSender = peer.addTrack(micTrack, acquiredStream);
      } else {
        const transceiver = peer.addTransceiver("audio", {
          direction: "sendrecv",
        });
        this.audioSender = transceiver.sender;
      }

      const offer = await peer.createOffer();
      await peer.setLocalDescription(offer);
      await this.waitForIceGathering(peer, 700);

      const localDesc = peer.localDescription;
      if (!localDesc) {
        throw new Error("Không tạo được WebRTC local SDP offer.");
      }

      const payload: Record<string, unknown> = {
        sdp: localDesc.sdp,
        type: localDesc.type,
        thread_id: options.config.threadId,
        tts_enabled: options.config.ttsEnabled,
        barge_in_enabled: options.config.bargeInEnabled,
      };
      if (options.config.provider) {
        payload.provider = options.config.provider;
      }
      if (typeof options.config.affectionPoints === "number") {
        payload.affection_points = options.config.affectionPoints;
      }
      if (options.config.language) {
        payload.language = options.config.language;
      }

      const response = await fetch(
        backendClient.resolveApiUrl("/api/voice/offer"),
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        }
      );

      if (!response.ok) {
        const detail = await response.text().catch(() => "");
        throw new Error(detail || `WebRTC signaling failed (${response.status})`);
      }

      const answer = (await response.json()) as VoiceOfferResponse;
      this.sessionId = answer.session_id;
      this.pc = peer;
      await peer.setRemoteDescription(
        new RTCSessionDescription({ sdp: answer.sdp, type: answer.type })
      );
      if (peer.connectionState === "connected") {
        this.setConnectionState("connected");
      }
    } catch (err) {
      if (acquiredStream) {
        acquiredStream.getTracks().forEach((track) => track.stop());
      }
      if (peer) {
        try {
          peer.close();
        } catch {
          // Ignore teardown error
        }
      }
      this.micStream = null;
      this.audioSender = null;
      this.dc = null;
      this.pc = null;
      this.sessionId = null;
      this.setConnectionState("error");
      const msg =
        err instanceof Error ? err.message : "Kết nối WebRTC thất bại";
      this.handlers.onError?.(msg);
      throw err;
    } finally {
      this.connecting = false;
    }
  }

  async enableMic(): Promise<void> {
    if (!this.pc || !this.audioSender) {
      throw new Error("WebRTC chưa được kết nối.");
    }
    if (this.hasMicActive()) return;

    const stream = await this.requestMicrophoneStream();
    const [micTrack] = stream.getAudioTracks();
    await this.audioSender.replaceTrack(micTrack);
    this.micStream = stream;
  }

  async disableMic(): Promise<void> {
    if (this.audioSender) {
      await this.audioSender.replaceTrack(null).catch(() => {});
    }
    if (this.micStream) {
      this.micStream.getTracks().forEach((track) => track.stop());
      this.micStream = null;
    }
  }

  sendConfig(config: VoiceClientConfig): boolean {
    return this.sendControl({
      type: "config",
      thread_id: config.threadId,
      provider: config.provider ?? "",
      affection_points: config.affectionPoints ?? null,
      tts_enabled: config.ttsEnabled,
      barge_in_enabled: config.bargeInEnabled,
      language: config.language ?? "",
    });
  }

  sendUserMessage(text: string): boolean {
    return this.sendControl({
      type: "user_message",
      text,
    });
  }

  stopAudio(): boolean {
    return this.sendControl({
      type: "stop_audio",
    });
  }

  private sendControl(payload: Record<string, unknown>): boolean {
    if (!this.dc || this.dc.readyState !== "open") {
      return false;
    }
    this.dc.send(JSON.stringify(payload));
    return true;
  }

  private attachRemoteAudio(stream: MediaStream): void {
    if (!this.remoteAudioEl) {
      const audio = document.createElement("audio");
      audio.autoplay = true;
      audio.setAttribute("playsinline", "true");
      audio.style.display = "none";
      document.body.appendChild(audio);
      this.remoteAudioEl = audio;
    }
    this.remoteAudioEl.srcObject = stream;
    void this.remoteAudioEl.play().catch(() => {});
  }

  private async waitForIceGathering(
    peer: RTCPeerConnection,
    timeoutMs: number
  ): Promise<void> {
    if (peer.iceGatheringState === "complete") return;
    await new Promise<void>((resolve) => {
      const timer = window.setTimeout(() => {
        peer.removeEventListener("icegatheringstatechange", onChange);
        resolve();
      }, timeoutMs);
      const onChange = () => {
        if (peer.iceGatheringState === "complete") {
          window.clearTimeout(timer);
          peer.removeEventListener("icegatheringstatechange", onChange);
          resolve();
        }
      };
      peer.addEventListener("icegatheringstatechange", onChange);
    });
  }

  private bindDataChannel(channel: RTCDataChannel): void {
    channel.onopen = () => {
      this.setConnectionState("connected");
    };

    channel.onclose = () => {
      if (this.connectionState === "connected") {
        this.setConnectionState("disconnected");
      }
    };

    channel.onmessage = (event) => {
      let envelope: RawVoiceEnvelope;
      try {
        envelope = JSON.parse(String(event.data)) as RawVoiceEnvelope;
      } catch {
        return;
      }
      const eventName = envelope.event;
      const genId = Number(envelope.generation_id ?? 0);
      const data = (envelope.data ?? {}) as Record<string, unknown>;

      switch (eventName) {
        case "vad_state": {
          const rawState = String(data.state ?? "idle");
          const mapped: VoiceVadStatus =
            rawState === "speaking" || rawState === "barge_in"
              ? "speaking"
              : rawState === "thinking" || rawState === "transcribing"
              ? "thinking"
              : rawState === "tts"
              ? "tts"
              : rawState === "listening"
              ? "listening"
              : "idle";
          this.handlers.onVadState?.(mapped, genId);
          break;
        }
        case "partial_transcript":
          this.handlers.onPartialTranscript?.(
            {
              text: String(data.text ?? ""),
              language:
                typeof data.language === "string" ? data.language : null,
            },
            genId
          );
          break;
        case "transcript":
          this.handlers.onTranscript?.(
            {
              text: String(data.text ?? ""),
              language:
                typeof data.language === "string" ? data.language : null,
            },
            genId
          );
          break;
        case "emotion_update":
          this.handlers.onEmotionUpdate?.(
            data as unknown as EmotionUpdateData,
            genId
          );
          break;
        case "facial_expression":
          this.handlers.onFacialExpression?.(
            data as unknown as {
              assistant_mood: string;
              user_emotion?: string;
              emotion_intensity?: number;
              relationship_tier?: string;
            },
            genId
          );
          break;
        case "play_animation":
          if (typeof data.animation === "string") {
            this.handlers.onPlayAnimation?.(data.animation, genId);
          }
          break;
        case "tool_call":
          if (Array.isArray(data.tools)) {
            this.handlers.onToolCall?.(data.tools as ToolCallItem[], genId);
          }
          break;
        case "tool_result":
          this.handlers.onToolResult?.(
            data as unknown as ToolResultData,
            genId
          );
          break;
        case "text_chunk":
          if (typeof data.content === "string") {
            this.handlers.onTextChunk?.(data.content, genId);
          }
          break;
        case "tts_start":
          this.handlers.onTtsStart?.(genId);
          break;
        case "tts_end":
          this.handlers.onTtsEnd?.(genId);
          break;
        case "stop_audio":
          this.handlers.onStopAudio?.(genId);
          break;
        case "done":
          this.handlers.onDone?.(
            data as unknown as Parameters<
              NonNullable<VoiceClientHandlers["onDone"]>
            >[0],
            genId
          );
          break;
        case "error":
          this.handlers.onError?.(
            typeof data.message === "string"
              ? data.message
              : "Lỗi voice session"
          );
          break;
      }
    };
  }

  async disconnect(): Promise<void> {
    const sid = this.sessionId;
    this.sessionId = null;

    if (this.micStream) {
      this.micStream.getTracks().forEach((track) => track.stop());
      this.micStream = null;
    }
    this.audioSender = null;

    if (this.dc) {
      try {
        this.dc.close();
      } catch {
        // Ignore close error
      }
      this.dc = null;
    }

    if (this.pc) {
      try {
        this.pc.close();
      } catch {
        // Ignore close error
      }
      this.pc = null;
    }

    if (this.remoteAudioEl) {
      this.remoteAudioEl.pause();
      this.remoteAudioEl.srcObject = null;
      this.remoteAudioEl.remove();
      this.remoteAudioEl = null;
    }

    this.setConnectionState("disconnected");

    if (sid) {
      await fetch(
        backendClient.resolveApiUrl(
          `/api/voice/sessions/${encodeURIComponent(sid)}`
        ),
        { method: "DELETE" }
      ).catch(() => {});
    }
  }
}
