from enum import Enum
from typing import Any, Literal
from pydantic import BaseModel, Field

from src.domain.models.assistant import EmotionType, RelationshipTier


class SpeechProviderStatus(str, Enum):
    READY = "ready"
    LAZY = "lazy"
    DISABLED = "disabled"


class VoiceReference(BaseModel):
    """Reference audio sample paired with transcript and emotional tags."""

    audio_path: str
    transcript: str = ""
    mood: str = "neutral"
    relationship_tier: str = "neutral"
    voice_id: str | None = None


class TranscriptionResult(BaseModel):
    """Result returned by a speech-to-text service."""

    text: str
    language: str | None = None
    is_final: bool = True


class AudioChunk(BaseModel):
    """PCM audio frame chunk produced by a text-to-speech service."""

    pcm_s16le: bytes
    sample_rate: int = Field(default=48000, ge=8000)
    channels: int = Field(default=1, ge=1, le=2)


class TTSSynthesisRequest(BaseModel):
    """Synthesis request enriched with relationship tier, mood, and optional voice ref."""

    text: str = Field(..., min_length=1)
    mood: EmotionType = EmotionType.NEUTRAL
    relationship_tier: RelationshipTier = RelationshipTier.NEUTRAL
    voice_reference: VoiceReference | None = None


class VoiceSessionConfig(BaseModel):
    """Runtime settings for an interactive voice session over WebRTC/DataChannel."""

    thread_id: str = "default"
    provider: str | None = None
    affection_points: int | None = None
    tts_enabled: bool = True
    barge_in_enabled: bool = True
    language: str | None = None


class VoiceEvent(BaseModel):
    """Typed realtime control/telemetry event carried over RTCDataChannel."""

    event: Literal[
        "session_ready",
        "vad_state",
        "partial_transcript",
        "transcript",
        "emotion_update",
        "play_animation",
        "facial_expression",
        "tool_call",
        "tool_result",
        "text_chunk",
        "tts_start",
        "tts_end",
        "stop_audio",
        "done",
        "error",
    ]
    generation_id: int = 0
    data: dict[str, Any] = Field(default_factory=dict)
