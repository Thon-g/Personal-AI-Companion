from pydantic import BaseModel, Field


class VoiceOfferRequest(BaseModel):
    sdp: str = Field(..., min_length=1)
    type: str = Field(default="offer", min_length=1)
    session_id: str | None = None
    thread_id: str = Field(default="default", min_length=1)
    provider: str | None = None
    affection_points: int | None = None
    tts_enabled: bool = True
    barge_in_enabled: bool = True
    language: str | None = None


class VoiceOfferResponse(BaseModel):
    session_id: str
    sdp: str
    type: str


class VoiceReferenceSchema(BaseModel):
    voice_id: str | None = None
    mood: str
    relationship_tier: str
    transcript: str = ""
    audio_path: str


class VoiceStatusResponse(BaseModel):
    enabled: bool
    stt_provider: str
    stt_model: str
    tts_provider: str
    voice_reference_count: int
    active_sessions: int
