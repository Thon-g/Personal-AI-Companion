from pathlib import Path
from typing import Literal
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent.parent
ENV_FILE = BACKEND_DIR / ".env"


class Settings(BaseSettings):
    host: str
    port: int
    debug: bool

    llm_provider: Literal["ollama", "gemini"]

    ollama_base_url: str
    ollama_model: str
    ollama_temperature: float

    gemini_api_key: str
    gemini_model: str
    gemini_temperature: float

    judge_provider: Literal["laya"]
    laya_model: str
    laya_subfolder: str
    laya_device: str
    laya_preload: bool

    animations_dir: str
    animation_intensity_threshold: float
    animation_cooldown_turns: int

    database_url: str
    db_pool_min_size: int
    db_pool_max_size: int

    checkpointer_provider: Literal["postgres", "memory"]
    memory_enabled: bool
    memory_top_k: int
    summarize_message_threshold: int

    embedding_provider: Literal["ollama"]
    embedding_model: str
    embedding_dim: int

    knowledge_chunk_size: int
    knowledge_chunk_overlap: int
    knowledge_top_k: int

    mcp_enabled: bool
    mcp_builtin_enabled: bool
    mcp_tool_name_prefix: bool
    mcp_servers_json: str
    mcp_allowed_tools: str
    mcp_blocked_tools: str
    mcp_max_result_chars: int
    mcp_max_active_tools: int
    mcp_tool_routing_enabled: bool
    mcp_max_tool_iterations: int

    voice_enabled: bool
    voice_preload: bool
    stt_provider: Literal["qwen3_asr", "faster_whisper"]
    stt_model: str
    stt_device: str
    stt_language: str
    stt_max_new_tokens: int
    whisper_model: str
    whisper_compute_type: str
    tts_provider: Literal["vieneu", "edge_tts"]
    vieneu_mode: str
    vieneu_backbone_repo: str
    vieneu_device: str
    vieneu_backend: str
    vieneu_preset_voice: str
    vieneu_streaming: bool = False
    edge_tts_voice: str
    voice_refs_dir: str
    vad_threshold: float
    vad_min_silence_ms: int
    vad_speech_pad_ms: int
    vad_min_speech_ms: int
    vad_barge_in_frames: int
    webrtc_stun_url: str
    stt_streaming: bool
    stt_partial_interval_ms: int
    tts_first_clause_chars: int
    tts_min_sentence_chars: int = 20
    tts_prebuffer_ms: int = 200

    affection_min: int
    affection_max: int
    affection_initial: int
    affection_tier_cold_max: int
    affection_tier_neutral_max: int
    affection_tier_warm_max: int
    affection_attitude_confidence_threshold: float = 0.80
    affection_friendly_delta: int = 1
    affection_warm_delta: int = 2
    affection_rude_delta: int = -1
    affection_hostile_delta: int = -2
    affection_positive_streak_step: int = 1
    affection_positive_streak_bonus: float = 0.5
    affection_positive_streak_max_delta: int = 3
    affection_negative_streak_step: int = 1
    affection_negative_streak_bonus: float = 0.5
    affection_negative_streak_max_delta: int = 3
    affection_negative_streak_decay: int = 1
    affection_neutral_resets_streak: bool = False

    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE) if ENV_FILE.exists() else None,
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
