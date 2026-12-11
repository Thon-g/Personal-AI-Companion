from abc import ABC, abstractmethod
from typing import AsyncIterator

from src.domain.models.assistant import EmotionType, RelationshipTier
from src.domain.models.speech import (
    AudioChunk,
    TranscriptionResult,
    TTSSynthesisRequest,
    VoiceReference,
)


class BaseSTTService(ABC):
    """Contract for speech-to-text transcription services."""

    async def warmup(self) -> None:
        return None

    @abstractmethod
    async def transcribe(
        self,
        pcm_f32_bytes: bytes,
        sample_rate: int = 16000,
        language: str | None = None,
    ) -> TranscriptionResult:
        pass

    async def transcribe_stream(
        self,
        pcm_f32_bytes: bytes,
        sample_rate: int = 16000,
        language: str | None = None,
    ) -> AsyncIterator[TranscriptionResult]:
        result = await self.transcribe(
            pcm_f32_bytes=pcm_f32_bytes,
            sample_rate=sample_rate,
            language=language,
        )
        if result.text:
            yield result

    async def close(self) -> None:
        return None


class BaseTTSService(ABC):
    """Contract for streaming text-to-speech services."""

    async def warmup(self) -> None:
        return None

    @abstractmethod
    def synthesize_stream(
        self, request: TTSSynthesisRequest
    ) -> AsyncIterator[AudioChunk]:
        pass

    async def close(self) -> None:
        return None


class BaseVADService(ABC):
    """Contract for voice activity detection scoring 16 kHz mono PCM frames."""

    async def warmup(self) -> None:
        return None

    @abstractmethod
    def speech_probability(
        self,
        pcm_f32_bytes: bytes,
        sample_rate: int = 16000,
    ) -> float:
        pass

    def reset_state(self) -> None:
        return None


class BaseVoiceReferenceCatalog(ABC):
    """Contract for discovering emotional reference voice clips dynamically."""

    @abstractmethod
    def list_references(self) -> list[VoiceReference]:
        pass

    @abstractmethod
    def select_reference(
        self,
        relationship_tier: RelationshipTier,
        assistant_mood: EmotionType,
    ) -> VoiceReference | None:
        pass
