import asyncio
import logging
import threading
from typing import Any

from src.core.interfaces.speech import BaseSTTService
from src.domain.models.speech import TranscriptionResult
from src.infrastructure.speech.audio_utils import (
    is_speech_audibly_present,
    pcm_f32_bytes_to_16k_array,
)

logger = logging.getLogger(__name__)


class FasterWhisperService(BaseSTTService):
    """Alternative local STT service using faster-whisper on in-memory float32 PCM."""

    def __init__(
        self,
        model_size_or_path: str = "small",
        device: str = "auto",
        compute_type: str = "auto",
        default_language: str | None = None,
        model: Any | None = None,
    ):
        self._model_size_or_path = model_size_or_path
        self._device = device
        self._compute_type = compute_type
        self._default_language = (default_language or "").strip() or None
        self._model = model
        self._lock = threading.Lock()

    @staticmethod
    def _resolve_device_and_compute(
        device: str, compute_type: str
    ) -> tuple[str, str]:
        dev = (device or "auto").strip().lower()
        if dev == "auto":
            try:
                import torch

                dev = "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:
                dev = "cpu"
        ctype = (compute_type or "auto").strip().lower()
        if ctype == "auto":
            ctype = "float16" if dev.startswith("cuda") else "int8"
        return dev, ctype

    def _ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is None:
                from faster_whisper import WhisperModel

                device, compute_type = self._resolve_device_and_compute(
                    self._device, self._compute_type
                )
                logger.info(
                    "Loading faster-whisper model=%s device=%s compute=%s",
                    self._model_size_or_path,
                    device,
                    compute_type,
                )
                self._model = WhisperModel(
                    self._model_size_or_path,
                    device=device,
                    compute_type=compute_type,
                )
        return self._model

    async def warmup(self) -> None:
        await asyncio.to_thread(self._ensure_loaded)

    def _transcribe_sync(
        self,
        pcm_f32_bytes: bytes,
        sample_rate: int,
        language: str | None,
    ) -> TranscriptionResult:
        audio = pcm_f32_bytes_to_16k_array(pcm_f32_bytes, sample_rate)
        if not is_speech_audibly_present(audio):
            return TranscriptionResult(text="", language=None)

        model = self._ensure_loaded()
        resolved_lang = (language or "").strip() or self._default_language
        segments, info = model.transcribe(
            audio,
            beam_size=5,
            language=resolved_lang,
            condition_on_previous_text=False,
            no_speech_threshold=0.6,
        )
        text = "".join(seg.text for seg in segments).strip()
        detected = getattr(info, "language", None) or resolved_lang
        return TranscriptionResult(text=text, language=detected)

    async def transcribe(
        self,
        pcm_f32_bytes: bytes,
        sample_rate: int = 16000,
        language: str | None = None,
    ) -> TranscriptionResult:
        return await asyncio.to_thread(
            self._transcribe_sync,
            pcm_f32_bytes,
            sample_rate,
            language,
        )
