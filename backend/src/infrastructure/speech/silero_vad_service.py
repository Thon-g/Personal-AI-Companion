import asyncio
import logging
from typing import Any
import numpy as np

from src.core.interfaces.speech import BaseVADService
from src.infrastructure.speech.audio_utils import pcm_f32_bytes_to_16k_array

logger = logging.getLogger(__name__)


class SileroVADService(BaseVADService):
    """Per-session Silero VAD ONNX detector scoring 512-sample 16 kHz frames."""

    REQUIRED_SAMPLES = 512

    def __init__(self, model: Any | None = None):
        self._model = model

    def _ensure_loaded(self) -> Any:
        if self._model is None:
            from silero_vad import load_silero_vad

            self._model = load_silero_vad(onnx=True)
        return self._model

    async def warmup(self) -> None:
        await asyncio.to_thread(self._ensure_loaded)

    def reset_state(self) -> None:
        if self._model is not None and hasattr(self._model, "reset_states"):
            self._model.reset_states()

    def speech_probability(
        self,
        pcm_f32_bytes: bytes,
        sample_rate: int = 16000,
    ) -> float:
        import torch

        audio = pcm_f32_bytes_to_16k_array(pcm_f32_bytes, sample_rate)
        if audio.size == 0:
            return 0.0

        if audio.size < self.REQUIRED_SAMPLES:
            padded = np.zeros(self.REQUIRED_SAMPLES, dtype=np.float32)
            padded[: audio.size] = audio
            audio = padded
        elif audio.size > self.REQUIRED_SAMPLES:
            audio = audio[-self.REQUIRED_SAMPLES :]

        model = self._ensure_loaded()
        tensor = torch.from_numpy(audio).unsqueeze(0)
        score = model(tensor, 16000)
        return max(0.0, min(1.0, float(score.item())))
