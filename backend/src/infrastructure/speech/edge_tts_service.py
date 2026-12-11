import asyncio
import io
import logging
import av
import numpy as np

from src.core.interfaces.speech import BaseTTSService
from src.core.services.speech_text import sanitize_speech_text
from src.domain.models.assistant import EmotionType
from src.domain.models.speech import AudioChunk, TTSSynthesisRequest

logger = logging.getLogger(__name__)

_MOOD_PROSODY: dict[EmotionType, tuple[str, str]] = {
    EmotionType.HAPPY: ("+6%", "+4Hz"),
    EmotionType.EXCITED: ("+10%", "+7Hz"),
    EmotionType.CURIOUS: ("+2%", "+3Hz"),
    EmotionType.NEUTRAL: ("+0%", "+0Hz"),
    EmotionType.SAD: ("-8%", "-4Hz"),
    EmotionType.ANNOYED: ("+2%", "-3Hz"),
    EmotionType.ANGRY: ("+8%", "+2Hz"),
}


def _decode_mp3_to_pcm48k(mp3_bytes: bytes) -> bytes:
    if not mp3_bytes:
        return b""
    resampler = av.AudioResampler(format="s16", layout="mono", rate=48000)
    parts: list[np.ndarray] = []
    with av.open(io.BytesIO(mp3_bytes), mode="r") as container:
        audio_stream = next((s for s in container.streams if s.type == "audio"), None)
        if audio_stream is None:
            return b""
        for packet in container.demux(audio_stream):
            for frame in packet.decode():
                frame.pts = None
                for resampled in resampler.resample(frame):
                    parts.append(resampled.to_ndarray().reshape(-1))
        for resampled in resampler.resample(None):
            parts.append(resampled.to_ndarray().reshape(-1))

    if not parts:
        return b""
    merged = np.concatenate(parts).astype("<i2")
    return merged.tobytes()


class EdgeTTSService(BaseTTSService):
    """Alternative cloud TTS adapter using Microsoft Edge neural voices."""

    TARGET_SAMPLE_RATE = 48000

    def __init__(self, voice: str = "vi-VN-HoaiMyNeural"):
        self._voice = (voice or "").strip() or "vi-VN-HoaiMyNeural"

    async def _synthesize_mp3(self, text: str, mood: EmotionType) -> bytes:
        import edge_tts

        rate, pitch = _MOOD_PROSODY.get(mood, ("+0%", "+0Hz"))
        communicate = edge_tts.Communicate(
            text=text,
            voice=self._voice,
            rate=rate,
            pitch=pitch,
        )
        chunks: list[bytes] = []
        async for item in communicate.stream():
            if item.get("type") == "audio":
                chunks.append(item["data"])
        return b"".join(chunks)

    async def synthesize_stream(self, request: TTSSynthesisRequest):
        cleaned = sanitize_speech_text(request.text)
        if not cleaned:
            return

        mp3_bytes = await self._synthesize_mp3(cleaned, request.mood)
        pcm_bytes = await asyncio.to_thread(_decode_mp3_to_pcm48k, mp3_bytes)
        if pcm_bytes:
            yield AudioChunk(
                pcm_s16le=pcm_bytes,
                sample_rate=self.TARGET_SAMPLE_RATE,
                channels=1,
            )
