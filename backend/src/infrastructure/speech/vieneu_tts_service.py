import asyncio
import logging
from pathlib import Path
import threading
from typing import Any, AsyncIterator

from src.core.interfaces.speech import BaseTTSService
from src.core.services.speech_text import sanitize_speech_text
from src.domain.models.speech import AudioChunk, TTSSynthesisRequest
from src.infrastructure.speech.audio_utils import StatefulPCMResampler

logger = logging.getLogger(__name__)


class VieNeuTTSService(BaseTTSService):
    """Local zero-shot streaming TTS backed by VieNeu-TTS v3 Turbo (48 kHz)."""

    TARGET_SAMPLE_RATE = 48000

    def __init__(
        self,
        mode: str = "v3turbo",
        backbone_repo: str = "pnnbao-ump/VieNeu-TTS-v3-Turbo",
        device: str = "auto",
        backend: str = "auto",
        preset_voice: str = "Trúc Ly",
        streaming: bool = False,
        engine: Any | None = None,
    ):
        self._mode = mode or "v3turbo"
        self._backbone_repo = backbone_repo
        self._device = device or "auto"
        self._backend = backend or "auto"
        self._preset_voice = (preset_voice or "").strip() or "Trúc Ly"
        self._streaming = bool(streaming)
        self._engine = engine
        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()

    def _ensure_loaded(self) -> Any:
        if self._engine is not None:
            return self._engine
        with self._lock:
            if self._engine is None:
                from vieneu import Vieneu

                logger.info(
                    "Loading VieNeu-TTS mode=%s repo=%s device=%s backend=%s",
                    self._mode,
                    self._backbone_repo,
                    self._device,
                    self._backend,
                )
                self._engine = Vieneu(
                    mode=self._mode,
                    backbone_repo=self._backbone_repo,
                    device=self._device,
                    backend=self._backend,
                )
        return self._engine

    def _warmup_sync(self) -> None:
        engine = self._ensure_loaded()
        if getattr(engine, "backend", None) != "pytorch":
            return
        if not self._streaming and callable(getattr(engine, "infer", None)):
            try:
                with self._infer_lock:
                    engine.infer(text="Xin chào.", voice=self._preset_voice)
            except Exception as exc:
                logger.warning("VieNeu CUDA infer warmup skipped (%s)", exc)
        elif callable(getattr(engine, "infer_stream", None)):
            try:
                for _ in engine.infer_stream(text="Xin chào.", voice=self._preset_voice):
                    break
            except Exception as exc:
                logger.warning("VieNeu CUDA stream warmup skipped (%s)", exc)

    async def warmup(self) -> None:
        await asyncio.to_thread(self._warmup_sync)

    def _resolve_reference_args(
        self, request: TTSSynthesisRequest
    ) -> tuple[str | None, str | None]:
        ref = request.voice_reference
        if ref is not None and ref.audio_path:
            ref_path = Path(ref.audio_path)
            if ref_path.is_file():
                return str(ref_path), None
        return None, self._preset_voice

    async def synthesize_stream(
        self, request: TTSSynthesisRequest
    ) -> AsyncIterator[AudioChunk]:
        cleaned = sanitize_speech_text(request.text)
        if not cleaned:
            return

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[AudioChunk | Exception | None] = asyncio.Queue()
        cancel_event = threading.Event()
        ref_audio, preset_voice = self._resolve_reference_args(request)

        def producer() -> None:
            try:
                engine = self._ensure_loaded()
                src_rate = int(getattr(engine, "sample_rate", self.TARGET_SAMPLE_RATE))
                resampler = StatefulPCMResampler(target_sample_rate=self.TARGET_SAMPLE_RATE)
                stream_fn = getattr(engine, "infer_stream", None)
                infer_fn = getattr(engine, "infer", None)
                use_streaming = (
                    (self._streaming and callable(stream_fn))
                    or not callable(infer_fn)
                )

                if use_streaming:
                    if not callable(stream_fn):
                        return
                    iterator = stream_fn(
                        text=cleaned,
                        ref_audio=ref_audio,
                        voice=preset_voice,
                    )
                else:
                    with self._infer_lock:
                        if cancel_event.is_set():
                            return
                        full_wav = infer_fn(
                            text=cleaned,
                            ref_audio=ref_audio,
                            voice=preset_voice,
                        )
                    iterator = (full_wav,)

                for wav_chunk in iterator:
                    if cancel_event.is_set():
                        break
                    if wav_chunk is None:
                        continue
                    pcm_bytes = resampler.process_float32(
                        wav_chunk,
                        src_sample_rate=src_rate,
                        last=False,
                    )
                    if pcm_bytes and not loop.is_closed():
                        loop.call_soon_threadsafe(
                            queue.put_nowait,
                            AudioChunk(
                                pcm_s16le=pcm_bytes,
                                sample_rate=self.TARGET_SAMPLE_RATE,
                                channels=1,
                            ),
                        )

                if not cancel_event.is_set():
                    tail_bytes = resampler.flush()
                    if tail_bytes and not loop.is_closed():
                        loop.call_soon_threadsafe(
                            queue.put_nowait,
                            AudioChunk(
                                pcm_s16le=tail_bytes,
                                sample_rate=self.TARGET_SAMPLE_RATE,
                                channels=1,
                            ),
                        )
            except Exception as exc:
                if not loop.is_closed():
                    loop.call_soon_threadsafe(queue.put_nowait, exc)
            finally:
                if not loop.is_closed():
                    loop.call_soon_threadsafe(queue.put_nowait, None)

        worker_future = loop.run_in_executor(None, producer)
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            cancel_event.set()
            try:
                await asyncio.shield(worker_future)
            except Exception:
                pass
