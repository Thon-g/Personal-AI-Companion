import asyncio
import logging
import threading
from typing import Any, AsyncIterator

from src.core.interfaces.speech import BaseSTTService
from src.domain.models.speech import TranscriptionResult
from src.infrastructure.speech.audio_utils import (
    is_speech_audibly_present,
    pcm_f32_bytes_to_16k_array,
)

logger = logging.getLogger(__name__)


def _parse_asr_text(raw_text: str, fallback_lang: str | None) -> tuple[str, str | None]:
    text = (raw_text or "").strip()
    if not text:
        return "", fallback_lang
    if "assistant\n" in text:
        text = text.split("assistant\n", 1)[-1].strip()
    marker = "<asr_text>"
    if marker in text:
        prefix, body = text.split(marker, 1)
        lang = fallback_lang
        prefix_clean = prefix.strip()
        if prefix_clean.lower() == "language none":
            return body.strip(), None
        for line in prefix_clean.splitlines():
            clean_line = line.strip()
            if clean_line.lower().startswith("language "):
                lang_val = clean_line[len("language ") :].strip()
                if lang_val:
                    lang = lang_val
                break
        return body.strip(), lang
    if fallback_lang is None and text.lower().startswith("language"):
        return "", None
    return text, fallback_lang


def _resolve_torch_device_and_dtype(device: str) -> tuple[str, Any]:
    import torch

    clean = (device or "auto").strip().lower()
    if clean == "auto":
        target = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        target = clean
    dtype = torch.float16 if target.startswith("cuda") else torch.float32
    return target, dtype


class Qwen3ASRService(BaseSTTService):
    """Local Speech-to-Text service backed by Qwen/Qwen3-ASR-0.6B-hf."""

    def __init__(
        self,
        model_id_or_path: str = "Qwen/Qwen3-ASR-0.6B-hf",
        device: str = "auto",
        default_language: str | None = None,
        max_new_tokens: int = 256,
        model: Any | None = None,
        processor: Any | None = None,
    ):
        self._model_id_or_path = model_id_or_path
        self._device_spec = device
        self._default_language = (default_language or "").strip() or None
        self._max_new_tokens = max(16, int(max_new_tokens))
        self._model = model
        self._processor = processor
        self._lock = threading.Lock()
        self._inference_lock = asyncio.Lock()

    def is_busy(self) -> bool:
        return self._inference_lock.locked()

    def _ensure_loaded(self) -> tuple[Any, Any]:
        if self._model is not None and self._processor is not None:
            return self._model, self._processor

        with self._lock:
            if self._model is None or self._processor is None:
                from transformers import (
                    Qwen3ASRForConditionalGeneration,
                    Qwen3ASRProcessor,
                )

                target_device, target_dtype = _resolve_torch_device_and_dtype(
                    self._device_spec
                )
                logger.info(
                    "Loading Qwen3-ASR model=%s device=%s",
                    self._model_id_or_path,
                    target_device,
                )
                self._processor = Qwen3ASRProcessor.from_pretrained(
                    self._model_id_or_path
                )
                loaded_model = Qwen3ASRForConditionalGeneration.from_pretrained(
                    self._model_id_or_path
                )
                loaded_model.to(device=target_device, dtype=target_dtype)
                loaded_model.eval()
                self._model = loaded_model
                logger.info("Qwen3-ASR model ready on %s", target_device)

        return self._model, self._processor

    async def warmup(self) -> None:
        await asyncio.to_thread(self._ensure_loaded)

    def _prepare_inputs(
        self,
        pcm_f32_bytes: bytes,
        sample_rate: int,
        language: str | None,
    ) -> tuple[Any, Any, Any, str | None] | None:
        audio = pcm_f32_bytes_to_16k_array(pcm_f32_bytes, sample_rate)
        if not is_speech_audibly_present(audio):
            return None

        model, processor = self._ensure_loaded()
        resolved_language = (language or "").strip() or self._default_language
        inputs = processor.apply_transcription_request(
            audio=audio,
            language=resolved_language,
        )

        model_device = getattr(model, "device", None)
        model_dtype = getattr(model, "dtype", None)
        if model_device is not None and hasattr(inputs, "to"):
            inputs = inputs.to(model_device)
        if model_dtype is not None and "input_features" in inputs:
            inputs["input_features"] = inputs["input_features"].to(model_dtype)
        return model, processor, inputs, resolved_language

    def _transcribe_sync(
        self,
        pcm_f32_bytes: bytes,
        sample_rate: int,
        language: str | None,
    ) -> TranscriptionResult:
        import torch

        prepared = self._prepare_inputs(pcm_f32_bytes, sample_rate, language)
        if prepared is None:
            return TranscriptionResult(text="", language=None, is_final=True)

        model, processor, inputs, resolved_language = prepared
        prompt_len = int(inputs["input_ids"].shape[1])
        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=self._max_new_tokens,
            )

        generated = outputs[0, prompt_len:]
        parsed = processor.decode(generated, return_format="parsed")
        if isinstance(parsed, list):
            parsed = parsed[0] if parsed else {}
        if not isinstance(parsed, dict):
            return TranscriptionResult(
                text=str(parsed or "").strip(),
                language=resolved_language,
                is_final=True,
            )

        return TranscriptionResult(
            text=str(parsed.get("transcription") or "").strip(),
            language=parsed.get("language") or resolved_language,
            is_final=True,
        )

    async def transcribe(
        self,
        pcm_f32_bytes: bytes,
        sample_rate: int = 16000,
        language: str | None = None,
    ) -> TranscriptionResult:
        async with self._inference_lock:
            return await asyncio.to_thread(
                self._transcribe_sync,
                pcm_f32_bytes,
                sample_rate,
                language,
            )

    async def transcribe_stream(
        self,
        pcm_f32_bytes: bytes,
        sample_rate: int = 16000,
        language: str | None = None,
    ) -> AsyncIterator[TranscriptionResult]:
        import torch
        from transformers import TextIteratorStreamer

        async with self._inference_lock:
            prepared = await asyncio.to_thread(
                self._prepare_inputs,
                pcm_f32_bytes,
                sample_rate,
                language,
            )
            if prepared is None:
                return

            model, processor, inputs, resolved_language = prepared
            tokenizer = getattr(processor, "tokenizer", None)
            if tokenizer is None:
                res = await asyncio.to_thread(
                    self._transcribe_sync,
                    pcm_f32_bytes,
                    sample_rate,
                    language,
                )
                if res.text:
                    yield res
                return

            streamer = TextIteratorStreamer(
                tokenizer,
                skip_prompt=True,
                skip_special_tokens=True,
            )
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue[str | Exception | None] = asyncio.Queue()

            def run_generation() -> None:
                try:
                    with torch.inference_mode():
                        model.generate(
                            **inputs,
                            max_new_tokens=self._max_new_tokens,
                            streamer=streamer,
                        )
                except Exception as exc:
                    if not loop.is_closed():
                        loop.call_soon_threadsafe(queue.put_nowait, exc)
                    try:
                        streamer.end()
                    except Exception:
                        pass

            def read_streamer() -> None:
                try:
                    for token_text in streamer:
                        if token_text and not loop.is_closed():
                            loop.call_soon_threadsafe(queue.put_nowait, token_text)
                except Exception as exc:
                    if not loop.is_closed():
                        loop.call_soon_threadsafe(queue.put_nowait, exc)
                finally:
                    if not loop.is_closed():
                        loop.call_soon_threadsafe(queue.put_nowait, None)

            gen_future = loop.run_in_executor(None, run_generation)
            stream_future = loop.run_in_executor(None, read_streamer)

            raw_accumulated = ""
            last_emitted_text = ""
            detected_lang = resolved_language
            finished = False
            while not finished:
                item = await queue.get()
                if item is None:
                    finished = True
                    break
                if isinstance(item, Exception):
                    raise item
                raw_accumulated += item
                clean_text, parsed_lang = _parse_asr_text(
                    raw_accumulated, resolved_language
                )
                if parsed_lang:
                    detected_lang = parsed_lang
                if clean_text and clean_text != last_emitted_text:
                    last_emitted_text = clean_text
                    yield TranscriptionResult(
                        text=clean_text,
                        language=detected_lang,
                        is_final=False,
                    )

            await asyncio.gather(gen_future, stream_future, return_exceptions=True)
            final_text, final_lang = _parse_asr_text(
                raw_accumulated, resolved_language
            )
            if final_text:
                yield TranscriptionResult(
                    text=final_text,
                    language=final_lang or detected_lang,
                    is_final=True,
                )
