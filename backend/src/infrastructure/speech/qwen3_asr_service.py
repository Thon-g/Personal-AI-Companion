import asyncio
import gc
import logging
import threading
from typing import Any, AsyncIterator

import numpy as np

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
    if target.startswith("cuda"):
        bf16_ok = (
            hasattr(torch.cuda, "is_bf16_supported")
            and torch.cuda.is_bf16_supported()
        )
        dtype = torch.bfloat16 if bf16_ok else torch.float16
    else:
        dtype = torch.float32
    return target, dtype


def _is_cuda_oom(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "out of memory" in msg or type(exc).__name__ == "OutOfMemoryError"


def _build_stopping_criteria(cancel_event: threading.Event | None) -> Any | None:
    if cancel_event is None:
        return None
    try:
        from transformers import StoppingCriteria, StoppingCriteriaList
    except Exception:
        return None

    class _CancelStoppingCriteria(StoppingCriteria):
        def __call__(self, _input_ids: Any, _scores: Any, **_kwargs: Any) -> bool:
            return cancel_event.is_set()

    return StoppingCriteriaList([_CancelStoppingCriteria()])


class Qwen3ASRService(BaseSTTService):
    """Local Speech-to-Text service backed by Qwen/Qwen3-ASR-0.6B-hf or 1.7B-hf."""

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
        self._model_lock = threading.Lock()
        self._inference_lock = asyncio.Lock()
        self._warmed_up = False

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
                    "Loading Qwen3-ASR model=%s device=%s dtype=%s",
                    self._model_id_or_path,
                    target_device,
                    target_dtype,
                )
                self._processor = Qwen3ASRProcessor.from_pretrained(
                    self._model_id_or_path
                )
                try:
                    loaded_model = Qwen3ASRForConditionalGeneration.from_pretrained(
                        self._model_id_or_path,
                        dtype=target_dtype,
                        low_cpu_mem_usage=True,
                    )
                except TypeError:
                    loaded_model = Qwen3ASRForConditionalGeneration.from_pretrained(
                        self._model_id_or_path,
                        torch_dtype=target_dtype,
                        low_cpu_mem_usage=True,
                    )
                loaded_model.to(device=target_device, dtype=target_dtype)
                loaded_model.eval()
                self._model = loaded_model
                logger.info("Qwen3-ASR model ready on %s (%s)", target_device, target_dtype)

        return self._model, self._processor

    def _clear_cuda_cache(self) -> None:
        try:
            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _can_fallback_to_cpu(self, model: Any) -> bool:
        if self._device_spec.strip().lower() not in {"", "auto"}:
            return False
        dev = str(getattr(model, "device", "cpu")).lower()
        return dev.startswith("cuda")

    def _move_model_to_cpu(self, model: Any) -> Any:
        import torch

        logger.warning(
            "CUDA out of memory while running Qwen3-ASR (%s); moving STT model to CPU.",
            self._model_id_or_path,
        )
        self._clear_cuda_cache()
        model.to(device="cpu", dtype=torch.float32)
        self._clear_cuda_cache()
        return model

    def _warmup_sync(self) -> None:
        self._ensure_loaded()
        if self._warmed_up:
            return
        try:
            t = np.arange(8000, dtype=np.float32) / 16000.0
            dummy_pcm = (np.sin(2.0 * np.pi * 440.0 * t) * 0.05).astype(np.float32).tobytes()
            self._transcribe_sync(dummy_pcm, 16000, self._default_language)
            self._warmed_up = True
            logger.info("Qwen3-ASR warmup inference completed (%s)", self._model_id_or_path)
        except Exception as exc:
            logger.warning("Qwen3-ASR warmup inference skipped: %s", exc)

    async def warmup(self) -> None:
        async with self._inference_lock:
            await asyncio.to_thread(self._warmup_sync)

    def _prepare_inputs_for_audio(
        self,
        audio: np.ndarray,
        language: str | None,
    ) -> tuple[Any, Any, Any, str | None] | None:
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

    def _prepare_inputs(
        self,
        pcm_f32_bytes: bytes,
        sample_rate: int,
        language: str | None,
    ) -> tuple[Any, Any, Any, str | None] | None:
        audio = pcm_f32_bytes_to_16k_array(pcm_f32_bytes, sample_rate)
        return self._prepare_inputs_for_audio(audio, language)

    def _generate_with_oom_recovery(
        self,
        model: Any,
        inputs: Any,
        *,
        streamer: Any | None = None,
        cancel_event: threading.Event | None = None,
    ) -> Any:
        import torch

        gen_kwargs: dict[str, Any] = {"max_new_tokens": self._max_new_tokens}
        if streamer is not None:
            gen_kwargs["streamer"] = streamer
        if getattr(model, "config", None) is not None:
            stopping = _build_stopping_criteria(cancel_event)
            if stopping is not None:
                gen_kwargs["stopping_criteria"] = stopping

        try:
            with torch.inference_mode():
                return model.generate(**inputs, **gen_kwargs)
        except Exception as exc:
            if not _is_cuda_oom(exc):
                raise
            logger.warning("Qwen3-ASR CUDA OOM, clearing cache and retrying: %s", exc)
            self._clear_cuda_cache()
            try:
                with torch.inference_mode():
                    return model.generate(**inputs, **gen_kwargs)
            except Exception as retry_exc:
                if not _is_cuda_oom(retry_exc) or not self._can_fallback_to_cpu(model):
                    raise retry_exc
                model = self._move_model_to_cpu(model)
                model_device = getattr(model, "device", "cpu")
                model_dtype = getattr(model, "dtype", torch.float32)
                if hasattr(inputs, "to"):
                    inputs = inputs.to(model_device)
                if "input_features" in inputs:
                    inputs["input_features"] = inputs["input_features"].to(model_dtype)
                with torch.inference_mode():
                    return model.generate(**inputs, **gen_kwargs)

    def _transcribe_sync(
        self,
        pcm_f32_bytes: bytes,
        sample_rate: int,
        language: str | None,
        cancel_event: threading.Event | None = None,
    ) -> TranscriptionResult:
        audio = pcm_f32_bytes_to_16k_array(pcm_f32_bytes, sample_rate)
        if not is_speech_audibly_present(audio):
            return TranscriptionResult(text="", language=None, is_final=True)

        with self._model_lock:
            if cancel_event is not None and cancel_event.is_set():
                return TranscriptionResult(text="", language=None, is_final=True)
            prepared = self._prepare_inputs_for_audio(audio, language)
            if prepared is None:
                return TranscriptionResult(text="", language=None, is_final=True)

            model, processor, inputs, resolved_language = prepared
            prompt_len = int(inputs["input_ids"].shape[1])
            outputs = self._generate_with_oom_recovery(
                model,
                inputs,
                cancel_event=cancel_event,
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
        cancel_event = threading.Event()
        async with self._inference_lock:
            try:
                return await asyncio.to_thread(
                    self._transcribe_sync,
                    pcm_f32_bytes,
                    sample_rate,
                    language,
                    cancel_event,
                )
            except BaseException:
                cancel_event.set()
                raise

    async def transcribe_stream(
        self,
        pcm_f32_bytes: bytes,
        sample_rate: int = 16000,
        language: str | None = None,
    ) -> AsyncIterator[TranscriptionResult]:
        from transformers import TextIteratorStreamer

        cancel_event = threading.Event()
        async with self._inference_lock:
            audio = pcm_f32_bytes_to_16k_array(pcm_f32_bytes, sample_rate)
            if not is_speech_audibly_present(audio):
                return

            with self._model_lock:
                prepared = self._prepare_inputs_for_audio(audio, language)
            if prepared is None:
                return

            model, processor, inputs, resolved_language = prepared
            tokenizer = getattr(processor, "tokenizer", None)
            if tokenizer is None:
                try:
                    res = await asyncio.to_thread(
                        self._transcribe_sync,
                        pcm_f32_bytes,
                        sample_rate,
                        language,
                        cancel_event,
                    )
                except BaseException:
                    cancel_event.set()
                    raise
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
                    with self._model_lock:
                        if cancel_event.is_set():
                            return
                        self._generate_with_oom_recovery(
                            model,
                            inputs,
                            streamer=streamer,
                            cancel_event=cancel_event,
                        )
                except Exception as exc:
                    if not loop.is_closed():
                        loop.call_soon_threadsafe(queue.put_nowait, exc)
                finally:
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
            try:
                while True:
                    item = await queue.get()
                    if item is None:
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
            finally:
                cancel_event.set()
                try:
                    streamer.end()
                except Exception:
                    pass
