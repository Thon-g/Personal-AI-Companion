import asyncio
from collections.abc import Callable
from contextlib import suppress
import inspect
import json
import logging
import threading
import time
from typing import Any, Literal
from uuid import uuid4

from aiortc import (
    MediaStreamTrack,
    RTCConfiguration,
    RTCIceServer,
    RTCPeerConnection,
    RTCSessionDescription,
)
import av
import numpy as np

from src.core.interfaces.speech import (
    BaseSTTService,
    BaseTTSService,
    BaseVADService,
    BaseVoiceReferenceCatalog,
)
from src.core.services.speech_text import StreamingSentenceChunker
from src.core.use_cases.agent_use_case import AgentUseCase
from src.core.use_cases.chat_session_use_case import ChatSessionUseCase
from src.domain.models.assistant import EmotionType, RelationshipTier
from src.domain.models.chat import ChatMessage, ChatRole
from src.domain.models.chat_session import ChatMessageMetadata
from src.domain.models.speech import (
    AudioChunk,
    TTSSynthesisRequest,
    VoiceEvent,
    VoiceReference,
    VoiceSessionConfig,
)
from src.infrastructure.realtime.audio_track import PCMStreamAudioTrack
from src.infrastructure.realtime.vad_segmenter import (
    SpeechUtteranceBuffer,
    VADStepResult,
    frame_to_clean_mono_flt,
)

logger = logging.getLogger(__name__)


class VoiceSession:
    """Coordinates one WebRTC peer connection's bidirectional audio and DataChannel turn state."""

    def __init__(
        self,
        session_id: str,
        pc: RTCPeerConnection,
        tts_track: PCMStreamAudioTrack,
        agent_factory: Callable[[str | None], AgentUseCase],
        stt_service: BaseSTTService,
        tts_service: BaseTTSService,
        vad_service: BaseVADService,
        voice_catalog: BaseVoiceReferenceCatalog,
        initial_config: VoiceSessionConfig,
        vad_threshold: float = 0.5,
        vad_min_silence_ms: int = 550,
        vad_speech_pad_ms: int = 180,
        vad_min_speech_ms: int = 300,
        vad_barge_in_frames: int = 4,
        stt_streaming: bool = True,
        stt_partial_interval_ms: int = 650,
        tts_first_clause_chars: int = 28,
        tts_min_sentence_chars: int = 20,
        chat_session_use_case: ChatSessionUseCase | None = None,
    ):
        self.session_id = session_id
        self.pc = pc
        self.tts_track = tts_track
        self._agent_factory = agent_factory
        self._stt_service = stt_service
        self._tts_service = tts_service
        self._vad_service = vad_service
        self._voice_catalog = voice_catalog
        self._chat_session_use_case = chat_session_use_case
        self._config = initial_config
        self._stt_streaming = bool(stt_streaming)
        self._tts_min_sentence_chars = max(1, int(tts_min_sentence_chars))
        self._tts_first_clause_chars = max(
            self._tts_min_sentence_chars, int(tts_first_clause_chars)
        )
        self._vad_lock = threading.Lock()

        self._utterance_buffer = SpeechUtteranceBuffer(
            vad_service=vad_service,
            threshold=vad_threshold,
            min_silence_ms=vad_min_silence_ms,
            speech_pad_ms=vad_speech_pad_ms,
            min_speech_ms=vad_min_speech_ms,
            barge_in_frames=vad_barge_in_frames,
            partial_interval_ms=stt_partial_interval_ms,
        )
        self._data_channel: Any | None = None
        self._generation_id = 0
        self._turn_task: asyncio.Task[None] | None = None
        self._partial_stt_task: asyncio.Task[None] | None = None
        self._mic_tasks: list[asyncio.Task[None]] = []
        self._transcribing = False
        self._closed = False

    def _is_assistant_active(self) -> bool:
        if self.tts_track.is_speaking():
            return True
        turn_busy = self._turn_task is not None and not self._turn_task.done()
        return turn_busy and not self._transcribing

    def _emit_event(self, event: VoiceEvent) -> None:
        dc = self._data_channel
        if dc is None or getattr(dc, "readyState", None) != "open":
            return
        try:
            dc.send(json.dumps(event.model_dump(), ensure_ascii=False))
        except Exception as exc:
            logger.debug("Failed to send DataChannel event [%s]: %s", self.session_id, exc)

    def _emit_vad_state(self, state: str, generation_id: int | None = None) -> None:
        self._emit_event(
            VoiceEvent(
                event="vad_state",
                generation_id=self._generation_id if generation_id is None else generation_id,
                data={"state": state},
            )
        )

    def attach_datachannel(self, channel: Any) -> None:
        self._data_channel = channel

        @channel.on("open")
        def on_open() -> None:
            self._emit_event(
                VoiceEvent(
                    event="session_ready",
                    generation_id=self._generation_id,
                    data={
                        "session_id": self.session_id,
                        "thread_id": self._config.thread_id,
                        "provider": self._config.provider,
                        "tts_enabled": self._config.tts_enabled,
                        "barge_in_enabled": self._config.barge_in_enabled,
                    },
                )
            )

        @channel.on("message")
        def on_message(raw_message: str | bytes) -> None:
            self._handle_client_message(raw_message)

        if getattr(channel, "readyState", None) == "open":
            on_open()

    def _handle_client_message(self, raw_message: str | bytes) -> None:
        text = (
            raw_message.decode("utf-8", errors="ignore")
            if isinstance(raw_message, (bytes, bytearray))
            else str(raw_message)
        )
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            return
        if not isinstance(payload, dict):
            return

        msg_type = str(payload.get("type") or "").strip().lower()
        if msg_type == "config":
            thread_id = str(payload.get("thread_id") or "").strip()
            if thread_id:
                self._config.thread_id = thread_id
            if "provider" in payload:
                provider = str(payload.get("provider") or "").strip().lower()
                self._config.provider = provider or None
            if "affection_points" in payload:
                raw_aff = payload.get("affection_points")
                self._config.affection_points = (
                    int(raw_aff) if raw_aff is not None else None
                )
            if "tts_enabled" in payload:
                self._config.tts_enabled = bool(payload["tts_enabled"])
                if not self._config.tts_enabled:
                    self.tts_track.clear()
                    self._emit_event(
                        VoiceEvent(
                            event="stop_audio",
                            generation_id=self._generation_id,
                            data={},
                        )
                    )
            if "barge_in_enabled" in payload:
                self._config.barge_in_enabled = bool(payload["barge_in_enabled"])
            if "language" in payload:
                lang = str(payload.get("language") or "").strip()
                self._config.language = lang or None
            return

        if msg_type in {"stop_audio", "barge_in"}:
            self._interrupt_active_turn(emit_stop=True)
            self._emit_vad_state("idle")
            return

        if msg_type == "user_message":
            content = str(payload.get("text") or "").strip()
            if content:
                self._start_turn(text=content)
            return

        if msg_type == "ping":
            self._emit_event(
                VoiceEvent(
                    event="session_ready",
                    generation_id=self._generation_id,
                    data={"session_id": self.session_id, "pong": True},
                )
            )

    def _interrupt_active_turn(self, emit_stop: bool = True) -> int:
        self._generation_id += 1
        self.tts_track.clear()
        if self._partial_stt_task is not None and not self._partial_stt_task.done():
            self._partial_stt_task.cancel()
        if self._turn_task is not None and not self._turn_task.done():
            self._turn_task.cancel()
        if emit_stop:
            self._emit_event(
                VoiceEvent(
                    event="stop_audio",
                    generation_id=self._generation_id,
                    data={},
                )
            )
        return self._generation_id

    def _start_turn(
        self,
        *,
        text: str | None = None,
        audio_pcm_f32: bytes | None = None,
    ) -> None:
        if self._closed:
            return
        gen_id = self._interrupt_active_turn(emit_stop=True)
        task = asyncio.create_task(
            self._run_turn(gen_id=gen_id, text=text, audio_pcm_f32=audio_pcm_f32)
        )
        task.add_done_callback(self._log_task_error)
        self._turn_task = task

    async def _tts_consumer(
        self,
        gen_id: int,
        queue: asyncio.Queue[str | None],
        state_ref: dict[str, Any],
    ) -> None:
        started_speaking = False
        prepared_queue: asyncio.Queue[
            tuple[
                asyncio.Queue[AudioChunk | Exception | None],
                EmotionType,
                RelationshipTier,
                VoiceReference | None,
            ]
            | None
        ] = asyncio.Queue(maxsize=2)
        synth_tasks: set[asyncio.Task[None]] = set()

        async def _synthesize_sentence(
            request: TTSSynthesisRequest,
            chunk_q: asyncio.Queue[AudioChunk | Exception | None],
        ) -> None:
            try:
                async for chunk in self._tts_service.synthesize_stream(request):
                    if gen_id != self._generation_id or self._closed:
                        break
                    await chunk_q.put(chunk)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                await chunk_q.put(exc)
            finally:
                await chunk_q.put(None)

        async def _prefetch_sentences() -> None:
            try:
                while gen_id == self._generation_id and not self._closed:
                    sentence = await queue.get()
                    if sentence is None:
                        break
                    if gen_id != self._generation_id or self._closed:
                        break

                    mood: EmotionType = state_ref["mood"]
                    tier: RelationshipTier = state_ref["tier"]
                    voice_ref: VoiceReference | None = state_ref["voice_ref"]
                    if voice_ref is None:
                        voice_ref = self._voice_catalog.select_reference(tier, mood)
                        state_ref["voice_ref"] = voice_ref

                    request = TTSSynthesisRequest(
                        text=sentence,
                        mood=mood,
                        relationship_tier=tier,
                        voice_reference=voice_ref,
                    )
                    chunk_q: asyncio.Queue[AudioChunk | Exception | None] = asyncio.Queue()
                    synth_task = asyncio.create_task(
                        _synthesize_sentence(request, chunk_q)
                    )
                    synth_tasks.add(synth_task)
                    synth_task.add_done_callback(synth_tasks.discard)
                    await prepared_queue.put((chunk_q, mood, tier, voice_ref))
            finally:
                await prepared_queue.put(None)

        prefetch_task = asyncio.create_task(_prefetch_sentences())
        try:
            while gen_id == self._generation_id and not self._closed:
                prepared = await prepared_queue.get()
                if prepared is None:
                    break
                chunk_q, mood, tier, voice_ref = prepared

                while True:
                    item = await chunk_q.get()
                    if item is None:
                        break
                    if isinstance(item, Exception):
                        raise item
                    if gen_id != self._generation_id or self._closed:
                        break
                    if not started_speaking:
                        started_speaking = True
                        if not state_ref.get("deferred_flushed"):
                            for pending_ev in state_ref.get("deferred_events", []):
                                self._emit_event(pending_ev)
                            state_ref["deferred_flushed"] = True
                        self._emit_event(
                            VoiceEvent(
                                event="tts_start",
                                generation_id=gen_id,
                                data={
                                    "voice_id": voice_ref.voice_id if voice_ref else None,
                                    "mood": mood.value,
                                    "relationship_tier": tier.value,
                                },
                            )
                        )
                        self._emit_vad_state("tts", gen_id)
                    self.tts_track.push_pcm_chunk(item.pcm_s16le, item.sample_rate)

            if gen_id == self._generation_id and not self._closed:
                self.tts_track.flush()
        finally:
            if not prefetch_task.done():
                prefetch_task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await prefetch_task
            for synth_task in list(synth_tasks):
                if not synth_task.done():
                    synth_task.cancel()
            for synth_task in list(synth_tasks):
                with suppress(asyncio.CancelledError, Exception):
                    await synth_task
            synth_tasks.clear()
            if started_speaking and gen_id == self._generation_id and not self._closed:
                self._emit_event(
                    VoiceEvent(event="tts_end", generation_id=gen_id, data={})
                )

    async def _run_turn(
        self,
        *,
        gen_id: int,
        text: str | None = None,
        audio_pcm_f32: bytes | None = None,
    ) -> None:
        tts_queue: asyncio.Queue[str | None] = asyncio.Queue()
        tts_task: asyncio.Task[None] | None = None
        state_ref: dict[str, Any] = {
            "mood": EmotionType.NEUTRAL,
            "tier": RelationshipTier.NEUTRAL,
            "voice_ref": None,
            "deferred_events": [],
            "deferred_flushed": False,
        }

        try:
            if audio_pcm_f32 is not None:
                self._transcribing = True
                try:
                    self._emit_vad_state("transcribing", gen_id)
                    user_text = ""
                    detected_language: str | None = None
                    if self._stt_streaming:
                        async for partial in self._stt_service.transcribe_stream(
                            audio_pcm_f32,
                            sample_rate=SpeechUtteranceBuffer.SAMPLE_RATE,
                            language=self._config.language,
                        ):
                            if gen_id != self._generation_id or self._closed:
                                return
                            clean_partial = partial.text.strip()
                            if clean_partial:
                                user_text = clean_partial
                                detected_language = partial.language
                                if not partial.is_final:
                                    self._emit_event(
                                        VoiceEvent(
                                            event="partial_transcript",
                                            generation_id=gen_id,
                                            data={
                                                "text": clean_partial,
                                                "language": detected_language,
                                            },
                                        )
                                    )
                    else:
                        asr = await self._stt_service.transcribe(
                            audio_pcm_f32,
                            sample_rate=SpeechUtteranceBuffer.SAMPLE_RATE,
                            language=self._config.language,
                        )
                        if gen_id != self._generation_id or self._closed:
                            return
                        user_text = asr.text.strip()
                        detected_language = asr.language
                finally:
                    self._transcribing = False

                if not user_text:
                    self._emit_vad_state("idle", gen_id)
                    return
                self._emit_event(
                    VoiceEvent(
                        event="transcript",
                        generation_id=gen_id,
                        data={"text": user_text, "language": detected_language},
                    )
                )
            else:
                user_text = (text or "").strip()
                if not user_text:
                    return

            self._emit_vad_state("thinking", gen_id)
            use_case = self._agent_factory(self._config.provider)
            chunker = StreamingSentenceChunker(
                min_sentence_chars=self._tts_min_sentence_chars,
                first_clause_chars=self._tts_first_clause_chars,
            )

            if self._config.tts_enabled:
                tts_task = asyncio.create_task(
                    self._tts_consumer(gen_id, tts_queue, state_ref)
                )

            done_payload: dict[str, Any] | None = None
            turn_source: Literal["voice", "text"] = (
                "voice" if audio_pcm_f32 is not None else "text"
            )
            turn_meta: dict[str, Any] = {
                "assistant_mood": "neutral",
                "user_emotion": "neutral",
                "emotion_intensity": 0.5,
                "affection_delta": 0,
                "affection_points": (
                    self._config.affection_points
                    if self._config.affection_points is not None
                    else 50
                ),
                "relationship_tier": "neutral",
                "animation": "",
                "tool_calls": [],
                "tool_results": [],
            }
            stream_kwargs: dict[str, Any] = {
                "messages": [ChatMessage(role=ChatRole.USER, content=user_text)],
                "thread_id": self._config.thread_id,
                "affection_points": self._config.affection_points,
            }
            if "persist_history" in inspect.signature(use_case.execute_stream).parameters:
                stream_kwargs["persist_history"] = False

            async for stream_event in use_case.execute_stream(**stream_kwargs):
                if gen_id != self._generation_id or self._closed:
                    break

                if stream_event.event == "emotion_update":
                    turn_meta["assistant_mood"] = str(
                        stream_event.data.get("assistant_mood", turn_meta["assistant_mood"])
                    )
                    turn_meta["user_emotion"] = str(
                        stream_event.data.get(
                            "user_emotion",
                            stream_event.data.get("emotion", turn_meta["user_emotion"]),
                        )
                    )
                    turn_meta["emotion_intensity"] = float(
                        stream_event.data.get(
                            "emotion_intensity", turn_meta["emotion_intensity"]
                        )
                    )
                    turn_meta["affection_delta"] = int(
                        stream_event.data.get(
                            "affection_delta", turn_meta["affection_delta"]
                        )
                    )
                    turn_meta["affection_points"] = int(
                        stream_event.data.get(
                            "affection_points", turn_meta["affection_points"]
                        )
                    )
                    turn_meta["relationship_tier"] = str(
                        stream_event.data.get(
                            "relationship_tier", turn_meta["relationship_tier"]
                        )
                    )
                    try:
                        state_ref["mood"] = EmotionType(
                            str(stream_event.data.get("assistant_mood", "neutral"))
                        )
                    except ValueError:
                        state_ref["mood"] = EmotionType.NEUTRAL
                    try:
                        state_ref["tier"] = RelationshipTier(
                            str(stream_event.data.get("relationship_tier", "neutral"))
                        )
                    except ValueError:
                        state_ref["tier"] = RelationshipTier.NEUTRAL
                    state_ref["voice_ref"] = self._voice_catalog.select_reference(
                        state_ref["tier"], state_ref["mood"]
                    )
                    emotion_ev = VoiceEvent(
                        event="emotion_update",
                        generation_id=gen_id,
                        data=stream_event.data,
                    )
                    face_ev = VoiceEvent(
                        event="facial_expression",
                        generation_id=gen_id,
                        data={
                            "assistant_mood": state_ref["mood"].value,
                            "user_emotion": stream_event.data.get("user_emotion")
                            or stream_event.data.get("emotion"),
                            "emotion_intensity": stream_event.data.get(
                                "emotion_intensity", 0.5
                            ),
                            "relationship_tier": state_ref["tier"].value,
                        },
                    )
                    if tts_task is not None and not state_ref["deferred_flushed"]:
                        state_ref["deferred_events"].extend((emotion_ev, face_ev))
                    else:
                        self._emit_event(emotion_ev)
                        self._emit_event(face_ev)
                elif stream_event.event == "play_animation":
                    turn_meta["animation"] = str(
                        stream_event.data.get("animation") or ""
                    )
                    anim_ev = VoiceEvent(
                        event="play_animation",
                        generation_id=gen_id,
                        data=stream_event.data,
                    )
                    if tts_task is not None and not state_ref["deferred_flushed"]:
                        state_ref["deferred_events"].append(anim_ev)
                    else:
                        self._emit_event(anim_ev)
                elif stream_event.event == "text_chunk":
                    delta = str(stream_event.data.get("content") or "")
                    self._emit_event(
                        VoiceEvent(
                            event="text_chunk",
                            generation_id=gen_id,
                            data=stream_event.data,
                        )
                    )
                    if tts_task is not None and delta:
                        for sentence in chunker.push(delta):
                            tts_queue.put_nowait(sentence)
                elif stream_event.event == "tool_call":
                    calls = stream_event.data.get("tools") or []
                    if isinstance(calls, list):
                        turn_meta["tool_calls"].extend(calls)
                    self._emit_event(
                        VoiceEvent(
                            event="tool_call",
                            generation_id=gen_id,
                            data=stream_event.data,
                        )
                    )
                elif stream_event.event == "tool_result":
                    turn_meta["tool_results"].append(dict(stream_event.data))
                    self._emit_event(
                        VoiceEvent(
                            event="tool_result",
                            generation_id=gen_id,
                            data=stream_event.data,
                        )
                    )
                elif stream_event.event == "done":
                    done_payload = stream_event.data
                else:
                    self._emit_event(
                        VoiceEvent(
                            event=stream_event.event,  # type: ignore[arg-type]
                            generation_id=gen_id,
                            data=stream_event.data,
                        )
                    )

            if gen_id != self._generation_id or self._closed:
                return

            if tts_task is not None:
                tail = chunker.flush()
                if tail:
                    tts_queue.put_nowait(tail)
                tts_queue.put_nowait(None)

            if done_payload is not None:
                if self._chat_session_use_case is not None:
                    assistant_text = str(done_payload.get("content") or "").strip()
                    if user_text and assistant_text:
                        tools_used = [
                            str(t)
                            for t in (done_payload.get("tools_used") or [])
                            if str(t).strip()
                        ]
                        resolved_meta = ChatMessageMetadata(
                            assistant_mood=str(
                                done_payload.get(
                                    "assistant_mood", turn_meta["assistant_mood"]
                                )
                            ),
                            user_emotion=turn_meta["user_emotion"],
                            emotion_intensity=turn_meta["emotion_intensity"],
                            affection_delta=turn_meta["affection_delta"],
                            affection_points=int(
                                done_payload.get(
                                    "affection_points", turn_meta["affection_points"]
                                )
                            ),
                            relationship_tier=str(
                                done_payload.get(
                                    "relationship_tier", turn_meta["relationship_tier"]
                                )
                            ),
                            animation=turn_meta["animation"],
                            tools_used=tools_used,
                            tool_calls=turn_meta["tool_calls"],
                            tool_results=turn_meta["tool_results"],
                            source=turn_source,
                            provider=self._config.provider or "",
                        )
                        try:
                            await self._chat_session_use_case.record_turn(
                                session_id=self._config.thread_id,
                                user_text=user_text,
                                assistant_text=assistant_text,
                                metadata=resolved_meta,
                            )
                        except Exception:
                            logger.exception(
                                "Failed to record voice turn for session=%s",
                                self._config.thread_id,
                            )
                emitted_done = dict(done_payload)
                emitted_done["tts_pending"] = tts_task is not None
                self._emit_event(
                    VoiceEvent(event="done", generation_id=gen_id, data=emitted_done)
                )

            if tts_task is not None:
                await tts_task
                if (
                    gen_id == self._generation_id
                    and not self._closed
                    and not state_ref["deferred_flushed"]
                ):
                    for pending_ev in state_ref["deferred_events"]:
                        self._emit_event(pending_ev)
                    state_ref["deferred_flushed"] = True
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("Voice turn failed [%s]: %s", self.session_id, exc)
            if gen_id == self._generation_id and not self._closed:
                self._emit_event(
                    VoiceEvent(
                        event="error",
                        generation_id=gen_id,
                        data={"message": str(exc)},
                    )
                )
        finally:
            self._transcribing = False
            if tts_task is not None and not tts_task.done():
                tts_task.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await tts_task
            if gen_id == self._generation_id and not self._closed:
                self._emit_vad_state("idle", gen_id)

    def start_mic_consumer(self, track: MediaStreamTrack) -> None:
        task = asyncio.create_task(self._consume_mic_track(track))
        task.add_done_callback(self._log_task_error)
        self._mic_tasks.append(task)

    async def _run_partial_stt(self, audio_pcm_f32: bytes, gen_id: int) -> None:
        try:
            asr = await self._stt_service.transcribe(
                audio_pcm_f32,
                sample_rate=SpeechUtteranceBuffer.SAMPLE_RATE,
                language=self._config.language,
            )
            if gen_id != self._generation_id or self._closed:
                return
            partial_text = asr.text.strip()
            if partial_text and self._utterance_buffer.is_speaking:
                self._emit_event(
                    VoiceEvent(
                        event="partial_transcript",
                        generation_id=gen_id,
                        data={"text": partial_text, "language": asr.language},
                    )
                )
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.warning("Interim partial STT skipped [%s]: %s", self.session_id, exc)

    def _schedule_partial_stt(self, audio_f32: Any) -> None:
        if not self._stt_streaming or self._closed:
            return
        if self._partial_stt_task is not None and not self._partial_stt_task.done():
            return
        is_busy_fn = getattr(self._stt_service, "is_busy", None)
        if callable(is_busy_fn) and is_busy_fn():
            return
        task = asyncio.create_task(
            self._run_partial_stt(audio_f32.tobytes(), self._generation_id)
        )
        task.add_done_callback(self._log_task_error)
        self._partial_stt_task = task

    def _step_utterance_buffer(
        self,
        samples_f32: np.ndarray,
        assistant_active: bool,
        barge_in_enabled: bool,
    ) -> VADStepResult:
        """Run CPU/ONNX Silero VAD segmentation off the asyncio event loop thread."""
        with self._vad_lock:
            return self._utterance_buffer.push_samples(
                samples_f32,
                assistant_active=assistant_active,
                barge_in_enabled=barge_in_enabled,
            )

    async def _consume_mic_track(self, track: MediaStreamTrack) -> None:
        resampler = av.AudioResampler(
            format="flt",
            layout="mono",
            rate=SpeechUtteranceBuffer.SAMPLE_RATE,
        )
        mic_chunks: list[np.ndarray] = []
        buffered_samples = 0
        try:
            while not self._closed:
                frame = await track.recv()
                clean = frame_to_clean_mono_flt(frame)
                for resampled in resampler.resample(clean):
                    samples = resampled.to_ndarray().reshape(-1)
                    if samples.size == 0:
                        continue
                    mic_chunks.append(samples)
                    buffered_samples += samples.size
                    if buffered_samples < SpeechUtteranceBuffer.WINDOW_SAMPLES:
                        continue

                    batch = (
                        np.concatenate(mic_chunks)
                        if len(mic_chunks) > 1
                        else mic_chunks[0]
                    )
                    mic_chunks.clear()
                    buffered_samples = 0
                    step = await asyncio.to_thread(
                        self._step_utterance_buffer,
                        batch,
                        self._is_assistant_active(),
                        self._config.barge_in_enabled,
                    )
                    if step.barge_in_triggered:
                        self._interrupt_active_turn(emit_stop=True)
                        self._emit_vad_state("barge_in")
                    elif step.speech_started:
                        self._emit_vad_state("speaking")
                    if step.utterance_f32 is not None:
                        if (
                            self._partial_stt_task is not None
                            and not self._partial_stt_task.done()
                        ):
                            self._partial_stt_task.cancel()
                        self._start_turn(audio_pcm_f32=step.utterance_f32.tobytes())
                    elif step.partial_audio_f32 is not None and not step.speech_ended:
                        self._schedule_partial_stt(step.partial_audio_f32)
                    elif step.speech_ended:
                        self._emit_vad_state("listening")
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.info("WebRTC mic consumer ended [%s]: %s", self.session_id, exc)

    @staticmethod
    def _log_task_error(task: asyncio.Task[Any]) -> None:
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.error("Unhandled voice session task error: %s", exc, exc_info=exc)

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._interrupt_active_turn(emit_stop=False)
        for task in self._mic_tasks:
            task.cancel()
        if self._turn_task is not None:
            with suppress(asyncio.CancelledError, Exception):
                await self._turn_task
        for task in self._mic_tasks:
            with suppress(asyncio.CancelledError, Exception):
                await task
        self._mic_tasks.clear()
        with self._vad_lock:
            self._utterance_buffer.reset()
        await self.pc.close()


class WebRTCVoiceManager:
    """Lifecycle and signaling registry for WebRTC full-duplex voice sessions."""

    def __init__(
        self,
        agent_factory: Callable[[str | None], AgentUseCase],
        stt_service: BaseSTTService,
        tts_service: BaseTTSService,
        vad_factory: Callable[[], BaseVADService],
        voice_catalog: BaseVoiceReferenceCatalog,
        stun_url: str = "stun:stun.l.google.com:19302",
        vad_threshold: float = 0.5,
        vad_min_silence_ms: int = 550,
        vad_speech_pad_ms: int = 180,
        vad_min_speech_ms: int = 300,
        vad_barge_in_frames: int = 4,
        stt_streaming: bool = True,
        stt_partial_interval_ms: int = 650,
        tts_first_clause_chars: int = 28,
        tts_min_sentence_chars: int = 20,
        tts_prebuffer_ms: int = 200,
        chat_session_use_case: ChatSessionUseCase | None = None,
    ):
        self._agent_factory = agent_factory
        self._stt_service = stt_service
        self._tts_service = tts_service
        self._vad_factory = vad_factory
        self._voice_catalog = voice_catalog
        self._chat_session_use_case = chat_session_use_case
        self._stun_url = (stun_url or "").strip()
        self._vad_threshold = vad_threshold
        self._vad_min_silence_ms = vad_min_silence_ms
        self._vad_speech_pad_ms = vad_speech_pad_ms
        self._vad_min_speech_ms = vad_min_speech_ms
        self._vad_barge_in_frames = vad_barge_in_frames
        self._stt_streaming = stt_streaming
        self._stt_partial_interval_ms = stt_partial_interval_ms
        self._tts_first_clause_chars = tts_first_clause_chars
        self._tts_min_sentence_chars = tts_min_sentence_chars
        self._tts_prebuffer_ms = tts_prebuffer_ms
        self._sessions: dict[str, VoiceSession] = {}

    @property
    def active_session_count(self) -> int:
        return len(self._sessions)

    async def handle_offer(
        self,
        *,
        sdp: str,
        sdp_type: str,
        session_id: str | None = None,
        session_config: VoiceSessionConfig | None = None,
    ) -> tuple[str, str, str]:
        resolved_id = (session_id or "").strip() or str(uuid4())
        await self.close_session(resolved_id)

        ice_servers = (
            [RTCIceServer(urls=[self._stun_url])] if self._stun_url else []
        )
        pc = RTCPeerConnection(configuration=RTCConfiguration(iceServers=ice_servers))
        tts_track = PCMStreamAudioTrack(prebuffer_ms=self._tts_prebuffer_ms)
        config = session_config or VoiceSessionConfig()

        session = VoiceSession(
            session_id=resolved_id,
            pc=pc,
            tts_track=tts_track,
            agent_factory=self._agent_factory,
            stt_service=self._stt_service,
            tts_service=self._tts_service,
            vad_service=self._vad_factory(),
            voice_catalog=self._voice_catalog,
            initial_config=config,
            vad_threshold=self._vad_threshold,
            vad_min_silence_ms=self._vad_min_silence_ms,
            vad_speech_pad_ms=self._vad_speech_pad_ms,
            vad_min_speech_ms=self._vad_min_speech_ms,
            vad_barge_in_frames=self._vad_barge_in_frames,
            stt_streaming=self._stt_streaming,
            stt_partial_interval_ms=self._stt_partial_interval_ms,
            tts_first_clause_chars=self._tts_first_clause_chars,
            tts_min_sentence_chars=self._tts_min_sentence_chars,
            chat_session_use_case=self._chat_session_use_case,
        )
        self._sessions[resolved_id] = session

        @pc.on("datachannel")
        def on_datachannel(channel: Any) -> None:
            session.attach_datachannel(channel)

        @pc.on("track")
        def on_track(track: MediaStreamTrack) -> None:
            if track.kind == "audio":
                session.start_mic_consumer(track)

        @pc.on("connectionstatechange")
        async def on_connection_state_change() -> None:
            if pc.connectionState in {"failed", "closed"}:
                await self.close_session(resolved_id)

        await pc.setRemoteDescription(RTCSessionDescription(sdp=sdp, type=sdp_type))
        pc.addTrack(tts_track)
        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)

        deadline = time.monotonic() + 0.8
        while pc.iceGatheringState != "complete" and time.monotonic() < deadline:
            await asyncio.sleep(0.02)

        return resolved_id, pc.localDescription.sdp, pc.localDescription.type

    def get_session(self, session_id: str) -> VoiceSession | None:
        return self._sessions.get(session_id)

    async def close_session(self, session_id: str) -> bool:
        session = self._sessions.pop(session_id, None)
        if session is None:
            return False
        await session.close()
        return True

    async def close_all(self) -> None:
        for sid in list(self._sessions.keys()):
            await self.close_session(sid)
