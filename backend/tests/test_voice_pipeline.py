import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import httpx
from aiortc import RTCPeerConnection, RTCSessionDescription

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from src.core.interfaces.speech import BaseSTTService, BaseTTSService, BaseVADService
from src.core.services.speech_text import StreamingSentenceChunker, sanitize_speech_text
from src.di.container import get_voice_manager, get_voice_reference_catalog
from src.domain.models.assistant import AgentStreamEvent, EmotionType, RelationshipTier
from src.domain.models.speech import (
    AudioChunk,
    TTSSynthesisRequest,
    TranscriptionResult,
    VoiceReference,
)
from src.infrastructure.realtime.audio_track import PCMStreamAudioTrack
from src.infrastructure.realtime.vad_segmenter import SpeechUtteranceBuffer
from src.infrastructure.realtime.webrtc_voice_manager import WebRTCVoiceManager
from src.infrastructure.speech.folder_voice_reference_catalog import (
    FolderVoiceReferenceCatalog,
)
from src.infrastructure.speech.qwen3_asr_service import Qwen3ASRService
from src.infrastructure.speech.silero_vad_service import SileroVADService
from src.infrastructure.speech.audio_utils import StatefulPCMResampler
from src.infrastructure.speech.vieneu_tts_service import VieNeuTTSService
from src.main import app


class FakeThresholdVAD(BaseVADService):
    def speech_probability(self, pcm_f32_bytes: bytes, sample_rate: int = 16000) -> float:
        arr = np.frombuffer(pcm_f32_bytes, dtype=np.float32)
        if arr.size == 0:
            return 0.0
        rms = float(np.sqrt(np.mean(arr * arr)))
        return 0.9 if rms >= 0.05 else 0.05


class FakeSTTService(BaseSTTService):
    async def transcribe(
        self,
        pcm_f32_bytes: bytes,
        sample_rate: int = 16000,
        language: str | None = None,
    ) -> TranscriptionResult:
        return TranscriptionResult(text="Xin chao Sora", language="Vietnamese")


class FakeTTSService(BaseTTSService):
    def __init__(self) -> None:
        self.requests: list[TTSSynthesisRequest] = []

    async def synthesize_stream(self, request: TTSSynthesisRequest):
        self.requests.append(request)
        samples = np.full(1920, 1000, dtype=np.int16)
        yield AudioChunk(pcm_s16le=samples.tobytes(), sample_rate=48000, channels=1)


class FakeAgentUseCase:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def execute_stream(
        self,
        messages,
        thread_id: str = "default",
        affection_points: int | None = None,
    ):
        self.calls.append(
            {
                "text": messages[0].content,
                "thread_id": thread_id,
                "affection_points": affection_points,
            }
        )
        yield AgentStreamEvent(
            event="emotion_update",
            data={
                "emotion": "happy",
                "user_emotion": "happy",
                "assistant_mood": "happy",
                "emotion_intensity": 0.85,
                "affection_delta": 2,
                "affection_points": 62,
                "relationship_tier": "warm",
                "response_style": "friendly",
                "animation_cooldown_remaining": 0,
            },
        )
        yield AgentStreamEvent(
            event="play_animation",
            data={"animation": "POS/Happy.fbx"},
        )
        yield AgentStreamEvent(
            event="text_chunk",
            data={"content": "Chào bạn! "},
        )
        yield AgentStreamEvent(
            event="text_chunk",
            data={"content": "Hôm nay mình rất vui được nói chuyện với bạn."},
        )
        yield AgentStreamEvent(
            event="done",
            data={
                "thread_id": thread_id,
                "content": "Chào bạn! Hôm nay mình rất vui được nói chuyện với bạn.",
                "assistant_mood": "happy",
                "affection_points": 62,
                "relationship_tier": "warm",
            },
        )


class TestSpeechUtilsAndCatalog(unittest.TestCase):
    def test_sanitize_and_streaming_sentence_chunker(self):
        cleaned = sanitize_speech_text(
            "<think>internal plan</think>**Chào bạn**! Xem tại https://example.com nhé"
        )
        self.assertEqual(cleaned, "Chào bạn! Xem tại nhé")

        chunker = StreamingSentenceChunker(
            min_sentence_chars=6, soft_clause_chars=24, hard_max_chars=80
        )
        out1 = chunker.push("<think>suy nghĩ")
        out2 = chunker.push(" xong</think>Pi xấp xỉ 3.14 nhé. ")
        out3 = chunker.push("Câu thứ hai! Phần cuối")
        tail = chunker.flush()

        self.assertEqual(out1, [])
        self.assertEqual(out2, ["Pi xấp xỉ 3.14 nhé."])
        self.assertEqual(out3, ["Câu thứ hai!"])
        self.assertEqual(tail, "Phần cuối")

        fast_chunker = StreamingSentenceChunker(
            min_sentence_chars=6,
            soft_clause_chars=64,
            hard_max_chars=120,
            first_clause_chars=16,
        )
        first = fast_chunker.push("Chào buổi sáng nhé, ")
        second = fast_chunker.push("hôm nay trời rất đẹp, ")
        rest = fast_chunker.flush()
        self.assertEqual(first, ["Chào buổi sáng nhé,"])
        self.assertEqual(second, [])
        self.assertEqual(rest, "hôm nay trời rất đẹp,")

    def test_streaming_sentence_chunker_merges_short_lead_fragment(self):
        chunker = StreamingSentenceChunker(
            min_sentence_chars=20,
            soft_clause_chars=64,
            hard_max_chars=160,
            first_clause_chars=28,
        )
        p1 = chunker.push("Sao lại cứ ê. ")
        p2 = chunker.push("Cậu thích gọi trống không thế à")
        tail = chunker.flush()
        self.assertEqual(p1, [])
        self.assertEqual(p2, [])
        self.assertEqual(tail, "Sao lại cứ ê. Cậu thích gọi trống không thế à")

        short_chunker = StreamingSentenceChunker()
        self.assertEqual(short_chunker.push("Chào bạn!"), [])
        self.assertEqual(short_chunker.flush(), "Chào bạn!")

    def test_stateful_pcm_resampler_preserves_continuity(self):
        t = np.arange(4800, dtype=np.float32) / 24000.0
        tone = (np.sin(2 * np.pi * 440.0 * t) * 0.4).astype(np.float32)

        resampler = StatefulPCMResampler(target_sample_rate=48000)
        parts: list[np.ndarray] = []
        for idx in range(0, tone.size, 600):
            pcm_bytes = resampler.process_float32(tone[idx : idx + 600], 24000, last=False)
            if pcm_bytes:
                parts.append(np.frombuffer(pcm_bytes, dtype="<i2"))
        tail_bytes = resampler.flush()
        if tail_bytes:
            parts.append(np.frombuffer(tail_bytes, dtype="<i2"))

        joined = np.concatenate(parts)
        self.assertAlmostEqual(joined.size, tone.size * 2, delta=16)
        diffs = np.abs(np.diff(joined.astype(np.int32)))
        self.assertLess(int(np.max(diffs)), 2500)

    def test_folder_voice_reference_catalog_priority(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rel, transcript in [
                ("cold/sample.wav", "Giong lanh lung"),
                ("neutral/sample.wav", "Giong trung tinh"),
                ("warm/happy/cheer.wav", "Giong vui ve than thiet"),
                ("sad/down.mp3", "Giong buon ba"),
            ]:
                audio_path = root / rel
                audio_path.parent.mkdir(parents=True, exist_ok=True)
                audio_path.write_bytes(b"RIFF0000")
                audio_path.with_suffix(".txt").write_text(transcript, encoding="utf-8")

            catalog = FolderVoiceReferenceCatalog(root)
            refs = catalog.list_references()
            self.assertEqual(len(refs), 4)

            happy_warm = catalog.select_reference(RelationshipTier.WARM, EmotionType.HAPPY)
            self.assertIsNotNone(happy_warm)
            self.assertEqual(happy_warm.transcript, "Giong vui ve than thiet")

            sad_warm = catalog.select_reference(RelationshipTier.WARM, EmotionType.SAD)
            self.assertIsNotNone(sad_warm)
            self.assertEqual(sad_warm.mood, "sad")

            cold_neutral = catalog.select_reference(RelationshipTier.COLD, EmotionType.NEUTRAL)
            self.assertIsNotNone(cold_neutral)
            self.assertEqual(cold_neutral.relationship_tier, "cold")

    def test_missing_voice_refs_dir_returns_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "does_not_exist"
            catalog = FolderVoiceReferenceCatalog(missing)
            self.assertEqual(catalog.list_references(), [])
            self.assertIsNone(
                catalog.select_reference(RelationshipTier.NEUTRAL, EmotionType.NEUTRAL)
            )


class TestSpeechAdaptersAndVAD(unittest.IsolatedAsyncioTestCase):
    async def test_qwen3_asr_service_with_mocked_model(self):
        import torch

        class FakeBatch(dict):
            def to(self, device):
                return self

        class FakeProcessor:
            def __init__(self):
                self.seen_lang = None

            def apply_transcription_request(self, audio, language=None):
                self.seen_lang = language
                return FakeBatch(
                    input_ids=torch.tensor([[1, 2, 3]]),
                    input_features=torch.zeros((1, 4, 8), dtype=torch.float32),
                )

            def decode(self, tokens, return_format="parsed"):
                return {"language": "Vietnamese", "transcription": "Xin chào mọi người"}

        class FakeModel:
            device = torch.device("cpu")
            dtype = torch.float32

            def generate(self, **kwargs):
                return torch.tensor([[1, 2, 3, 10, 11]])

        svc = Qwen3ASRService(
            model=FakeModel(),
            processor=FakeProcessor(),
            default_language="Vietnamese",
        )
        tone = (np.sin(np.linspace(0, 20, 3200)) * 0.25).astype(np.float32)
        res = await svc.transcribe(tone.tobytes(), sample_rate=16000)
        self.assertEqual(res.text, "Xin chào mọi người")
        self.assertEqual(res.language, "Vietnamese")

        silent = np.zeros(3200, dtype=np.float32)
        silent_res = await svc.transcribe(silent.tobytes(), sample_rate=16000)
        self.assertEqual(silent_res.text, "")

    async def test_qwen3_asr_transcribe_stream_emits_partial_and_final(self):
        import torch

        class FakeBatch(dict):
            def to(self, device):
                return self

        class FakeTokenizer:
            def decode(self, token_ids, **_kwargs):
                mapping = {10: "language ", 11: "Vietnamese<asr_text>", 12: "Chào ", 13: "bạn"}
                return "".join(mapping.get(int(t), "") for t in token_ids)

        class FakeProcessor:
            tokenizer = FakeTokenizer()

            def apply_transcription_request(self, audio, language=None):
                return FakeBatch(
                    input_ids=torch.tensor([[1, 2]]),
                    input_features=torch.zeros((1, 4, 8), dtype=torch.float32),
                )

            def decode(self, tokens, return_format="parsed"):
                return {"language": "Vietnamese", "transcription": "Chào bạn"}

        class FakeStreamingModel:
            device = torch.device("cpu")
            dtype = torch.float32

            def generate(self, **kwargs):
                streamer = kwargs.get("streamer")
                if streamer is not None:
                    streamer.put(torch.tensor([[1, 2]]))
                    streamer.put(torch.tensor([10]))
                    streamer.put(torch.tensor([11]))
                    streamer.put(torch.tensor([12]))
                    streamer.put(torch.tensor([13]))
                    streamer.end()
                return torch.tensor([[1, 2, 10, 11, 12, 13]])

        svc = Qwen3ASRService(model=FakeStreamingModel(), processor=FakeProcessor())
        tone = (np.sin(np.linspace(0, 20, 3200)) * 0.25).astype(np.float32)
        streamed = [
            item async for item in svc.transcribe_stream(tone.tobytes(), sample_rate=16000)
        ]
        self.assertGreaterEqual(len(streamed), 2)
        self.assertFalse(streamed[0].is_final)
        self.assertTrue(streamed[-1].is_final)
        self.assertEqual(streamed[-1].text, "Chào bạn")
        self.assertEqual(streamed[-1].language, "Vietnamese")

    async def test_qwen3_asr_warmup_and_serialized_cancel(self):
        import threading
        import time
        import torch

        class FakeBatch(dict):
            def to(self, device):
                return self

        class FakeTokenizer:
            def decode(self, token_ids, **_kwargs):
                mapping = {10: "Xin chào"}
                return "".join(mapping.get(int(t), "") for t in token_ids)

        class FakeProcessor:
            tokenizer = FakeTokenizer()

            def apply_transcription_request(self, audio, language=None):
                return FakeBatch(
                    input_ids=torch.tensor([[1, 2]]),
                    input_features=torch.zeros((1, 4, 8), dtype=torch.float32),
                )

            def decode(self, tokens, return_format="parsed"):
                return {"language": "vi", "transcription": "Xin chào"}

        class ExclusiveModel:
            device = torch.device("cpu")
            dtype = torch.float32

            def __init__(self):
                self._active = 0
                self._guard = threading.Lock()
                self.overlap_detected = False
                self.call_count = 0

            def generate(self, **kwargs):
                with self._guard:
                    self._active += 1
                    self.call_count += 1
                    if self._active > 1:
                        self.overlap_detected = True
                try:
                    time.sleep(0.08)
                    streamer = kwargs.get("streamer")
                    if streamer is not None:
                        streamer.put(torch.tensor([[1, 2]]))
                        streamer.put(torch.tensor([10]))
                        streamer.end()
                    return torch.tensor([[1, 2, 10]])
                finally:
                    with self._guard:
                        self._active -= 1

        model = ExclusiveModel()
        svc = Qwen3ASRService(model=model, processor=FakeProcessor(), default_language="vi")
        await svc.warmup()
        self.assertEqual(model.call_count, 1)

        tone = (np.sin(np.linspace(0, 20, 3200)) * 0.25).astype(np.float32)
        partial_task = asyncio.create_task(svc.transcribe(tone.tobytes(), sample_rate=16000))
        await asyncio.sleep(0.02)
        partial_task.cancel()

        streamed = [
            item async for item in svc.transcribe_stream(tone.tobytes(), sample_rate=16000)
        ]
        await asyncio.gather(partial_task, return_exceptions=True)

        self.assertFalse(model.overlap_detected)
        self.assertTrue(streamed)
        self.assertEqual(streamed[-1].text, "Xin chào")

    async def test_vieneu_tts_service_cloning_and_streaming(self):
        class FakeEngine:
            sample_rate = 48000

            def __init__(self):
                self.calls = []

            def infer_stream(self, text, ref_audio=None, voice=None):
                self.calls.append({"text": text, "ref_audio": ref_audio, "voice": voice})
                yield np.full(960, 0.2, dtype=np.float32)
                yield np.full(960, -0.2, dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            ref_wav = Path(tmp) / "warm.wav"
            ref_wav.write_bytes(b"RIFF0000")
            fake_engine = FakeEngine()
            svc = VieNeuTTSService(preset_voice="Trúc Ly", engine=fake_engine)

            req_clone = TTSSynthesisRequest(
                text="**Xin chào** bạn nhé!",
                mood=EmotionType.HAPPY,
                relationship_tier=RelationshipTier.WARM,
                voice_reference=VoiceReference(
                    audio_path=str(ref_wav),
                    transcript="Hello",
                    mood="happy",
                    relationship_tier="warm",
                ),
            )
            chunks = [c async for c in svc.synthesize_stream(req_clone)]
            self.assertEqual(len(chunks), 2)
            self.assertEqual(chunks[0].sample_rate, 48000)
            self.assertEqual(fake_engine.calls[0]["ref_audio"], str(ref_wav))
            self.assertIsNone(fake_engine.calls[0]["voice"])

            req_preset = TTSSynthesisRequest(text="Alo")
            _ = [c async for c in svc.synthesize_stream(req_preset)]
            self.assertEqual(fake_engine.calls[1]["voice"], "Trúc Ly")
            self.assertIsNone(fake_engine.calls[1]["ref_audio"])

    async def test_vieneu_tts_service_sentence_infer_mode_and_streaming_flag(self):
        class DualEngine:
            sample_rate = 24000

            def __init__(self):
                self.infer_calls = []
                self.stream_calls = []

            def infer(self, text, ref_audio=None, voice=None):
                self.infer_calls.append(text)
                t = np.arange(2400, dtype=np.float32) / 24000.0
                return (np.sin(2 * np.pi * 330.0 * t) * 0.3).astype(np.float32)

            def infer_stream(self, text, ref_audio=None, voice=None):
                self.stream_calls.append(text)
                t = np.arange(2400, dtype=np.float32) / 24000.0
                wav = (np.sin(2 * np.pi * 330.0 * t) * 0.3).astype(np.float32)
                yield wav[:1200]
                yield wav[1200:]

        dual = DualEngine()
        infer_svc = VieNeuTTSService(preset_voice="Trúc Ly", streaming=False, engine=dual)
        chunks_infer = [
            c async for c in infer_svc.synthesize_stream(TTSSynthesisRequest(text="Xin chào cậu nhé"))
        ]
        self.assertEqual(dual.infer_calls, ["Xin chào cậu nhé"])
        self.assertEqual(dual.stream_calls, [])
        total_samples_infer = sum(len(c.pcm_s16le) // 2 for c in chunks_infer)
        self.assertAlmostEqual(total_samples_infer, 4800, delta=16)

        stream_svc = VieNeuTTSService(preset_voice="Trúc Ly", streaming=True, engine=dual)
        chunks_stream = [
            c async for c in stream_svc.synthesize_stream(TTSSynthesisRequest(text="Đọc nối tiếp nào"))
        ]
        self.assertEqual(dual.stream_calls, ["Đọc nối tiếp nào"])
        total_samples_stream = sum(len(c.pcm_s16le) // 2 for c in chunks_stream)
        self.assertAlmostEqual(total_samples_stream, 4800, delta=16)

    async def test_silero_vad_onnx_real_inference(self):
        vad = SileroVADService()
        await vad.warmup()
        silence = np.zeros(512, dtype=np.float32)
        prob = vad.speech_probability(silence.tobytes(), sample_rate=16000)
        self.assertLess(prob, 0.25)

    def test_speech_utterance_buffer_segmentation_and_barge_in(self):
        seg = SpeechUtteranceBuffer(
            vad_service=FakeThresholdVAD(),
            threshold=0.5,
            min_silence_ms=96,
            speech_pad_ms=64,
            min_speech_ms=128,
            barge_in_frames=3,
        )
        speech_win = np.full(512, 0.2, dtype=np.float32)
        quiet_win = np.zeros(512, dtype=np.float32)

        res = seg.push_samples(
            np.concatenate([speech_win] * 6),
            assistant_active=False,
        )
        self.assertTrue(res.speech_started)
        self.assertFalse(res.barge_in_triggered)

        res_end = seg.push_samples(
            np.concatenate([quiet_win] * 4),
            assistant_active=False,
        )
        self.assertTrue(res_end.speech_ended)
        self.assertIsNotNone(res_end.utterance_f32)
        self.assertGreaterEqual(res_end.utterance_f32.size, 512 * 6)

        res_barge = seg.push_samples(
            np.concatenate([speech_win] * 4),
            assistant_active=True,
            barge_in_enabled=True,
        )
        self.assertTrue(res_barge.barge_in_triggered)
        self.assertTrue(res_barge.speech_started)

    def test_pcm_stream_audio_track_tail_carry(self):
        track = PCMStreamAudioTrack(prebuffer_ms=0)
        p1 = np.ones(500, dtype=np.int16).tobytes()
        p2 = np.ones(600, dtype=np.int16).tobytes()
        self.assertEqual(track.push_pcm_chunk(p1, 48000), 0)
        self.assertEqual(track.push_pcm_chunk(p2, 48000), 1)
        self.assertEqual(track.flush(), 1)
        self.assertTrue(track.is_speaking())
        track.clear()
        self.assertFalse(track.is_speaking())

    async def test_pcm_stream_audio_track_prebuffer_and_short_flush(self):
        track = PCMStreamAudioTrack(prebuffer_ms=160)
        self.assertEqual(track.prebuffer_frames, 8)
        self.assertTrue(track.is_buffering)

        chunk4 = np.full(960 * 4, 1500, dtype=np.int16).tobytes()
        self.assertEqual(track.push_pcm_chunk(chunk4, 48000), 4)
        self.assertTrue(track.is_buffering)

        pre_frame = await track.recv()
        pre_arr = pre_frame.to_ndarray().reshape(-1)
        self.assertTrue(np.all(pre_arr == 0))
        self.assertEqual(track.mid_utterance_underruns, 0)

        chunk5 = np.full(960 * 5, 2200, dtype=np.int16).tobytes()
        self.assertEqual(track.push_pcm_chunk(chunk5, 48000), 5)
        self.assertFalse(track.is_buffering)

        track.flush()
        received_peaks = []
        for _ in range(9):
            frame = await track.recv()
            arr = frame.to_ndarray().reshape(-1)
            received_peaks.append(int(arr[0]))
        self.assertEqual(received_peaks[:4], [1500] * 4)
        self.assertEqual(received_peaks[4:], [2200] * 5)
        self.assertEqual(track.mid_utterance_underruns, 0)

        short_track = PCMStreamAudioTrack(prebuffer_ms=200)
        short_chunk = np.full(960 * 2, 900, dtype=np.int16).tobytes()
        short_track.push_pcm_chunk(short_chunk, 48000)
        self.assertTrue(short_track.is_buffering)
        short_track.flush()
        self.assertFalse(short_track.is_buffering)
        f1 = await short_track.recv()
        f2 = await short_track.recv()
        self.assertEqual(int(f1.to_ndarray().reshape(-1)[0]), 900)
        self.assertEqual(int(f2.to_ndarray().reshape(-1)[0]), 900)


class TestWebRTCVoiceRoutesAndSession(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.catalog = FolderVoiceReferenceCatalog(self.temp_dir.name)
        self.agent = FakeAgentUseCase()
        self.tts = FakeTTSService()
        self.manager = WebRTCVoiceManager(
            agent_factory=lambda _provider: self.agent,
            stt_service=FakeSTTService(),
            tts_service=self.tts,
            vad_factory=lambda: FakeThresholdVAD(),
            voice_catalog=self.catalog,
            stun_url="",
        )
        app.dependency_overrides[get_voice_manager] = lambda: self.manager
        app.dependency_overrides[get_voice_reference_catalog] = lambda: self.catalog

    async def asyncTearDown(self):
        await self.manager.close_all()
        app.dependency_overrides.clear()
        self.temp_dir.cleanup()

    async def test_voice_status_and_webrtc_datachannel_roundtrip(self):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            status_resp = await client.get("/api/voice/status")
            self.assertEqual(status_resp.status_code, 200)
            self.assertIn("stt_provider", status_resp.json())

            pc = RTCPeerConnection()
            dc = pc.createDataChannel("events")
            pc.addTransceiver("audio", direction="sendrecv")

            received_events: list[dict] = []
            done_event = asyncio.Event()
            open_event = asyncio.Event()

            @dc.on("open")
            def on_open():
                open_event.set()

            @dc.on("message")
            def on_message(raw):
                parsed = json.loads(raw)
                received_events.append(parsed)
                if parsed.get("event") == "tts_end":
                    done_event.set()

            offer = await pc.createOffer()
            await pc.setLocalDescription(offer)

            offer_resp = await client.post(
                "/api/voice/offer",
                json={
                    "sdp": pc.localDescription.sdp,
                    "type": pc.localDescription.type,
                    "thread_id": "voice-thread-1",
                    "tts_enabled": True,
                    "barge_in_enabled": True,
                },
            )
            self.assertEqual(offer_resp.status_code, 200)
            answer = offer_resp.json()
            session_id = answer["session_id"]

            await pc.setRemoteDescription(
                RTCSessionDescription(sdp=answer["sdp"], type=answer["type"])
            )

            await asyncio.wait_for(open_event.wait(), timeout=5.0)
            dc.send(json.dumps({"type": "user_message", "text": "Chào Sora nhé"}))
            await asyncio.wait_for(done_event.wait(), timeout=5.0)

            event_names = [e["event"] for e in received_events]
            self.assertIn("session_ready", event_names)
            self.assertIn("emotion_update", event_names)
            self.assertIn("facial_expression", event_names)
            self.assertIn("play_animation", event_names)
            self.assertIn("text_chunk", event_names)
            self.assertIn("tts_start", event_names)
            self.assertIn("done", event_names)
            self.assertIn("tts_end", event_names)
            self.assertEqual(self.agent.calls[0]["thread_id"], "voice-thread-1")
            self.assertGreaterEqual(len(self.tts.requests), 1)
            self.assertEqual(self.manager.active_session_count, 1)

            del_resp = await client.delete(f"/api/voice/sessions/{session_id}")
            self.assertEqual(del_resp.status_code, 200)
            self.assertTrue(del_resp.json()["closed"])
            self.assertEqual(self.manager.active_session_count, 0)
            await pc.close()

    async def test_voice_barge_in_interrupts_active_turn(self):
        class SlowAgent:
            async def execute_stream(self, messages, thread_id="default", affection_points=None):
                yield AgentStreamEvent(
                    event="emotion_update",
                    data={
                        "emotion": "neutral",
                        "user_emotion": "neutral",
                        "assistant_mood": "neutral",
                        "emotion_intensity": 0.5,
                        "affection_delta": 0,
                        "affection_points": 50,
                        "relationship_tier": "neutral",
                        "response_style": "neutral_polite",
                        "animation_cooldown_remaining": 0,
                    },
                )
                yield AgentStreamEvent(
                    event="text_chunk",
                    data={"content": "Đây là câu trả lời rất dài đang phát."},
                )
                await asyncio.sleep(3.0)
                yield AgentStreamEvent(
                    event="done",
                    data={
                        "thread_id": thread_id,
                        "content": "Đây là câu trả lời rất dài đang phát.",
                        "assistant_mood": "neutral",
                        "affection_points": 50,
                        "relationship_tier": "neutral",
                    },
                )

        slow_manager = WebRTCVoiceManager(
            agent_factory=lambda _provider: SlowAgent(),
            stt_service=FakeSTTService(),
            tts_service=self.tts,
            vad_factory=lambda: FakeThresholdVAD(),
            voice_catalog=self.catalog,
            stun_url="",
        )
        app.dependency_overrides[get_voice_manager] = lambda: slow_manager
        transport = httpx.ASGITransport(app=app)
        try:
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as client:
                pc = RTCPeerConnection()
                dc = pc.createDataChannel("events")
                pc.addTransceiver("audio", direction="sendrecv")

                open_event = asyncio.Event()
                tts_started = asyncio.Event()
                stopped_event = asyncio.Event()

                @dc.on("open")
                def on_open():
                    open_event.set()

                @dc.on("message")
                def on_message(raw):
                    parsed = json.loads(raw)
                    ev = parsed.get("event")
                    if ev == "tts_start":
                        tts_started.set()
                    elif ev == "stop_audio" and parsed.get("generation_id", 0) >= 2:
                        stopped_event.set()

                offer = await pc.createOffer()
                await pc.setLocalDescription(offer)
                resp = await client.post(
                    "/api/voice/offer",
                    json={
                        "sdp": pc.localDescription.sdp,
                        "type": pc.localDescription.type,
                    },
                )
                answer = resp.json()
                await pc.setRemoteDescription(
                    RTCSessionDescription(sdp=answer["sdp"], type=answer["type"])
                )
                await asyncio.wait_for(open_event.wait(), timeout=5.0)
                dc.send(json.dumps({"type": "user_message", "text": "Nói dài đi"}))
                await asyncio.wait_for(tts_started.wait(), timeout=5.0)

                dc.send(json.dumps({"type": "stop_audio"}))
                await asyncio.wait_for(stopped_event.wait(), timeout=3.0)
                session = slow_manager.get_session(answer["session_id"])
                self.assertIsNotNone(session)
                self.assertFalse(session.tts_track._frames)
                await pc.close()
        finally:
            await slow_manager.close_all()

    async def test_voice_session_tts_prefetch_overlaps_sentences_in_order(self):
        class TimedAgent:
            async def execute_stream(self, messages, thread_id="default", affection_points=None):
                yield AgentStreamEvent(
                    event="emotion_update",
                    data={
                        "emotion": "happy",
                        "user_emotion": "happy",
                        "assistant_mood": "happy",
                        "emotion_intensity": 0.8,
                        "affection_delta": 1,
                        "affection_points": 55,
                        "relationship_tier": "warm",
                        "response_style": "friendly",
                        "animation_cooldown_remaining": 0,
                    },
                )
                yield AgentStreamEvent(
                    event="text_chunk",
                    data={"content": "Đây là câu đầu tiên đủ dài nhé! "},
                )
                yield AgentStreamEvent(
                    event="text_chunk",
                    data={"content": "Còn đây là câu thứ hai được prefetch ngay."},
                )
                yield AgentStreamEvent(
                    event="done",
                    data={
                        "thread_id": thread_id,
                        "content": "Đây là câu đầu tiên đủ dài nhé! Còn đây là câu thứ hai được prefetch ngay.",
                        "assistant_mood": "happy",
                        "affection_points": 55,
                        "relationship_tier": "warm",
                    },
                )

        class OverlappingAsyncTTS(BaseTTSService):
            def __init__(self):
                self.timings: list[tuple[str, float, float]] = []

            async def synthesize_stream(self, request: TTSSynthesisRequest):
                loop = asyncio.get_running_loop()
                t0 = loop.time()
                await asyncio.sleep(0.06)
                t1 = loop.time()
                self.timings.append((request.text, t0, t1))
                val = 1000 if "đầu tiên" in request.text else 2000
                samples = np.full(960 * 6, val, dtype=np.int16)
                yield AudioChunk(pcm_s16le=samples.tobytes(), sample_rate=48000, channels=1)

        tts_svc = OverlappingAsyncTTS()
        mgr = WebRTCVoiceManager(
            agent_factory=lambda _provider: TimedAgent(),
            stt_service=FakeSTTService(),
            tts_service=tts_svc,
            vad_factory=lambda: FakeThresholdVAD(),
            voice_catalog=self.catalog,
            stun_url="",
            tts_min_sentence_chars=20,
            tts_prebuffer_ms=160,
        )
        pc = RTCPeerConnection()
        dc = pc.createDataChannel("events")
        pc.addTransceiver("audio", direction="sendrecv")
        open_event = asyncio.Event()
        tts_done_event = asyncio.Event()

        @dc.on("open")
        def on_open():
            open_event.set()

        @dc.on("message")
        def on_message(raw):
            parsed = json.loads(raw)
            if parsed.get("event") == "tts_end":
                tts_done_event.set()

        app.dependency_overrides[get_voice_manager] = lambda: mgr
        transport = httpx.ASGITransport(app=app)
        try:
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as client:
                offer = await pc.createOffer()
                await pc.setLocalDescription(offer)
                resp = await client.post(
                    "/api/voice/offer",
                    json={
                        "sdp": pc.localDescription.sdp,
                        "type": pc.localDescription.type,
                    },
                )
                answer = resp.json()
                session = mgr.get_session(answer["session_id"])
                self.assertIsNotNone(session)

                pushed_peaks: list[int] = []
                orig_push = session.tts_track.push_pcm_chunk

                def recording_push(pcm_s16le: bytes, sample_rate: int = 48000) -> int:
                    arr = np.frombuffer(pcm_s16le, dtype="<i2")
                    for idx in range(0, arr.size, 960):
                        if idx + 960 <= arr.size:
                            pushed_peaks.append(int(arr[idx]))
                    return orig_push(pcm_s16le, sample_rate)

                session.tts_track.push_pcm_chunk = recording_push  # type: ignore[method-assign]

                await pc.setRemoteDescription(
                    RTCSessionDescription(sdp=answer["sdp"], type=answer["type"])
                )
                await asyncio.wait_for(open_event.wait(), timeout=5.0)
                dc.send(json.dumps({"type": "user_message", "text": "Nói 2 câu đi"}))
                await asyncio.wait_for(tts_done_event.wait(), timeout=5.0)

                self.assertEqual(len(tts_svc.timings), 2)
                self.assertLess(tts_svc.timings[1][1], tts_svc.timings[0][2])
                self.assertEqual(pushed_peaks, [1000] * 6 + [2000] * 6)
                self.assertFalse(session.tts_track.is_buffering)
                self.assertEqual(session.tts_track.mid_utterance_underruns, 0)
                await pc.close()
        finally:
            await mgr.close_all()

    async def test_voice_session_does_not_barge_in_during_stt_transcribing(self):
        class SlowSTT(BaseSTTService):
            def __init__(self):
                self.started = asyncio.Event()
                self.release = asyncio.Event()

            async def transcribe(self, pcm_f32_bytes: bytes, sample_rate: int = 16000, language=None):
                return TranscriptionResult(text="Xin chào", language="vi", is_final=True)

            async def transcribe_stream(self, pcm_f32_bytes: bytes, sample_rate: int = 16000, language=None):
                self.started.set()
                await self.release.wait()
                yield TranscriptionResult(text="Xin chào Sora", language="vi", is_final=True)

        slow_stt = SlowSTT()
        mgr = WebRTCVoiceManager(
            agent_factory=lambda _provider: self.agent,
            stt_service=slow_stt,
            tts_service=self.tts,
            vad_factory=lambda: FakeThresholdVAD(),
            voice_catalog=self.catalog,
            stun_url="",
        )
        pc = RTCPeerConnection()
        dc = pc.createDataChannel("events")
        pc.addTransceiver("audio", direction="sendrecv")
        open_event = asyncio.Event()
        transcript_event = asyncio.Event()
        received_transcripts: list[str] = []

        @dc.on("open")
        def on_open():
            open_event.set()

        @dc.on("message")
        def on_message(raw):
            parsed = json.loads(raw)
            if parsed.get("event") == "transcript":
                received_transcripts.append(parsed["data"]["text"])
                transcript_event.set()

        app.dependency_overrides[get_voice_manager] = lambda: mgr
        transport = httpx.ASGITransport(app=app)
        try:
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as client:
                offer = await pc.createOffer()
                await pc.setLocalDescription(offer)
                resp = await client.post(
                    "/api/voice/offer",
                    json={"sdp": pc.localDescription.sdp, "type": pc.localDescription.type},
                )
                answer = resp.json()
                session = mgr.get_session(answer["session_id"])
                self.assertIsNotNone(session)
                await pc.setRemoteDescription(
                    RTCSessionDescription(sdp=answer["sdp"], type=answer["type"])
                )
                await asyncio.wait_for(open_event.wait(), timeout=5.0)

                pcm = (np.sin(np.linspace(0, 20, 6400)) * 0.25).astype(np.float32).tobytes()
                session._start_turn(audio_pcm_f32=pcm)
                await asyncio.wait_for(slow_stt.started.wait(), timeout=3.0)

                # While STT is decoding, noise should NOT trigger barge-in cancellation
                self.assertFalse(session._is_assistant_active())
                speech_noise = np.full(512 * 4, 0.25, dtype=np.float32)
                step = session._step_utterance_buffer(
                    speech_noise,
                    session._is_assistant_active(),
                    True,
                )
                self.assertFalse(step.barge_in_triggered)

                slow_stt.release.set()
                await asyncio.wait_for(transcript_event.wait(), timeout=3.0)
                self.assertEqual(received_transcripts, ["Xin chào Sora"])
                await pc.close()
        finally:
            await mgr.close_all()


if __name__ == "__main__":
    unittest.main()
