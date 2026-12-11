from collections import deque
from dataclasses import dataclass
import math
import av
import numpy as np

from src.core.interfaces.speech import BaseVADService


def frame_to_clean_mono_flt(frame: av.AudioFrame) -> av.AudioFrame:
    """Normalize an incoming WebRTC AudioFrame into mono float32 with reset pts."""
    arr = frame.to_ndarray()
    channels = max(1, len(frame.layout.channels))
    if frame.format.is_planar:
        mono = arr.astype(np.float32).mean(axis=0)
    elif channels > 1:
        mono = arr.reshape(-1, channels).astype(np.float32).mean(axis=1)
    else:
        mono = arr.reshape(-1).astype(np.float32)

    fmt_name = frame.format.name
    if fmt_name.startswith("s16"):
        mono = mono / 32768.0
    elif fmt_name.startswith("s32"):
        mono = mono / 2147483648.0
    elif fmt_name.startswith("u8"):
        mono = (mono - 128.0) / 128.0

    clean = av.AudioFrame.from_ndarray(
        mono.reshape(1, -1),
        format="flt",
        layout="mono",
    )
    clean.sample_rate = frame.sample_rate
    clean.pts = None
    return clean


@dataclass
class VADStepResult:
    """Events emitted after processing a contiguous 16 kHz audio segment."""

    barge_in_triggered: bool = False
    speech_started: bool = False
    speech_ended: bool = False
    utterance_f32: np.ndarray | None = None
    partial_audio_f32: np.ndarray | None = None
    last_probability: float = 0.0


class SpeechUtteranceBuffer:
    """Full-duplex Silero VAD utterance segmenter with barge-in support."""

    SAMPLE_RATE = 16000
    WINDOW_SAMPLES = 512  # 32 ms per window at 16 kHz
    WINDOW_MS = 32.0
    MAX_UTTERANCE_SECONDS = 20.0

    def __init__(
        self,
        vad_service: BaseVADService,
        threshold: float = 0.5,
        min_silence_ms: int = 550,
        speech_pad_ms: int = 180,
        min_speech_ms: int = 300,
        barge_in_frames: int = 4,
        partial_interval_ms: int = 650,
    ):
        self._vad = vad_service
        self._threshold = max(0.05, min(0.95, float(threshold)))
        self._silence_limit = max(1, math.ceil(max(64, int(min_silence_ms)) / self.WINDOW_MS))
        pre_roll_frames = max(1, math.ceil(max(32, int(speech_pad_ms)) / self.WINDOW_MS))
        self._min_speech_samples = int(self.SAMPLE_RATE * max(100, int(min_speech_ms)) / 1000)
        self._max_speech_samples = int(self.SAMPLE_RATE * self.MAX_UTTERANCE_SECONDS)
        self._partial_interval_samples = int(self.SAMPLE_RATE * max(250, int(partial_interval_ms)) / 1000)
        self._barge_in_frames = max(2, int(barge_in_frames))
        self._normal_onset_frames = 2

        self._pending = np.zeros(0, dtype=np.float32)
        self._pre_roll: deque[np.ndarray] = deque(maxlen=pre_roll_frames)
        self._speech_chunks: list[np.ndarray] = []
        self._speech_samples = 0
        self._samples_since_partial = 0
        self._speaking = False
        self._onset_streak = 0
        self._silence_frames = 0
        self._barge_in_sent_for_turn = False

    @property
    def is_speaking(self) -> bool:
        return self._speaking

    def reset(self) -> None:
        self._pending = np.zeros(0, dtype=np.float32)
        self._pre_roll.clear()
        self._speech_chunks.clear()
        self._speech_samples = 0
        self._samples_since_partial = 0
        self._speaking = False
        self._onset_streak = 0
        self._silence_frames = 0
        self._barge_in_sent_for_turn = False
        self._vad.reset_state()

    def push_samples(
        self,
        samples_f32: np.ndarray,
        *,
        assistant_active: bool = False,
        barge_in_enabled: bool = True,
    ) -> VADStepResult:
        """Consume 16 kHz float32 mono samples and emit VAD / utterance transitions."""
        result = VADStepResult()
        if samples_f32.size == 0:
            return result

        incoming = np.asarray(samples_f32, dtype=np.float32).reshape(-1)
        if not assistant_active:
            self._barge_in_sent_for_turn = False

        if self._pending.size > 0:
            self._pending = np.concatenate((self._pending, incoming))
        else:
            self._pending = incoming

        offset = 0
        total = self._pending.size
        while offset + self.WINDOW_SAMPLES <= total:
            window = np.ascontiguousarray(
                self._pending[offset : offset + self.WINDOW_SAMPLES],
                dtype=np.float32,
            )
            offset += self.WINDOW_SAMPLES

            prob = self._vad.speech_probability(window.tobytes(), self.SAMPLE_RATE)
            result.last_probability = prob
            is_speech = prob >= self._threshold

            if is_speech:
                self._silence_frames = 0
                if not self._speaking:
                    self._onset_streak += 1
                    self._pre_roll.append(window)
                    required_streak = (
                        self._barge_in_frames
                        if assistant_active and barge_in_enabled
                        else self._normal_onset_frames
                    )
                    if assistant_active and not barge_in_enabled:
                        continue
                    if self._onset_streak >= required_streak:
                        if (
                            assistant_active
                            and barge_in_enabled
                            and not self._barge_in_sent_for_turn
                        ):
                            result.barge_in_triggered = True
                            self._barge_in_sent_for_turn = True
                        self._speaking = True
                        result.speech_started = True
                        self._speech_chunks.extend(self._pre_roll)
                        added_samples = sum(c.size for c in self._pre_roll)
                        self._speech_samples += added_samples
                        self._samples_since_partial = added_samples
                        self._pre_roll.clear()
                else:
                    if (
                        assistant_active
                        and barge_in_enabled
                        and not self._barge_in_sent_for_turn
                    ):
                        result.barge_in_triggered = True
                        self._barge_in_sent_for_turn = True
                    self._speech_chunks.append(window)
                    self._speech_samples += window.size
                    self._samples_since_partial += window.size
                    if (
                        self._speech_samples >= self._min_speech_samples
                        and self._samples_since_partial >= self._partial_interval_samples
                    ):
                        result.partial_audio_f32 = np.concatenate(self._speech_chunks)
                        self._samples_since_partial = 0
            elif self._speaking:
                self._speech_chunks.append(window)
                self._speech_samples += window.size
                self._silence_frames += 1
                if (
                    self._silence_frames >= self._silence_limit
                    or self._speech_samples >= self._max_speech_samples
                ):
                    utterance = None
                    if self._speech_samples >= self._min_speech_samples:
                        utterance = np.concatenate(self._speech_chunks)
                    self._speech_chunks.clear()
                    self._speech_samples = 0
                    self._samples_since_partial = 0
                    self._speaking = False
                    self._onset_streak = 0
                    self._silence_frames = 0
                    result.speech_ended = True
                    if utterance is not None:
                        result.utterance_f32 = utterance
            else:
                self._onset_streak = 0
                self._pre_roll.append(window)

        self._pending = self._pending[offset:].copy()
        return result
