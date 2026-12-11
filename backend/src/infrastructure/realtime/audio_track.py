import asyncio
from collections import deque
import fractions
import time

from aiortc import MediaStreamTrack
import av
import numpy as np

from src.infrastructure.speech.audio_utils import StatefulPCMResampler


class PCMStreamAudioTrack(MediaStreamTrack):
    """Outbound WebRTC audio track streaming 48 kHz mono 20 ms s16le PCM frames."""

    kind = "audio"
    SAMPLE_RATE = 48000
    SAMPLES_PER_FRAME = 960
    PTIME = 0.020
    ECHO_TAIL_SECONDS = 0.45
    MAX_CLOCK_DRIFT_SECONDS = 0.080

    def __init__(self, prebuffer_ms: int = 200) -> None:
        super().__init__()
        self._prebuffer_ms = max(0, int(prebuffer_ms))
        self._prebuffer_frames = max(
            0, round(self._prebuffer_ms / (self.PTIME * 1000.0))
        )
        self._frames: deque[np.ndarray] = deque()
        self._tail = np.zeros(0, dtype=np.int16)
        self._resampler = StatefulPCMResampler(target_sample_rate=self.SAMPLE_RATE)
        self._start: float | None = None
        self._timestamp: int = 0
        self._last_speech_at: float = 0.0
        self._buffering: bool = self._prebuffer_frames > 0
        self._utterance_complete: bool = False
        self._active_utterance: bool = False
        self._started_playing_utterance: bool = False
        self._mid_utterance_underruns: int = 0

    @property
    def prebuffer_frames(self) -> int:
        return self._prebuffer_frames

    @property
    def is_buffering(self) -> bool:
        return self._buffering

    @property
    def mid_utterance_underruns(self) -> int:
        return self._mid_utterance_underruns

    def is_speaking(self) -> bool:
        """Return True while audio frames remain queued or within echo tail window."""
        if self._frames or self._tail.size > 0:
            return True
        return (time.monotonic() - self._last_speech_at) < self.ECHO_TAIL_SECONDS

    def clear(self) -> None:
        """Immediately flush queued audio, resampler state, and partial samples."""
        self._frames.clear()
        self._tail = np.zeros(0, dtype=np.int16)
        self._resampler.reset()
        self._last_speech_at = 0.0
        self._buffering = self._prebuffer_frames > 0
        self._utterance_complete = False
        self._active_utterance = False
        self._started_playing_utterance = False

    def _enqueue_samples(self, samples: np.ndarray) -> int:
        """Segment contiguous 48 kHz mono int16 samples into 20 ms queued frames."""
        if self._tail.size > 0:
            samples = np.concatenate((self._tail, samples))

        enqueued = 0
        total = samples.size
        usable = (total // self.SAMPLES_PER_FRAME) * self.SAMPLES_PER_FRAME
        for offset in range(0, usable, self.SAMPLES_PER_FRAME):
            self._frames.append(samples[offset : offset + self.SAMPLES_PER_FRAME].copy())
            enqueued += 1

        self._tail = samples[usable:].copy()
        if enqueued > 0 or self._tail.size > 0:
            self._last_speech_at = time.monotonic()
            self._active_utterance = True
        if self._buffering and len(self._frames) >= self._prebuffer_frames:
            self._buffering = False
        return enqueued

    def push_pcm_chunk(
        self,
        pcm_s16le: bytes,
        sample_rate: int = SAMPLE_RATE,
    ) -> int:
        """Slice streamed s16le PCM bytes into 20 ms frames without mid-word gaps."""
        if not pcm_s16le:
            return 0
        trimmed_len = len(pcm_s16le) - (len(pcm_s16le) % 2)
        if trimmed_len <= 0:
            return 0

        samples = np.frombuffer(pcm_s16le[:trimmed_len], dtype="<i2").astype(
            np.int16, copy=False
        )
        self._utterance_complete = False
        if sample_rate != self.SAMPLE_RATE and samples.size > 0:
            samples = self._resampler.process_s16le_array(samples, sample_rate, last=False)
            if samples.size == 0:
                return 0

        return self._enqueue_samples(samples)

    def flush(self) -> int:
        """Flush resampler/tail samples at end of utterance and release pre-buffer."""
        enqueued = 0
        resampler_tail = self._resampler.flush_array()
        if resampler_tail.size > 0:
            enqueued += self._enqueue_samples(resampler_tail)

        if self._tail.size > 0:
            padded = np.zeros(self.SAMPLES_PER_FRAME, dtype=np.int16)
            padded[: self._tail.size] = self._tail
            self._tail = np.zeros(0, dtype=np.int16)
            self._frames.append(padded)
            self._last_speech_at = time.monotonic()
            self._active_utterance = True
            enqueued += 1

        self._utterance_complete = True
        if self._frames:
            self._buffering = False
        return enqueued

    async def recv(self) -> av.AudioFrame:
        """Emit the next 20 ms WebRTC AudioFrame paced smoothly by wall-clock time."""
        if self._start is None:
            self._start = time.monotonic()
        else:
            self._timestamp += self.SAMPLES_PER_FRAME
            target = self._start + (self._timestamp / self.SAMPLE_RATE)
            delay = target - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            elif delay < -self.MAX_CLOCK_DRIFT_SECONDS:
                # Re-anchor the wall-clock origin after loop jitter so queued frames do not burst-drain.
                self._start = time.monotonic() - (self._timestamp / self.SAMPLE_RATE)

        if self._frames and not self._buffering:
            samples = self._frames.popleft()
            self._last_speech_at = time.monotonic()
            self._started_playing_utterance = True
            if not self._frames:
                if self._utterance_complete:
                    self._active_utterance = False
                    self._started_playing_utterance = False
                    self._utterance_complete = False
                self._buffering = self._prebuffer_frames > 0
        else:
            if self._utterance_complete and not self._frames:
                self._active_utterance = False
                self._started_playing_utterance = False
                self._utterance_complete = False
                self._buffering = self._prebuffer_frames > 0
            elif (
                self._active_utterance
                and self._started_playing_utterance
                and not self._utterance_complete
                and not self._frames
            ):
                self._mid_utterance_underruns += 1
            samples = np.zeros(self.SAMPLES_PER_FRAME, dtype=np.int16)

        frame = av.AudioFrame.from_ndarray(
            samples.reshape(1, -1),
            format="s16",
            layout="mono",
        )
        frame.sample_rate = self.SAMPLE_RATE
        frame.pts = self._timestamp
        frame.time_base = fractions.Fraction(1, self.SAMPLE_RATE)
        return frame
