import numpy as np
import soxr


def pcm_f32_bytes_to_16k_array(
    pcm_f32_bytes: bytes,
    sample_rate: int = 16000,
) -> np.ndarray:
    """Decode little-endian float32 PCM bytes into a 16 kHz mono float32 array."""
    if not pcm_f32_bytes:
        return np.zeros(0, dtype=np.float32)

    trimmed_len = len(pcm_f32_bytes) - (len(pcm_f32_bytes) % 4)
    if trimmed_len <= 0:
        return np.zeros(0, dtype=np.float32)

    audio = np.frombuffer(pcm_f32_bytes[:trimmed_len], dtype=np.float32).copy()
    if sample_rate != 16000 and audio.size > 0:
        audio = soxr.resample(audio, sample_rate, 16000).astype(np.float32)
    return np.ascontiguousarray(audio, dtype=np.float32)


def is_speech_audibly_present(
    audio: np.ndarray,
    min_samples: int = 800,
    min_rms: float = 1e-4,
) -> bool:
    """Return True when the utterance has enough samples and energy to transcribe."""
    if audio.size < min_samples:
        return False
    rms = float(np.sqrt(np.mean(audio * audio)))
    return rms >= min_rms


def _float32_to_s16le_array(mono: np.ndarray) -> np.ndarray:
    """Clip normalized mono float32 samples into contiguous little-endian int16."""
    if mono.size == 0:
        return np.zeros(0, dtype=np.int16)
    clipped = np.clip(mono, -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2", copy=False)


def float32_audio_to_s16le(
    audio: np.ndarray,
    src_sample_rate: int,
    target_sample_rate: int = 48000,
) -> bytes:
    """Convert float32 mono waveform into normalized 16-bit PCM bytes at target rate."""
    if audio.size == 0:
        return b""

    mono = np.asarray(audio, dtype=np.float32).reshape(-1)
    if src_sample_rate != target_sample_rate and mono.size > 0:
        mono = soxr.resample(mono, src_sample_rate, target_sample_rate).astype(
            np.float32
        )

    return _float32_to_s16le_array(mono).tobytes()


class StatefulPCMResampler:
    """Stateful streaming mono resampler preserving FIR filter history across chunks."""

    def __init__(self, target_sample_rate: int = 48000, quality: str = "HQ") -> None:
        self._target_sample_rate = max(8000, int(target_sample_rate))
        self._quality = quality
        self._src_sample_rate: int | None = None
        self._stream: soxr.ResampleStream | None = None

    def _ensure_stream(self, src_sample_rate: int) -> soxr.ResampleStream:
        rate = int(src_sample_rate)
        if self._stream is None or self._src_sample_rate != rate:
            self._src_sample_rate = rate
            self._stream = soxr.ResampleStream(
                rate,
                self._target_sample_rate,
                1,
                dtype="float32",
                quality=self._quality,
            )
        return self._stream

    def reset(self) -> None:
        """Reset buffered resampler state for a new continuous audio stream."""
        if self._stream is not None:
            self._stream.clear()

    def process_float32_array(
        self,
        audio: np.ndarray,
        src_sample_rate: int,
        *,
        last: bool = False,
    ) -> np.ndarray:
        """Resample a mono float32 chunk cleanly into int16 samples."""
        mono = np.ascontiguousarray(np.asarray(audio, dtype=np.float32).reshape(-1))
        src_rate = int(src_sample_rate)
        if src_rate == self._target_sample_rate:
            if self._stream is not None:
                self._stream.clear()
                self._stream = None
                self._src_sample_rate = None
            return _float32_to_s16le_array(mono)

        if mono.size == 0 and not last:
            return np.zeros(0, dtype=np.int16)

        stream = self._ensure_stream(src_rate)
        resampled = np.asarray(stream.resample_chunk(mono, last=last), dtype=np.float32).reshape(-1)
        if last:
            stream.clear()
        return _float32_to_s16le_array(resampled)

    def process_float32(
        self,
        audio: np.ndarray,
        src_sample_rate: int,
        *,
        last: bool = False,
    ) -> bytes:
        """Resample a mono float32 chunk into packed s16le PCM bytes."""
        return self.process_float32_array(audio, src_sample_rate, last=last).tobytes()

    def process_s16le_array(
        self,
        samples: np.ndarray,
        src_sample_rate: int,
        *,
        last: bool = False,
    ) -> np.ndarray:
        """Resample int16 mono samples while preserving streaming filter continuity."""
        pcm = np.asarray(samples, dtype=np.int16).reshape(-1)
        src_rate = int(src_sample_rate)
        if src_rate == self._target_sample_rate:
            if self._stream is not None:
                self._stream.clear()
                self._stream = None
                self._src_sample_rate = None
            return pcm
        f32 = pcm.astype(np.float32) / 32768.0
        return self.process_float32_array(f32, src_rate, last=last)

    def flush_array(self) -> np.ndarray:
        """Flush remaining FIR delay samples buffered inside the active resampler."""
        if self._stream is None or self._src_sample_rate is None:
            return np.zeros(0, dtype=np.int16)
        resampled = np.asarray(
            self._stream.resample_chunk(np.zeros(0, dtype=np.float32), last=True),
            dtype=np.float32,
        ).reshape(-1)
        self._stream.clear()
        return _float32_to_s16le_array(resampled)

    def flush(self) -> bytes:
        """Flush remaining delayed samples as packed s16le PCM bytes."""
        return self.flush_array().tobytes()
