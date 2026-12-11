import re

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_CODE_BLOCK_RE = re.compile(r"```.*?```", flags=re.DOTALL)
_INLINE_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_URL_RE = re.compile(r"https?://\S+", flags=re.IGNORECASE)
_MARKDOWN_SYMBOLS_RE = re.compile(r"[*_`~#>|]+")
_WHITESPACE_RE = re.compile(r"\s+")


def sanitize_speech_text(text: str) -> str:
    """Clean markdown, think blocks, and raw URLs before TTS synthesis."""
    if not text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub(" ", text)
    cleaned = _CODE_BLOCK_RE.sub(" ", cleaned)
    cleaned = _INLINE_LINK_RE.sub(r"\1", cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _MARKDOWN_SYMBOLS_RE.sub("", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned if any(ch.isalnum() for ch in cleaned) else ""


class StreamingSentenceChunker:
    """Incrementally splits streamed LLM text into low-latency speakable segments."""

    _HARD_DELIMITERS = {"!", "?", "\n", "。", "！", "？"}
    _SOFT_DELIMITERS = {",", ";", ":", "—", "…"}

    def __init__(
        self,
        min_sentence_chars: int = 20,
        soft_clause_chars: int = 64,
        hard_max_chars: int = 160,
        first_clause_chars: int = 28,
    ):
        self._min_sentence_chars = max(1, int(min_sentence_chars))
        self._soft_clause_chars = max(self._min_sentence_chars, int(soft_clause_chars))
        self._hard_max_chars = max(self._soft_clause_chars, int(hard_max_chars))
        self._first_clause_chars = max(
            self._min_sentence_chars,
            min(self._soft_clause_chars, int(first_clause_chars)),
        )
        self._buffer = ""
        self._inside_think = False
        self._emitted_first_chunk = False

    def _strip_streaming_think(self, delta: str) -> str:
        if not delta:
            return ""
        out: list[str] = []
        i = 0
        lower = delta.lower()
        while i < len(delta):
            if self._inside_think:
                end_idx = lower.find("</think>", i)
                if end_idx == -1:
                    return "".join(out)
                self._inside_think = False
                i = end_idx + len("</think>")
            else:
                start_idx = lower.find("<think>", i)
                if start_idx == -1:
                    out.append(delta[i:])
                    break
                out.append(delta[i:start_idx])
                self._inside_think = True
                i = start_idx + len("<think>")
        return "".join(out)

    @staticmethod
    def _is_sentence_period(text: str, idx: int) -> bool:
        if text[idx] != ".":
            return False
        prev_ch = text[idx - 1] if idx > 0 else ""
        next_ch = text[idx + 1] if idx + 1 < len(text) else ""
        if prev_ch.isdigit() and next_ch.isdigit():
            return False
        if next_ch == ".":
            return False
        if next_ch and not next_ch.isspace() and next_ch not in {'"', "'", ")", "]"}:
            return False
        return True

    def _find_split_index(self) -> int | None:
        buf = self._buffer
        n = len(buf)
        if n == 0:
            return None

        for idx, ch in enumerate(buf):
            is_period = ch == "." and self._is_sentence_period(buf, idx)
            if ch in self._HARD_DELIMITERS or is_period:
                candidate = sanitize_speech_text(buf[: idx + 1])
                if len(candidate) >= self._min_sentence_chars:
                    return idx + 1

        soft_threshold = (
            self._soft_clause_chars
            if self._emitted_first_chunk
            else self._first_clause_chars
        )
        if n >= soft_threshold:
            for idx in range(soft_threshold - 1, n):
                if buf[idx] in self._SOFT_DELIMITERS:
                    candidate = sanitize_speech_text(buf[: idx + 1])
                    if len(candidate) >= self._min_sentence_chars:
                        return idx + 1

        max_threshold = (
            self._hard_max_chars
            if self._emitted_first_chunk
            else min(self._hard_max_chars, max(self._first_clause_chars * 2, 56))
        )
        if n >= max_threshold:
            space_idx = buf.rfind(" ", 0, max_threshold + 1)
            if space_idx >= self._min_sentence_chars:
                return space_idx + 1
            return max_threshold

        return None

    def push(self, delta: str) -> list[str]:
        visible = self._strip_streaming_think(delta)
        if not visible:
            return []
        self._buffer += visible
        segments: list[str] = []
        while True:
            split_idx = self._find_split_index()
            if split_idx is None:
                break
            head = self._buffer[:split_idx]
            self._buffer = self._buffer[split_idx:].lstrip()
            cleaned = sanitize_speech_text(head)
            if cleaned:
                self._emitted_first_chunk = True
                segments.append(cleaned)
        return segments

    def flush(self) -> str | None:
        remaining = self._buffer
        self._buffer = ""
        self._inside_think = False
        self._emitted_first_chunk = False
        cleaned = sanitize_speech_text(remaining)
        return cleaned or None
