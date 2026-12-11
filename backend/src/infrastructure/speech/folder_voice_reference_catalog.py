from pathlib import Path
from typing import Iterable

from src.core.interfaces.speech import BaseVoiceReferenceCatalog
from src.domain.models.assistant import EmotionType, RelationshipTier
from src.domain.models.speech import VoiceReference

DEFAULT_VOICE_EXTENSIONS: tuple[str, ...] = (".wav", ".flac", ".mp3", ".ogg", ".m4a")
DEFAULT_TRANSCRIPT_EXTENSIONS: tuple[str, ...] = (".txt", ".lab")

_KNOWN_TIERS = {tier.value for tier in RelationshipTier}
_KNOWN_MOODS = {mood.value for mood in EmotionType}
_MOOD_FALLBACKS: dict[str, tuple[str, ...]] = {
    EmotionType.HAPPY.value: ("happy", "warm", "neutral"),
    EmotionType.EXCITED.value: ("excited", "happy", "warm", "neutral"),
    EmotionType.CURIOUS.value: ("curious", "neutral", "warm"),
    EmotionType.NEUTRAL.value: ("neutral", "warm"),
    EmotionType.SAD.value: ("sad", "neutral", "cold"),
    EmotionType.ANNOYED.value: ("annoyed", "angry", "cold", "neutral"),
    EmotionType.ANGRY.value: ("angry", "annoyed", "cold", "neutral"),
}


class FolderVoiceReferenceCatalog(BaseVoiceReferenceCatalog):
    """Discovers emotional reference voice clips dynamically from a directory tree."""

    def __init__(
        self,
        voice_refs_dir: str | Path,
        base_dir: str | Path | None = None,
        audio_extensions: Iterable[str] = DEFAULT_VOICE_EXTENSIONS,
    ):
        raw_path = Path(voice_refs_dir)
        if not raw_path.is_absolute() and base_dir is not None:
            raw_path = (Path(base_dir) / raw_path).resolve()
        else:
            raw_path = raw_path.resolve()
        self._voice_refs_dir = raw_path
        self._audio_extensions = {ext.lower() for ext in audio_extensions}
        self._selection_cursor: dict[tuple[str, str], int] = {}

    @property
    def voice_refs_dir(self) -> Path:
        return self._voice_refs_dir

    @staticmethod
    def _read_transcript(audio_file: Path) -> str:
        for ext in DEFAULT_TRANSCRIPT_EXTENSIONS:
            sidecar = audio_file.with_suffix(ext)
            if sidecar.is_file():
                try:
                    return sidecar.read_text(encoding="utf-8").strip()
                except OSError:
                    return ""
        return ""

    @staticmethod
    def _infer_tags(relative_parts: tuple[str, ...]) -> tuple[str, str]:
        tier = ""
        mood = ""
        for folder in relative_parts[:-1]:
            token = folder.strip().lower()
            if not tier and token in _KNOWN_TIERS and token != "neutral":
                tier = token
            elif not mood and token in _KNOWN_MOODS and token != "neutral":
                mood = token
            elif token == "neutral":
                if not tier and not mood:
                    mood = "neutral"
                elif not mood:
                    mood = "neutral"
                elif not tier:
                    tier = "neutral"
        return tier or "any", mood or "neutral"

    def list_references(self) -> list[VoiceReference]:
        if not self._voice_refs_dir.exists() or not self._voice_refs_dir.is_dir():
            return []

        references: list[VoiceReference] = []
        for path in sorted(self._voice_refs_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in self._audio_extensions:
                continue
            rel = path.relative_to(self._voice_refs_dir)
            tier, mood = self._infer_tags(rel.parts)
            references.append(
                VoiceReference(
                    audio_path=str(path),
                    transcript=self._read_transcript(path),
                    mood=mood,
                    relationship_tier=tier,
                    voice_id=rel.with_suffix("").as_posix(),
                )
            )
        return references

    def select_reference(
        self,
        relationship_tier: RelationshipTier,
        assistant_mood: EmotionType,
    ) -> VoiceReference | None:
        references = self.list_references()
        if not references:
            return None

        tier_val = relationship_tier.value
        mood_val = assistant_mood.value
        mood_candidates = _MOOD_FALLBACKS.get(mood_val, (mood_val, "neutral"))

        matched: list[VoiceReference] = []
        search_tiers = (tier_val, "any", "neutral")

        for target_mood in mood_candidates:
            for target_tier in search_tiers:
                bucket = [
                    ref
                    for ref in references
                    if ref.relationship_tier == target_tier and ref.mood == target_mood
                ]
                if bucket:
                    matched = bucket
                    break
            if matched:
                break

        if not matched:
            matched = references

        key = (tier_val, mood_val)
        idx = self._selection_cursor.get(key, 0) % len(matched)
        self._selection_cursor[key] = idx + 1
        return matched[idx]
