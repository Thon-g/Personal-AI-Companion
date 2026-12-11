from pathlib import Path
from typing import Iterable

from src.core.interfaces.animation import BaseAnimationCatalog

DEFAULT_ANIMATION_EXTENSIONS: tuple[str, ...] = (".fbx", ".vrma", ".glb", ".gltf")


class FolderAnimationCatalog(BaseAnimationCatalog):
    """Discovers available avatar animations dynamically from a directory tree."""

    def __init__(
        self,
        animations_dir: str | Path,
        base_dir: str | Path | None = None,
        extensions: Iterable[str] = DEFAULT_ANIMATION_EXTENSIONS,
    ):
        raw_path = Path(animations_dir)
        if not raw_path.is_absolute() and base_dir is not None:
            raw_path = (Path(base_dir) / raw_path).resolve()
        else:
            raw_path = raw_path.resolve()
        self._animations_dir = raw_path
        self._extensions = {ext.lower() for ext in extensions}

    @property
    def animations_dir(self) -> Path:
        return self._animations_dir

    def list_animations(self) -> list[str]:
        if not self._animations_dir.exists() or not self._animations_dir.is_dir():
            return []
        discovered = [
            path.relative_to(self._animations_dir).as_posix()
            for path in self._animations_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in self._extensions
        ]
        return sorted(discovered)
