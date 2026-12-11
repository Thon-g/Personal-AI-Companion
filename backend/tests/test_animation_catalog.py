import sys
import tempfile
import unittest
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from src.infrastructure.assets.folder_animation_catalog import FolderAnimationCatalog


class TestFolderAnimationCatalog(unittest.TestCase):
    def test_list_animations_discovers_supported_files_dynamically(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "POS").mkdir()
            (root / "NEU").mkdir()
            (root / "NEG").mkdir()

            (root / "POS" / "HappyWave.fbx").write_bytes(b"fbx")
            (root / "NEU" / "Idle.vrma").write_bytes(b"vrma")
            (root / "NEG" / "Sad.fbx").write_bytes(b"fbx")
            (root / "readme.txt").write_text("ignore", encoding="utf-8")

            catalog = FolderAnimationCatalog(animations_dir=root)
            self.assertEqual(
                catalog.list_animations(),
                ["NEG/Sad.fbx", "NEU/Idle.vrma", "POS/HappyWave.fbx"],
            )

    def test_list_animations_reflects_added_and_removed_files(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "POS").mkdir()
            catalog = FolderAnimationCatalog(animations_dir=root)

            self.assertEqual(catalog.list_animations(), [])

            added = root / "POS" / "Dance_02.fbx"
            added.write_bytes(b"fbx")
            self.assertEqual(catalog.list_animations(), ["POS/Dance_02.fbx"])

            added.unlink()
            self.assertEqual(catalog.list_animations(), [])

    def test_list_animations_returns_empty_when_folder_missing(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            missing = Path(tmp_dir) / "does_not_exist"
            catalog = FolderAnimationCatalog(animations_dir=missing)
            self.assertEqual(catalog.list_animations(), [])


if __name__ == "__main__":
    unittest.main()
