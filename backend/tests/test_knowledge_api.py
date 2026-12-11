import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock
from uuid import uuid4

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient

from src.core.interfaces.embeddings import BaseEmbeddingService
from src.core.interfaces.memory import BaseKnowledgeRepository
from src.core.use_cases.knowledge_use_case import KnowledgeUseCase, split_text_chunks
from src.di.container import get_knowledge_use_case
from src.domain.models.memory import (
    KnowledgeChunk,
    KnowledgeDocument,
    KnowledgeSearchResult,
)
from src.infrastructure.assets.document_text_extractor import DocumentTextExtractor
from src.main import app


class TestKnowledgeAPI(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def tearDown(self):
        app.dependency_overrides.clear()

    def test_split_text_chunks_creates_overlapping_chunks(self):
        text = "Doan mot noi dung dai. " * 20
        chunks = split_text_chunks(text, chunk_size=120, chunk_overlap=30)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(c) <= 120 for c in chunks))
        self.assertTrue(all(c.startswith("Doan") or c.startswith("mot") or c.startswith("noi") or c.startswith("dung") or c.startswith("dai") for c in chunks))

    def test_document_text_extractor_validates_encoding_and_type(self):
        extractor = DocumentTextExtractor()
        self.assertEqual(
            extractor.extract_text("notes.md", b"# Hello Assistant", "text/markdown"),
            "# Hello Assistant",
        )
        with self.assertRaises(ValueError):
            extractor.extract_text("bad.bin", b"data", "application/octet-stream")
        with self.assertRaises(ValueError):
            extractor.extract_text("empty.txt", b"   ", "text/plain")

    def test_upload_list_search_and_delete_knowledge_endpoints(self):
        doc_id = str(uuid4())
        mock_embed = AsyncMock(spec=BaseEmbeddingService)
        mock_embed.embed_documents.return_value = [[0.1, 0.2]]
        mock_embed.embed_text.return_value = [0.1, 0.2]

        mock_repo = AsyncMock(spec=BaseKnowledgeRepository)
        sample_doc = KnowledgeDocument(
            id=doc_id,
            filename="lore.txt",
            content_type="text/plain",
            chunk_count=1,
        )
        mock_repo.save_document.return_value = sample_doc
        mock_repo.list_documents.return_value = [sample_doc]
        mock_repo.search_chunks.return_value = [
            KnowledgeSearchResult(
                chunk=KnowledgeChunk(
                    id=str(uuid4()),
                    document_id=doc_id,
                    chunk_index=0,
                    content="Sora thich choi piano",
                ),
                filename="lore.txt",
                score=0.94,
            )
        ]
        mock_repo.delete_document.side_effect = [True, False]

        use_case = KnowledgeUseCase(
            embedding_service=mock_embed,
            knowledge_repository=mock_repo,
            document_extractor=DocumentTextExtractor(),
            chunk_size=500,
            chunk_overlap=50,
        )
        app.dependency_overrides[get_knowledge_use_case] = lambda: use_case

        upload_res = self.client.post(
            "/api/knowledge/upload",
            files={"file": ("lore.txt", b"Sora thich choi piano", "text/plain")},
        )
        self.assertEqual(upload_res.status_code, 200)
        self.assertEqual(upload_res.json()["filename"], "lore.txt")
        self.assertEqual(upload_res.json()["chunk_count"], 1)

        list_res = self.client.get("/api/knowledge/")
        self.assertEqual(list_res.status_code, 200)
        self.assertEqual(len(list_res.json()), 1)

        search_res = self.client.get("/api/knowledge/search", params={"query": "piano"})
        self.assertEqual(search_res.status_code, 200)
        self.assertEqual(search_res.json()[0]["filename"], "lore.txt")

        del_ok = self.client.delete(f"/api/knowledge/{doc_id}")
        self.assertEqual(del_ok.status_code, 200)
        self.assertTrue(del_ok.json()["deleted"])

        del_missing = self.client.delete(f"/api/knowledge/{doc_id}")
        self.assertEqual(del_missing.status_code, 404)

    def test_delete_invalid_uuid_returns_400(self):
        use_case = KnowledgeUseCase(
            embedding_service=AsyncMock(spec=BaseEmbeddingService),
            knowledge_repository=AsyncMock(spec=BaseKnowledgeRepository),
            document_extractor=DocumentTextExtractor(),
        )
        app.dependency_overrides[get_knowledge_use_case] = lambda: use_case

        res = self.client.delete("/api/knowledge/not-a-uuid")
        self.assertEqual(res.status_code, 400)


if __name__ == "__main__":
    unittest.main()
