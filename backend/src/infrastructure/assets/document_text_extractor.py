import io
from pathlib import Path
from pypdf import PdfReader

from src.core.interfaces.memory import BaseDocumentExtractor

_TEXT_EXTENSIONS = {".txt", ".md", ".markdown", ".csv", ".json"}


class DocumentTextExtractor(BaseDocumentExtractor):
    """Extracts plain text from uploaded TXT, Markdown, and PDF files."""

    def extract_text(
        self,
        filename: str,
        content: bytes,
        content_type: str = "",
    ) -> str:
        if not content:
            raise ValueError("Uploaded file is empty")

        suffix = Path(filename).suffix.lower()
        normalized_type = content_type.lower()

        if suffix == ".pdf" or "pdf" in normalized_type:
            pdf_header_idx = content.find(b"%PDF")
            if 0 < pdf_header_idx < 1024:
                content = content[pdf_header_idx:]
            reader = PdfReader(io.BytesIO(content))
            pages = [page.extract_text() or "" for page in reader.pages]
            text = "\n\n".join(part.strip() for part in pages if part.strip())
            if not text:
                raise ValueError("No extractable text found in PDF")
            return text

        if suffix in _TEXT_EXTENSIONS or normalized_type.startswith("text/") or not suffix:
            try:
                text = content.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError("Text file must be UTF-8 encoded") from exc
            if not text.strip():
                raise ValueError("Uploaded text file has no content")
            return text

        raise ValueError(f"Unsupported knowledge file type: {suffix or content_type}")
