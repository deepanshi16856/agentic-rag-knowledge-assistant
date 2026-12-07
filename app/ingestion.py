"""PDF ingestion: extract text per page, chunk it, embed it, store it."""

from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from app.chunking import split_text
from app.models import Chunk
from app.vectorstore import VectorStore


class EmptyDocumentError(ValueError):
    """Raised when a PDF has no extractable text (for example a scanned image)."""


@dataclass(frozen=True)
class IngestResult:
    source: str
    pages: int
    chunks: int


def extract_pages(pdf_path: Path) -> list[tuple[int, str]]:
    reader = PdfReader(str(pdf_path))
    return [(i, page.extract_text() or "") for i, page in enumerate(reader.pages, start=1)]


def build_chunks(
    source: str, pages: list[tuple[int, str]], chunk_size: int, chunk_overlap: int
) -> list[Chunk]:
    """Chunk each page separately so every chunk keeps an exact page reference."""
    chunks: list[Chunk] = []
    for page_no, text in pages:
        for idx, piece in enumerate(split_text(text, chunk_size, chunk_overlap)):
            chunks.append(Chunk(source=source, page=page_no, index=idx, text=piece))
    return chunks


def ingest_pdf(
    pdf_path: Path, store: VectorStore, chunk_size: int = 1000, chunk_overlap: int = 200
) -> IngestResult:
    pages = extract_pages(pdf_path)
    chunks = build_chunks(pdf_path.name, pages, chunk_size, chunk_overlap)
    if not chunks:
        raise EmptyDocumentError(f"No extractable text found in {pdf_path.name}. Scanned PDFs need OCR first.")
    store.add_chunks(chunks)
    return IngestResult(source=pdf_path.name, pages=len(pages), chunks=len(chunks))
