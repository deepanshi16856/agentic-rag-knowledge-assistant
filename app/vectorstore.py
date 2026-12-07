"""ChromaDB-backed vector store: ingest chunks, run Top-K similarity search."""

from pathlib import Path

import chromadb

from app.gemini import Embedder
from app.models import Chunk, RetrievedChunk


class VectorStore:
    def __init__(self, persist_dir: Path | str, embedder: Embedder, collection_name: str = "documents"):
        self._client = chromadb.PersistentClient(path=str(persist_dir))
        # Cosine space so that distance maps cleanly to a similarity score.
        self._collection = self._client.get_or_create_collection(
            name=collection_name, metadata={"hnsw:space": "cosine"}
        )
        self._embedder = embedder

    def add_chunks(self, chunks: list[Chunk]) -> int:
        if not chunks:
            return 0
        # Re-uploading a document replaces its old chunks instead of duplicating them.
        for source in {c.source for c in chunks}:
            self.delete_document(source)
        vectors = self._embedder.embed_documents([c.text for c in chunks])
        self._collection.add(
            ids=[c.id for c in chunks],
            embeddings=vectors,
            documents=[c.text for c in chunks],
            metadatas=[{"source": c.source, "page": c.page} for c in chunks],
        )
        return len(chunks)

    def search(self, query: str, k: int = 4) -> list[RetrievedChunk]:
        total = self._collection.count()
        if total == 0:
            return []
        result = self._collection.query(
            query_embeddings=[self._embedder.embed_query(query)],
            n_results=min(k, total),
            include=["documents", "metadatas", "distances"],
        )
        return [
            RetrievedChunk(source=meta["source"], page=int(meta["page"]), text=doc, distance=float(dist))
            for doc, meta, dist in zip(
                result["documents"][0], result["metadatas"][0], result["distances"][0], strict=True
            )
        ]

    def list_documents(self) -> list[dict]:
        metas = self._collection.get(include=["metadatas"])["metadatas"] or []
        counts: dict[str, int] = {}
        for m in metas:
            counts[m["source"]] = counts.get(m["source"], 0) + 1
        return [{"source": s, "chunks": n} for s, n in sorted(counts.items())]

    def delete_document(self, source: str) -> int:
        existing = self._collection.get(where={"source": source}, include=[])["ids"]
        if existing:
            self._collection.delete(ids=existing)
        return len(existing)
