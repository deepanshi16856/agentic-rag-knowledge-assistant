"""Plain data containers shared across modules."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    source: str
    page: int
    index: int
    text: str

    @property
    def id(self) -> str:
        return f"{self.source}::p{self.page}::c{self.index}"


@dataclass(frozen=True)
class RetrievedChunk:
    source: str
    page: int
    text: str
    distance: float

    @property
    def score(self) -> float:
        """Cosine similarity, derived from cosine distance."""
        return round(1.0 - self.distance, 4)
