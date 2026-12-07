"""Pydantic request/response models for the REST API."""

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20, description="Override the default Top-K.")


class SourceRef(BaseModel):
    source: str
    page: int
    score: float = Field(description="Cosine similarity (higher is closer).")
    snippet: str


class TraceStep(BaseModel):
    node: str
    detail: str
    ms: float


class QueryResponse(BaseModel):
    answer: str
    route: str
    sources: list[SourceRef]
    trace: list[TraceStep]


class DocumentInfo(BaseModel):
    source: str
    chunks: int


class IngestResponse(BaseModel):
    source: str
    pages: int
    chunks: int
