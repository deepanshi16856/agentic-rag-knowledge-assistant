"""Central configuration, loaded from environment variables or a .env file."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    gemini_api_key: str = ""
    llm_model: str = "gemini-2.5-flash"
    embedding_model: str = "gemini-embedding-001"

    chroma_dir: Path = Path("data/chroma")
    upload_dir: Path = Path("data/uploads")
    collection_name: str = "documents"

    chunk_size: int = 1000
    chunk_overlap: int = 200
    top_k: int = 4
    # Cosine distance (0 = identical, 2 = opposite). Chunks farther than this are
    # treated as irrelevant and the assistant refuses instead of guessing.
    max_distance: float = 0.75

    max_upload_mb: int = 20


@lru_cache
def get_settings() -> Settings:
    return Settings()
