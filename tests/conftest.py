from pathlib import Path

import pytest

from app.vectorstore import VectorStore
from tests.fakes import HashingEmbedder

SAMPLES = Path(__file__).resolve().parent.parent / "data" / "samples"


@pytest.fixture
def samples_dir() -> Path:
    if not list(SAMPLES.glob("*.pdf")):
        pytest.skip("Run `python scripts/make_sample_pdfs.py` first")
    return SAMPLES


@pytest.fixture
def store(tmp_path) -> VectorStore:
    return VectorStore(tmp_path / "chroma", HashingEmbedder(), "test")
