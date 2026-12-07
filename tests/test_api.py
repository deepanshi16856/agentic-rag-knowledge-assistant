import pytest
from fastapi.testclient import TestClient

from app.agent import RagAgent
from app.api import create_app
from app.config import Settings
from app.services import Services
from app.vectorstore import VectorStore
from tests.fakes import HashingEmbedder, ScriptedLLM


@pytest.fixture
def client(tmp_path):
    settings = Settings(chroma_dir=tmp_path / "chroma", upload_dir=tmp_path / "uploads", max_distance=0.9)
    store = VectorStore(settings.chroma_dir, HashingEmbedder(), "api-test")
    agent = RagAgent(store, ScriptedLLM(), top_k=3, max_distance=settings.max_distance)
    return TestClient(create_app(Services(settings, store, agent)))


def upload(client, path):
    with path.open("rb") as f:
        return client.post("/documents", files={"file": (path.name, f, "application/pdf")})


def test_health_works_without_api_key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    assert TestClient(create_app()).get("/health").json() == {"status": "ok"}


def test_missing_api_key_gives_503_not_crash(monkeypatch, tmp_path):
    from app import config

    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("CHROMA_DIR", str(tmp_path))
    config.get_settings.cache_clear()
    assert TestClient(create_app()).get("/documents").status_code == 503
    config.get_settings.cache_clear()


def test_full_flow(client, samples_dir):
    pdf = samples_dir / "acme_leave_policy.pdf"
    resp = upload(client, pdf)
    assert resp.status_code == 201 and resp.json()["pages"] == 2

    assert client.get("/documents").json()[0]["source"] == pdf.name

    q = client.post("/query", json={"question": "How many days of annual leave?"})
    body = q.json()
    assert q.status_code == 200
    assert body["sources"][0]["source"] == pdf.name
    assert body["trace"][0]["node"] == "route"

    assert client.delete(f"/documents/{pdf.name}").status_code == 200
    assert client.delete(f"/documents/{pdf.name}").status_code == 404


def test_rejects_non_pdf(client):
    resp = client.post("/documents", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert resp.status_code == 415


def test_rejects_fake_pdf(client):
    resp = client.post("/documents", files={"file": ("fake.pdf", b"not a pdf", "application/pdf")})
    assert resp.status_code == 415


def test_path_traversal_filename_is_sanitised(client, samples_dir, tmp_path):
    pdf = samples_dir / "acme_leave_policy.pdf"
    with pdf.open("rb") as f:
        resp = client.post("/documents", files={"file": ("../../evil.pdf", f, "application/pdf")})
    assert resp.status_code == 201 and resp.json()["source"] == "evil.pdf"
    assert not (tmp_path.parent / "evil.pdf").exists()


def test_query_validation(client):
    assert client.post("/query", json={"question": ""}).status_code == 422
    assert client.post("/query", json={"question": "hi", "top_k": 99}).status_code == 422
