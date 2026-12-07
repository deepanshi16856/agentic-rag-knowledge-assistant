"""Thin wrappers around the Gemini API (google-genai SDK).

Both classes sit behind small interfaces (``embed_documents`` / ``embed_query``
and ``generate``) so tests and the evaluation script can swap in fakes.
"""

from typing import Protocol

from google import genai
from google.genai import types


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class LLM(Protocol):
    def generate(self, prompt: str, system: str | None = None, json_mode: bool = False) -> str: ...


def _client(api_key: str) -> genai.Client:
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set. Copy .env.example to .env and add your key.")
    return genai.Client(api_key=api_key)


class GeminiEmbedder:
    BATCH_SIZE = 50

    def __init__(self, api_key: str, model: str) -> None:
        self._client = _client(api_key)
        self._model = model

    def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.BATCH_SIZE):
            batch = texts[i : i + self.BATCH_SIZE]
            resp = self._client.models.embed_content(
                model=self._model,
                contents=batch,
                config=types.EmbedContentConfig(task_type=task_type),
            )
            vectors.extend(list(e.values) for e in resp.embeddings)
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "RETRIEVAL_QUERY")[0]


class GeminiLLM:
    def __init__(self, api_key: str, model: str) -> None:
        self._client = _client(api_key)
        self._model = model

    def generate(self, prompt: str, system: str | None = None, json_mode: bool = False) -> str:
        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=0.0,
            response_mime_type="application/json" if json_mode else None,
        )
        resp = self._client.models.generate_content(
            model=self._model, contents=prompt, config=config
        )
        return resp.text or ""
