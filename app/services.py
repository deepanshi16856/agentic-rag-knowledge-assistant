"""Wires settings, embedder, vector store and agent together."""

from dataclasses import dataclass

from app.agent import RagAgent
from app.config import Settings, get_settings
from app.gemini import GeminiEmbedder, GeminiLLM
from app.vectorstore import VectorStore


@dataclass
class Services:
    settings: Settings
    store: VectorStore
    agent: RagAgent


def build_services(settings: Settings | None = None) -> Services:
    settings = settings or get_settings()
    embedder = GeminiEmbedder(settings.gemini_api_key, settings.embedding_model)
    llm = GeminiLLM(settings.gemini_api_key, settings.llm_model)
    store = VectorStore(settings.chroma_dir, embedder, settings.collection_name)
    agent = RagAgent(store, llm, top_k=settings.top_k, max_distance=settings.max_distance)
    return Services(settings=settings, store=store, agent=agent)
