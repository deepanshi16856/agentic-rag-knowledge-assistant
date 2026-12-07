"""Offline stand-ins for Gemini so tests run without network or API keys."""

import hashlib
import json
import math
import re


class HashingEmbedder:
    """Deterministic bag-of-words embedding: similar wording gives similar vectors."""

    DIM = 512

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.DIM
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            idx = int(hashlib.md5(word.encode()).hexdigest(), 16) % self.DIM
            v[idx] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


class ScriptedLLM:
    """Returns a fixed routing decision and a canned answer; records prompts."""

    def __init__(self, tool: str = "search_documents", answer: str = "Fake answer [doc.pdf, p.1]."):
        self.tool = tool
        self.answer = answer
        self.calls: list[dict] = []

    def generate(self, prompt: str, system: str | None = None, json_mode: bool = False) -> str:
        self.calls.append({"prompt": prompt, "system": system, "json_mode": json_mode})
        if json_mode:
            return json.dumps({"tool": self.tool, "query": prompt})
        return self.answer
