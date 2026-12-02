"""Text embeddings.

* OllamaEmbedder: a real embedding model (nomic-embed-text by default) on a local Ollama
  server. Free, private, no API key.
* HashEmbedder: an offline fallback using feature hashing of words and word pairs. It has no
  semantic understanding, but it is fast, deterministic and good enough for keyword-heavy
  questions, so the project still works in CI or on a machine without Ollama.
"""

from __future__ import annotations

import hashlib
import os
import re
from typing import Protocol

import httpx
import numpy as np

from ragqa.llm import ollama_available


class Embedder(Protocol):
    name: str
    # Cosine similarity below which a passage is treated as unrelated. Each model has its
    # own score range, so the cut-off is tuned per embedder on the example questions.
    min_score: float

    def embed(self, texts: list[str]) -> np.ndarray: ...


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (vectors / norms).astype(np.float32)


class OllamaEmbedder:
    def __init__(self, model: str | None = None, base_url: str | None = None) -> None:
        self.model = model or os.getenv("EMBED_MODEL", "nomic-embed-text")
        self.base_url = (base_url or os.getenv("OLLAMA_URL", "http://localhost:11434")).rstrip("/")
        self.name = f"ollama:{self.model}"
        self.min_score = float(os.getenv("MIN_SCORE", "0.55"))

    def embed(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        out: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            resp = httpx.post(
                f"{self.base_url}/api/embed",
                json={"model": self.model, "input": texts[i : i + batch_size]},
                timeout=300,
            )
            resp.raise_for_status()
            out.extend(resp.json()["embeddings"])
        return _normalize(np.array(out, dtype=np.float32))


STOP = set("a an and are as at be by for from how i in is it of on or that the this to was what "
           "when where which who why will with do does can my our your we you".split())


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


class HashEmbedder:
    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim
        self.name = f"hash:{dim}"
        self.min_score = 0.1

    def _bucket(self, feature: str) -> int:
        return int.from_bytes(hashlib.md5(feature.encode()).digest()[:4], "little") % self.dim

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            words = tokenize(text)
            for feature in [*words, *(f"{a}_{b}" for a, b in zip(words, words[1:], strict=False))]:
                vectors[row, self._bucket(feature)] += 1.0
        return _normalize(np.log1p(vectors))


def get_embedder() -> Embedder:
    provider = os.getenv("LLM_PROVIDER", "auto").lower()
    if provider == "ollama" or (provider == "auto" and ollama_available()):
        return OllamaEmbedder()
    return HashEmbedder()
