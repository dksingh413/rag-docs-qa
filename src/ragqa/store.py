"""A small persistent vector store backed by NumPy.

Vectors are L2-normalised, so cosine similarity is a single matrix-vector product. That is
fast enough for tens of thousands of chunks; beyond that, swap in pgvector, Qdrant or FAISS
behind the same `add` / `search` interface.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ragqa.documents import Chunk


class VectorStore:
    def __init__(self, embedder_name: str) -> None:
        self.embedder_name = embedder_name
        self.chunks: list[Chunk] = []
        self.vectors: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.chunks)

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        if not chunks:
            return
        self.chunks.extend(chunks)
        self.vectors = vectors if self.vectors is None else np.vstack([self.vectors, vectors])

    def search(self, query_vector: np.ndarray, k: int = 4) -> list[tuple[Chunk, float]]:
        if self.vectors is None or not self.chunks:
            return []
        scores = self.vectors @ query_vector.astype(np.float32)
        top = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in top]

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        vectors = self.vectors if self.vectors is not None else np.zeros(0)
        np.save(directory / "vectors.npy", vectors)
        (directory / "chunks.json").write_text(
            json.dumps([asdict(c) for c in self.chunks], ensure_ascii=False)
        )
        (directory / "meta.json").write_text(json.dumps({"embedder": self.embedder_name}))

    @classmethod
    def load(cls, directory: str | Path) -> VectorStore:
        directory = Path(directory)
        meta_file = directory / "meta.json"
        if not meta_file.exists():
            raise FileNotFoundError(f"No index at {directory}. Run `ragqa ingest` first.")
        store = cls(json.loads(meta_file.read_text())["embedder"])
        store.chunks = [Chunk(**c) for c in json.loads((directory / "chunks.json").read_text())]
        vectors = np.load(directory / "vectors.npy")
        store.vectors = vectors if store.chunks else None
        return store
