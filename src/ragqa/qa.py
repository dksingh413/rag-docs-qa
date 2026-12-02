"""Answer questions from the indexed documents, with citations."""

from __future__ import annotations

import re

from pydantic import BaseModel

from ragqa.embeddings import Embedder, tokenize
from ragqa.llm import LLM
from ragqa.store import VectorStore

NOT_FOUND = "I could not find this in the documents."
RELATIVE_CUTOFF = 0.8

SYSTEM_PROMPT = (
    "You answer questions using ONLY the numbered context passages. "
    "Cite the passages you used like [1] or [2]. "
    f'If the answer is not in the context, reply exactly: "{NOT_FOUND}" '
    "Answer in one or two complete sentences, short and factual."
)


class Source(BaseModel):
    n: int
    source: str
    chunk_id: str
    score: float
    snippet: str


class Answer(BaseModel):
    question: str
    answer: str
    sources: list[Source]
    llm_used: bool


def _extractive_answer(question: str, passages: list[str]) -> str:
    """Pick the passage sentences that share the most words with the question."""
    q_terms = set(tokenize(question))
    scored: list[tuple[int, int, str]] = []
    for n, passage in enumerate(passages, 1):
        for sentence in re.split(r"(?<=[.!?])\s+", passage):
            overlap = len(q_terms & set(tokenize(sentence)))
            if overlap:
                scored.append((overlap, n, sentence.strip()))
    if not scored:
        return NOT_FOUND
    scored.sort(key=lambda x: -x[0])
    best = scored[0][0]
    picked = [f"{s} [{n}]" for score, n, s in scored[:2] if score >= max(1, best - 1)]
    return " ".join(picked)


def ask(
    question: str,
    store: VectorStore,
    embedder: Embedder,
    llm: LLM | None = None,
    k: int = 4,
    min_score: float | None = None,
) -> Answer:
    question = question.strip()
    if not question:
        raise ValueError("Question is empty.")
    if store.embedder_name != embedder.name:
        raise ValueError(
            f"Index was built with {store.embedder_name} but the current embedder is "
            f"{embedder.name}. Re-run `ragqa ingest`."
        )

    cutoff = embedder.min_score if min_score is None else min_score
    hits = [(c, s) for c, s in store.search(embedder.embed([question])[0], k=k) if s >= cutoff]
    # Drop passages far weaker than the best match; they add noise to the prompt and citations.
    if hits:
        hits = [(c, s) for c, s in hits if s >= RELATIVE_CUTOFF * hits[0][1]]
    sources = [
        Source(n=i, source=c.source, chunk_id=c.id, score=round(s, 3), snippet=c.text[:160])
        for i, (c, s) in enumerate(hits, 1)
    ]
    if not hits:
        return Answer(question=question, answer=NOT_FOUND, sources=[], llm_used=False)

    passages = [c.text for c, _ in hits]
    if llm is not None:
        context = "\n\n".join(f"[{i}] ({c.source}) {c.text}" for i, (c, _) in enumerate(hits, 1))
        try:
            text = llm.complete(SYSTEM_PROMPT, f"Context:\n{context}\n\nQuestion: {question}")
            if text.strip():
                return Answer(question=question, answer=text.strip(), sources=sources,
                              llm_used=True)
        except Exception:  # fall back to the extractive answer on any model failure
            pass
    return Answer(
        question=question,
        answer=_extractive_answer(question, passages),
        sources=sources,
        llm_used=False,
    )
