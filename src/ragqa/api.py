"""HTTP API over an existing index. Run with: uvicorn ragqa.api:app --reload"""

from __future__ import annotations

import os
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ragqa import __version__
from ragqa.embeddings import get_embedder
from ragqa.llm import get_llm
from ragqa.qa import Answer, ask
from ragqa.store import VectorStore

app = FastAPI(title="RAG Docs Q&A", version=__version__)


@lru_cache(maxsize=1)
def _store() -> VectorStore:
    return VectorStore.load(os.getenv("RAGQA_INDEX", ".ragqa"))


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=4, ge=1, le=20)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


@app.post("/ask", response_model=Answer)
def ask_endpoint(req: AskRequest) -> Answer:
    try:
        return ask(req.question, _store(), get_embedder(), llm=get_llm(), k=req.k)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
