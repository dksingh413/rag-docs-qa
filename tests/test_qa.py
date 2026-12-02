from pathlib import Path

import numpy as np
import pytest

from ragqa.cli import main
from ragqa.documents import Chunk, load_chunks
from ragqa.embeddings import HashEmbedder
from ragqa.qa import NOT_FOUND, ask
from ragqa.store import VectorStore

DOCS = Path(__file__).parent.parent / "examples" / "docs"


class FakeLLM:
    def __init__(self, reply: str = "", fail: bool = False) -> None:
        self.reply, self.fail, self.prompts = reply, fail, []

    def complete(self, system: str, prompt: str, *, json_mode: bool = False) -> str:
        self.prompts.append(prompt)
        if self.fail:
            raise ConnectionError("ollama down")
        return self.reply


@pytest.fixture(scope="module")
def index():
    embedder = HashEmbedder()
    chunks = load_chunks(DOCS, max_chars=300)
    store = VectorStore(embedder.name)
    store.add(chunks, embedder.embed([c.text for c in chunks]))
    return store, embedder


@pytest.mark.parametrize(
    ("question", "source", "fact"),
    [
        ("How many unused annual leave days can be carried forward?", "leave-policy.md", "10"),
        ("What is the home office allowance?", "remote-work.md", "25,000"),
        ("What is the hotel cap per night in metro cities?", "expenses.md", "6,000"),
    ],
)
def test_retrieves_right_document_offline(index, question, source, fact):
    answer = ask(question, *index)
    assert answer.sources[0].source == source
    assert fact in answer.answer
    assert "[1]" in answer.answer
    assert not answer.llm_used


def test_unrelated_question_is_not_found(index):
    answer = ask("Quantum chromodynamics gluon spin?", *index)
    assert answer.answer == NOT_FOUND
    assert answer.sources == []


def test_llm_gets_numbered_context(index):
    llm = FakeLLM("You can carry forward 10 days [1].")
    answer = ask("How many leave days carry forward?", *index, llm=llm)
    assert answer.llm_used
    assert answer.answer == "You can carry forward 10 days [1]."
    assert "[1] (leave-policy.md)" in llm.prompts[0]


def test_llm_failure_falls_back(index):
    answer = ask("How many leave days carry forward?", *index, llm=FakeLLM(fail=True))
    assert not answer.llm_used
    assert "10" in answer.answer


def test_embedder_mismatch_is_reported(index):
    store, _ = index
    with pytest.raises(ValueError, match="Re-run"):
        ask("leave?", store, HashEmbedder(dim=64))


def test_store_round_trip(tmp_path, index):
    store, embedder = index
    store.save(tmp_path)
    loaded = VectorStore.load(tmp_path)
    assert len(loaded) == len(store)
    q = embedder.embed(["hotel cap"])[0]
    assert loaded.search(q, 1)[0][0].id == store.search(q, 1)[0][0].id


def test_store_rejects_mismatched_lengths():
    store = VectorStore("x")
    with pytest.raises(ValueError):
        store.add([Chunk("a", "a", "a")], np.zeros((2, 4)))


def test_cli_ingest_and_ask(tmp_path, capsys):
    idx = str(tmp_path / "idx")
    assert main(["--no-llm", "--index", idx, "ingest", str(DOCS)]) == 0
    question = "What is the daily meal allowance abroad?"
    assert main(["--no-llm", "--index", idx, "ask", question]) == 0
    out = capsys.readouterr().out
    assert "50 USD" in out and "expenses.md" in out


def test_cli_ask_without_index(tmp_path, capsys):
    assert main(["--no-llm", "--index", str(tmp_path / "none"), "ask", "hi"]) == 1
    assert "ragqa ingest" in capsys.readouterr().err
