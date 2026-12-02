from pathlib import Path

import pytest

from ragqa.documents import chunk_text, find_files, load_chunks

DOCS = Path(__file__).parent.parent / "examples" / "docs"


def test_chunks_respect_max_size_and_keep_all_text():
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    chunks = chunk_text(text, max_chars=200, overlap=0)
    assert all(len(c) <= 200 for c in chunks)
    assert "Sentence number 0 " in chunks[0]
    assert "Sentence number 199 is here." in chunks[-1]


def test_overlap_repeats_last_sentence():
    text = " ".join(f"S{i} ends here." for i in range(40))
    chunks = chunk_text(text, max_chars=100, overlap=1)
    last_of_first = chunks[0].split(". ")[-1].rstrip(".")
    assert chunks[1].startswith(last_of_first)


def test_very_long_sentence_is_hard_split():
    chunks = chunk_text("x" * 500, max_chars=100)
    assert len(chunks) == 5
    assert all(len(c) <= 100 for c in chunks)


def test_rejects_tiny_chunk_size():
    with pytest.raises(ValueError):
        chunk_text("hello", max_chars=10)


def test_load_example_docs():
    assert len(find_files(DOCS)) == 3
    chunks = load_chunks(DOCS)
    assert {c.source for c in chunks} == {"expenses.md", "leave-policy.md", "remote-work.md"}
    assert len({c.id for c in chunks}) == len(chunks)
