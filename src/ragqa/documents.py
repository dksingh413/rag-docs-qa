"""Load documents and split them into overlapping chunks."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

SUPPORTED = {".pdf", ".md", ".txt"}


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    text: str


def load_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    return path.read_text(encoding="utf-8", errors="replace")


def find_files(root: str | Path) -> list[Path]:
    root = Path(root)
    if root.is_file():
        return [root] if root.suffix.lower() in SUPPORTED else []
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED)


def _sentences(paragraph: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", paragraph) if s.strip()]


def chunk_text(text: str, max_chars: int = 500, overlap: int = 1) -> list[str]:
    """Split text into chunks of whole sentences, at most `max_chars` long.

    Paragraph breaks are respected first. `overlap` is the number of trailing sentences
    repeated at the start of the next chunk, so an answer that spans a boundary is not lost.
    """
    if max_chars < 50:
        raise ValueError("max_chars must be at least 50")
    sentences: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        para = " ".join(para.split())
        if para:
            sentences.extend(_sentences(para))

    chunks: list[str] = []
    current: list[str] = []
    for sentence in sentences:
        # A single very long sentence is hard-split so no chunk exceeds the limit.
        pieces = [sentence[i : i + max_chars] for i in range(0, len(sentence), max_chars)]
        for piece in pieces:
            if current and len(" ".join([*current, piece])) > max_chars:
                chunks.append(" ".join(current))
                current = current[-overlap:] if overlap else []
                if len(" ".join([*current, piece])) > max_chars:
                    current = []
            current.append(piece)
    if current:
        chunks.append(" ".join(current))
    return chunks


def load_chunks(root: str | Path, max_chars: int = 500) -> list[Chunk]:
    root = Path(root)
    base = root if root.is_dir() else root.parent
    chunks: list[Chunk] = []
    for path in find_files(root):
        rel = path.relative_to(base).as_posix()
        for i, text in enumerate(chunk_text(load_text(path), max_chars=max_chars)):
            chunks.append(Chunk(id=f"{rel}#{i}", source=rel, text=text))
    return chunks
