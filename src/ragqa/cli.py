"""Command line: `ragqa ingest PATH` then `ragqa ask "question"`."""

from __future__ import annotations

import argparse
import os
import sys

from ragqa.documents import load_chunks
from ragqa.embeddings import get_embedder
from ragqa.llm import get_llm
from ragqa.qa import ask
from ragqa.store import VectorStore

DEFAULT_INDEX = os.getenv("RAGQA_INDEX", ".ragqa")


def cmd_ingest(args: argparse.Namespace) -> int:
    chunks = load_chunks(args.path, max_chars=args.chunk_size)
    if not chunks:
        print(f"error: no .pdf/.md/.txt files with text under {args.path}", file=sys.stderr)
        return 1
    embedder = get_embedder()
    store = VectorStore(embedder.name)
    store.add(chunks, embedder.embed([c.text for c in chunks]))
    store.save(args.index)
    files = len({c.source for c in chunks})
    print(f"Indexed {len(chunks)} chunks from {files} files with {embedder.name} -> {args.index}")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    store = VectorStore.load(args.index)
    answer = ask(args.question, store, get_embedder(), llm=get_llm(), k=args.k)
    if args.json:
        print(answer.model_dump_json(indent=2))
        return 0
    print(answer.answer, "\n")
    for s in answer.sources:
        print(f"  [{s.n}] {s.source} (score {s.score:.2f})")
    print(f"\n(answer by {'local LLM' if answer.llm_used else 'extractive fallback'})")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ragqa", description=__doc__)
    parser.add_argument("--index", default=DEFAULT_INDEX, help="Index directory")
    parser.add_argument("--no-llm", action="store_true", help="Offline mode, no Ollama")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Index a file or folder")
    p_ingest.add_argument("path")
    p_ingest.add_argument("--chunk-size", type=int, default=500)
    p_ingest.set_defaults(func=cmd_ingest)

    p_ask = sub.add_parser("ask", help="Ask a question")
    p_ask.add_argument("question")
    p_ask.add_argument("-k", type=int, default=4, help="Passages to retrieve")
    p_ask.add_argument("--json", action="store_true")
    p_ask.set_defaults(func=cmd_ask)

    args = parser.parse_args(argv)
    if args.no_llm:
        os.environ["LLM_PROVIDER"] = "none"
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
