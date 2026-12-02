# RAG Docs Q&A

[![CI](https://github.com/dksingh413/rag-docs-qa/actions/workflows/ci.yml/badge.svg)](https://github.com/dksingh413/rag-docs-qa/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

![RAG Docs Q&A](docs/cover.jpg)

Ask questions about your own PDFs and notes, and get short answers **with citations** to the
exact passages. It is retrieval augmented generation (RAG) built from first principles:
chunking, embeddings, a vector store, retrieval with score thresholds, and a grounded prompt.
Everything runs locally and for free with [Ollama](https://ollama.com).

```text
$ ragqa ingest examples/docs
Indexed 6 chunks from 3 files with ollama:nomic-embed-text -> .ragqa

$ ragqa ask "How many unused leave days can I carry forward to next year?"
You can carry forward up to 10 unused annual leave days to the next year.

  [1] leave-policy.md (score 0.76)
  [2] leave-policy.md (score 0.67)

(answer by local LLM)

$ ragqa ask "Who won the cricket world cup?"
I could not find this in the documents.
```

## How it works

```text
 files ──► load (PDF/MD/TXT) ──► chunk (sentences, ≤500 chars, 1-sentence overlap)
                                        │
                                        ▼
                         embed (nomic-embed-text via Ollama)
                                        │
                                        ▼
                    NumPy vector store (.ragqa/: vectors.npy + chunks.json)

 question ──► embed ──► cosine top-k ──► drop weak hits ──► numbered context ──► LLM ──► answer [n]
```

| Decision | Reason |
| --- | --- |
| **Sentence-aware chunking with overlap** | Chunks never cut a sentence in half, and an answer that spans two chunks is not lost. |
| **Two score filters**: an absolute cut-off per embedding model, then anything below 80% of the best hit | Out-of-scope questions return "not found" instead of a made-up answer, and weak passages do not pollute the prompt. The cut-offs were tuned on real scores (in-scope ≥ 0.60, off-topic ≤ 0.49 for nomic-embed-text). |
| **The index stores which embedder built it** | Asking with a different model than the one that built the index raises a clear error instead of silently returning garbage. |
| **A NumPy vector store** | It is a single matrix product, fast up to tens of thousands of chunks, with zero infrastructure. It sits behind an `add` / `search` interface, so pgvector, Qdrant or FAISS can replace it. |
| **Offline fallback** | Without Ollama, a feature-hashing embedder and an extractive answer (best-matching sentences, still cited) keep the tool usable. CI runs this way. |

## Quick start

```bash
git clone https://github.com/dksingh413/rag-docs-qa && cd rag-docs-qa
uv sync

# free local models (optional; without them the offline mode is used)
ollama pull nomic-embed-text && ollama pull qwen2.5:1.5b

uv run ragqa ingest examples/docs           # or any folder of your PDFs
uv run ragqa ask "What is the hotel cap per night in metro cities?"
```

### HTTP API

```bash
uv run uvicorn ragqa.api:app --reload
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "What is the daily meal allowance abroad?"}'
```

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `LLM_PROVIDER` | `auto` | `auto` uses Ollama if it is running, `none` forces offline mode |
| `CHAT_MODEL` | `qwen2.5:1.5b` | Ollama model that writes the answer |
| `EMBED_MODEL` | `nomic-embed-text` | Ollama embedding model |
| `MIN_SCORE` | `0.55` | Similarity cut-off for the Ollama embedder |
| `RAGQA_INDEX` | `.ragqa` | Index directory |

## Project layout

```text
src/ragqa/
  documents.py   loading + sentence-aware chunking
  embeddings.py  Ollama embedder + offline hashing embedder
  store.py       persistent NumPy vector store
  qa.py          retrieval, filtering, grounded prompt, extractive fallback
  cli.py / api.py
tests/           16 tests: chunking edge cases, retrieval accuracy, LLM failure, persistence, CLI
```

## Roadmap

- Hybrid search (BM25 + vectors) and a re-ranker
- An evaluation set with retrieval hit-rate and answer faithfulness scores
- Streaming answers in the API

## License

MIT © Dharmendra Kumar Singh
