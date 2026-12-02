"""Minimal LLM client.

Uses a local Ollama server when one is reachable, so the project runs for free with no
API key. When Ollama is not running (CI, a fresh laptop), `get_llm()` returns None and the
callers fall back to an extractive answer.

Environment variables:
    LLM_PROVIDER  auto (default) | ollama | none
    OLLAMA_URL    default http://localhost:11434
    CHAT_MODEL    default qwen2.5:1.5b
    LLM_TIMEOUT   seconds, default 300 (small CPU-only machines are slow)
"""

from __future__ import annotations

import json
import os
from typing import Any, Protocol

import httpx


class LLM(Protocol):
    def complete(self, system: str, prompt: str, *, json_mode: bool = False) -> str: ...


class OllamaLLM:
    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
    ) -> None:
        self.model = model or os.getenv("CHAT_MODEL", "qwen2.5:1.5b")
        self.base_url = (base_url or os.getenv("OLLAMA_URL", "http://localhost:11434")).rstrip("/")
        self.timeout = timeout or float(os.getenv("LLM_TIMEOUT", "300"))

    def complete(self, system: str, prompt: str, *, json_mode: bool = False) -> str:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "options": {"temperature": 0.2},
        }
        if json_mode:
            body["format"] = "json"
        resp = httpx.post(f"{self.base_url}/api/chat", json=body, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()["message"]["content"]


def ollama_available(base_url: str | None = None) -> bool:
    url = (base_url or os.getenv("OLLAMA_URL", "http://localhost:11434")).rstrip("/")
    try:
        return httpx.get(f"{url}/api/version", timeout=1.0).status_code == 200
    except httpx.HTTPError:
        return False


def get_llm() -> LLM | None:
    provider = os.getenv("LLM_PROVIDER", "auto").lower()
    if provider == "none":
        return None
    if provider == "ollama" or ollama_available():
        return OllamaLLM()
    return None


def parse_json(text: str) -> dict[str, Any] | None:
    """Parse a JSON object from model output, tolerating code fences and leading prose."""
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text.split("\n", 1)[1] if "\n" in text else text
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None
