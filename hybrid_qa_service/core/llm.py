from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import httpx


def chat_completion(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    timeout_seconds: float = 5.0,
    temperature: float = 0.0,
    max_tokens: int | None = None,
) -> str:
    """Shared OpenAI-compatible chat completion HTTP helper."""
    payload: dict[str, Any] = {"model": model, "temperature": temperature, "messages": messages}
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    with httpx.Client(timeout=timeout_seconds, trust_env=False) as client:
        resp = client.post(
            f"{base_url.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json=payload,
        )
        resp.raise_for_status()
        return str(resp.json()["choices"][0]["message"]["content"]).strip()


def chat_completion_stream(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    timeout_seconds: float = 15.0,
    temperature: float = 0.1,
    max_tokens: int | None = None,
) -> Iterator[str]:
    """Stream delta tokens from an OpenAI-compatible /chat/completions SSE endpoint."""
    payload: dict[str, Any] = {
        "model": model,
        "temperature": temperature,
        "messages": messages,
        "stream": True,
    }
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    with httpx.Client(timeout=timeout_seconds, trust_env=False) as client:
        with client.stream(
            "POST",
            f"{base_url.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json=payload,
        ) as resp:
            resp.raise_for_status()
            for raw_line in resp.iter_lines():
                line = raw_line.strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                chunk = json.loads(data_str)
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = (choices[0].get("delta") or {}).get("content")
                if delta:
                    yield str(delta)
