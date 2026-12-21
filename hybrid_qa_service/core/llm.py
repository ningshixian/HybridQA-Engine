from __future__ import annotations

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
