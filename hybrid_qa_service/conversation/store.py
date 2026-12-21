from __future__ import annotations

import json
import re
import time
from collections import OrderedDict
from typing import Any

from hybrid_qa_service.core.models import ConversationState, ConversationTurn, utc_now

_PII_PATTERNS = (
    (re.compile(r"(?<!\d)(1[3-9]\d)\d{4}(\d{4})(?!\d)"), r"\1****\2"),
    (re.compile(r"([A-Za-z0-9._%+-])[A-Za-z0-9._%+-]*(@[A-Za-z0-9.-]+\.[A-Za-z]{2,})"), r"\1***\2"),
    (re.compile(r"(?<!\d)(\d{4})\d{10,12}(\d{2}[\dXx])(?!\d)"), r"\1**********\2"),
)


def scrub_pii(text: str) -> str:
    """Mask common PII patterns (phone numbers, emails, ID numbers) before persisting session memory."""
    for pattern, repl in _PII_PATTERNS:
        text = pattern.sub(repl, text)
    return text


class ConversationStore:
    """Redis-backed multi-turn conversation store with local LRU+TTL fallback and PII redaction."""

    def __init__(
        self,
        redis_url: str = "",
        *,
        max_turns: int = 6,
        ttl_seconds: int = 1800,
        local_cache_size: int = 256,
        redact_pii: bool = True,
        retry_cooldown_seconds: float = 30.0,
    ) -> None:
        self.redis_url = redis_url
        self.max_turns = max(1, max_turns)
        self.ttl_seconds = max(1, ttl_seconds)
        self.local_cache_size = max(1, local_cache_size)
        self.redact_pii = redact_pii
        self._retry_cooldown = retry_cooldown_seconds
        self._retry_after = 0.0
        self._redis: Any = None
        self._local: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()

    def _get_redis(self) -> Any:
        if not self.redis_url or time.monotonic() < self._retry_after:
            return None
        if self._redis is None:
            try:
                import redis

                client = redis.Redis.from_url(
                    self.redis_url, decode_responses=True, socket_connect_timeout=0.3, socket_timeout=0.3
                )
                client.ping()
                self._redis = client
            except Exception:
                self._retry_after = time.monotonic() + self._retry_cooldown
                return None
        return self._redis

    def get_state(self, session_id: str) -> ConversationState:
        client = self._get_redis()
        if client is not None:
            try:
                raw = client.get(f"hybrid_qa:conv:{session_id}")
                if raw:
                    return ConversationState.from_dict(json.loads(raw))
            except Exception:
                self._retry_after = time.monotonic() + self._retry_cooldown
                self._redis = None
        entry = self._local.get(session_id)
        if entry is not None:
            if entry[0] >= time.monotonic():
                self._local.move_to_end(session_id)
                return ConversationState.from_dict(entry[1])
            self._local.pop(session_id, None)
        return ConversationState(session_id=session_id)

    def save_state(self, state: ConversationState) -> None:
        state.updated_at = utc_now().isoformat()
        payload = state.to_dict()
        self._local[state.session_id] = (time.monotonic() + self.ttl_seconds, payload)
        self._local.move_to_end(state.session_id)
        while len(self._local) > self.local_cache_size:
            self._local.popitem(last=False)
        client = self._get_redis()
        if client is not None:
            try:
                client.setex(
                    f"hybrid_qa:conv:{state.session_id}", self.ttl_seconds, json.dumps(payload, ensure_ascii=False)
                )
            except Exception:
                self._retry_after = time.monotonic() + self._retry_cooldown
                self._redis = None

    def append_turn(self, session_id: str, role: str, content: str) -> ConversationState:
        state = self.get_state(session_id)
        state.turns.append(ConversationTurn(role=role, content=scrub_pii(content) if self.redact_pii else content))
        max_msgs = self.max_turns * 2
        if len(state.turns) > max_msgs:
            dropped_users = [t.content for t in state.turns[:-max_msgs] if t.role == "user"]
            state.turns = state.turns[-max_msgs:]
            if dropped_users:
                prefix = f"{state.summary}; " if state.summary else ""
                state.summary = (prefix + "; ".join(dropped_users))[-300:]
        self.save_state(state)
        return state

    def clear(self, session_id: str) -> None:
        self._local.pop(session_id, None)
        client = self._get_redis()
        if client is not None:
            try:
                client.delete(f"hybrid_qa:conv:{session_id}")
            except Exception:
                pass

    def close(self) -> None:
        if self._redis is not None:
            try:
                self._redis.close()
            except Exception:
                pass
            self._redis = None
