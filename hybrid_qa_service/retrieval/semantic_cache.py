from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import numpy as np

from hybrid_qa_service.core.interfaces import TextEncoder
from hybrid_qa_service.core.text import normalize_query

_DYNAMIC_ID_RE = re.compile(r"\b(?:ORD|SF|VIN|SN)[-_]?[A-Z0-9]{4,}\b|\b\d{6,}\b", re.IGNORECASE)
_NUM_MARKER_RE = re.compile(r"\d+(?:\.\d+)?")
_QUALIFIER_MARKERS = ("超过", "未", "不", "已过", "失败", "异常", "免费", "付费", "旧版", "新版", "vip", "黑卡")


def _extract_parity_signature(query: str) -> tuple[frozenset[str], frozenset[str]]:
    lower = query.lower()
    numbers = frozenset(_NUM_MARKER_RE.findall(lower))
    qualifiers = frozenset(marker for marker in _QUALIFIER_MARKERS if marker in lower)
    return numbers, qualifiers


@dataclass
class _SemanticCacheEntry:
    query: str
    vector: np.ndarray
    numbers: frozenset[str]
    qualifiers: frozenset[str]
    payload: dict[str, Any]
    index_version: str
    expires_at: float


class SemanticAnswerCache:
    """Versioned, ACL-isolated semantic answer cache with numeric & qualifier parity guard."""

    def __init__(
        self,
        encoder: TextEncoder,
        *,
        enabled: bool = True,
        similarity_threshold: float = 0.94,
        max_entries: int = 512,
        ttl_seconds: int = 300,
        require_numeric_parity: bool = True,
    ) -> None:
        self.encoder = encoder
        self.enabled = enabled
        self.similarity_threshold = similarity_threshold
        self.max_entries = max(1, max_entries)
        self.ttl_seconds = ttl_seconds
        self.require_numeric_parity = require_numeric_parity
        self._lock = threading.Lock()
        self._buckets: OrderedDict[str, list[_SemanticCacheEntry]] = OrderedDict()
        self._hits = 0
        self._misses = 0

    @staticmethod
    def _namespace(
        *,
        index_version: str,
        tenant: str,
        acl_groups: list[str] | None,
        filters: dict[str, Any] | None,
        route_name: str | None,
    ) -> str:
        acl_norm = sorted({str(g) for g in (acl_groups or [])})
        payload = json.dumps(
            {
                "v": index_version,
                "t": tenant,
                "acl": acl_norm,
                "f": filters or {},
                "r": route_name,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @staticmethod
    def is_eligible(
        query: str,
        *,
        history: list[dict[str, str]] | None,
        route_name: str | None,
        escalated: bool = False,
        guardrail_triggered: bool = False,
    ) -> bool:
        if route_name != "faq_rag":
            return False
        if history:
            return False
        if escalated or guardrail_triggered:
            return False
        if _DYNAMIC_ID_RE.search(query):
            return False
        return bool(query.strip())

    def _encode_unit(self, text: str) -> np.ndarray | None:
        vectors = np.asarray(self.encoder.encode_documents([normalize_query(text)]), dtype=np.float32)
        if vectors.size == 0:
            return None
        vec = vectors[0]
        norm = float(np.linalg.norm(vec))
        if norm <= 0.0:
            return None
        return vec / norm

    def _total_entries(self) -> int:
        return sum(len(entries) for entries in self._buckets.values())

    def _evict_if_needed(self) -> None:
        while self._total_entries() > self.max_entries and self._buckets:
            oldest_key, entries = next(iter(self._buckets.items()))
            if entries:
                entries.pop(0)
            if not entries:
                self._buckets.pop(oldest_key, None)

    def lookup(
        self,
        query: str,
        *,
        index_version: str,
        tenant: str,
        acl_groups: list[str] | None,
        filters: dict[str, Any] | None,
        route_name: str | None,
        history: list[dict[str, str]] | None,
    ) -> tuple[dict[str, Any] | None, float]:
        if not self.enabled or not self.is_eligible(query, history=history, route_name=route_name):
            return None, 0.0
        ns = self._namespace(
            index_version=index_version,
            tenant=tenant,
            acl_groups=acl_groups,
            filters=filters,
            route_name=route_name,
        )
        now = time.monotonic()
        with self._lock:
            entries = self._buckets.get(ns)
            if not entries:
                self._misses += 1
                return None, 0.0
            valid = [entry for entry in entries if entry.expires_at > now and entry.index_version == index_version]
            self._buckets[ns] = valid
            if not valid:
                self._buckets.pop(ns, None)
                self._misses += 1
                return None, 0.0
            snapshot = list(valid)

        query_vec = self._encode_unit(query)
        if query_vec is None:
            with self._lock:
                self._misses += 1
            return None, 0.0
        q_nums, q_quals = _extract_parity_signature(query)

        best_entry: _SemanticCacheEntry | None = None
        best_sim = -1.0
        for entry in snapshot:
            if entry.vector.shape != query_vec.shape:
                continue
            if self.require_numeric_parity and (entry.numbers != q_nums or entry.qualifiers != q_quals):
                continue
            sim = float(np.dot(entry.vector, query_vec))
            if sim > best_sim:
                best_sim = sim
                best_entry = entry

        if best_entry is not None and best_sim >= self.similarity_threshold:
            with self._lock:
                self._hits += 1
            return dict(best_entry.payload), round(best_sim, 4)

        with self._lock:
            self._misses += 1
        return None, round(max(0.0, best_sim), 4)

    def store(
        self,
        query: str,
        payload: dict[str, Any],
        *,
        index_version: str,
        tenant: str,
        acl_groups: list[str] | None,
        filters: dict[str, Any] | None,
        route_name: str | None,
        history: list[dict[str, str]] | None,
    ) -> bool:
        if not self.enabled or not self.is_eligible(
            query,
            history=history,
            route_name=route_name,
            escalated=bool(payload.get("escalated")),
            guardrail_triggered=bool(payload.get("guardrail_triggered")),
        ):
            return False
        if payload.get("confidence_level") not in {"high", "medium"}:
            return False
        query_vec = self._encode_unit(query)
        if query_vec is None:
            return False
        ns = self._namespace(
            index_version=index_version,
            tenant=tenant,
            acl_groups=acl_groups,
            filters=filters,
            route_name=route_name,
        )
        nums, quals = _extract_parity_signature(query)
        norm_q = normalize_query(query)
        entry = _SemanticCacheEntry(
            query=query,
            vector=query_vec,
            numbers=nums,
            qualifiers=quals,
            payload=dict(payload),
            index_version=index_version,
            expires_at=time.monotonic() + self.ttl_seconds,
        )
        with self._lock:
            bucket = self._buckets.setdefault(ns, [])
            for idx, existing in enumerate(bucket):
                if normalize_query(existing.query) == norm_q:
                    bucket[idx] = entry
                    break
            else:
                bucket.append(entry)
            self._buckets.move_to_end(ns)
            self._evict_if_needed()
        return True

    def invalidate_version(self, index_version: str) -> None:
        with self._lock:
            for key in list(self._buckets.keys()):
                remaining = [entry for entry in self._buckets[key] if entry.index_version != index_version]
                if remaining:
                    self._buckets[key] = remaining
                else:
                    self._buckets.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._buckets.clear()
            self._hits = 0
            self._misses = 0

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total = self._hits + self._misses
            return {
                "enabled": self.enabled,
                "entries": self._total_entries(),
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": round(self._hits / total, 4) if total else 0.0,
                "similarity_threshold": self.similarity_threshold,
            }
