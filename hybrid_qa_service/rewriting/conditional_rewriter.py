from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import yaml

from hybrid_qa_service.core.llm import chat_completion
from hybrid_qa_service.core.models import RewriteResult
from hybrid_qa_service.core.text import normalize_query

logger = logging.getLogger(__name__)

_COREF_MARKERS = (
    "它",
    "这个",
    "那个",
    "上述",
    "上面",
    "前面",
    "这里",
    "那里",
    "怎么操作",
    "在哪里",
    "点进去",
    "还需要",
    "然后呢",
    "it",
    "that",
    "this",
)
_SUBQUERY_SPLIT_RE = re.compile(r"[；;]|(?:另外|顺便|还有|以及|同时)[，,]?")


class ConditionalQueryRewriter:
    """Conditional query rewriter with Skip Gate, coreference, glossary, Self-Query, and sub-queries."""

    def __init__(
        self,
        *,
        glossary: dict[str, str] | None = None,
        self_query_rules: dict[str, dict[str, list[str]]] | None = None,
        enable_self_query: bool = True,
        enable_sub_queries: bool = True,
        llm_enabled: bool = False,
        llm_base_url: str = "",
        llm_api_key: str = "",
        llm_model: str = "",
        llm_timeout_seconds: float = 3.0,
        max_output_tokens: int = 64,
    ) -> None:
        self.glossary = {k.upper(): v for k, v in (glossary or {}).items()}
        self.self_query_rules = self_query_rules or {}
        self.enable_self_query = enable_self_query
        self.enable_sub_queries = enable_sub_queries
        self.llm_enabled = llm_enabled
        self.llm_base_url = llm_base_url.rstrip("/")
        self.llm_api_key = llm_api_key
        self.llm_model = llm_model or "gpt-4o-mini"
        self.llm_timeout_seconds = llm_timeout_seconds
        self.max_output_tokens = max_output_tokens

    def _match_glossary(self, query: str) -> dict[str, str]:
        upper = query.upper()
        return {
            term: defn
            for term, defn in self.glossary.items()
            if re.search(rf"(?<![A-Z0-9]){re.escape(term)}(?![A-Z0-9])", upper)
        }

    def _extract_filters(self, query: str) -> dict[str, Any]:
        if not self.enable_self_query or not self.self_query_rules:
            return {}
        norm = normalize_query(query)
        extracted: dict[str, Any] = {}
        for field_name, value_map in self.self_query_rules.items():
            best = max(
                ((val, sum(1 for kw in kws if kw.lower() in norm)) for val, kws in value_map.items()),
                key=lambda pair: pair[1],
                default=("", 0),
            )
            if best[1] > 0:
                extracted[field_name] = best[0]
        return extracted

    def _split_sub_queries(self, query: str) -> list[str]:
        if not self.enable_sub_queries:
            return []
        parts = [p.strip(" ，,。?？") for p in _SUBQUERY_SPLIT_RE.split(query) if p.strip(" ，,。?？")]
        return parts[:4] if len(parts) >= 2 and all(len(p) >= 4 for p in parts) else []

    def _resolve_coref_llm(self, query: str, history: list[dict[str, str]]) -> str | None:
        if not (self.llm_enabled and self.llm_base_url and self.llm_api_key):
            return None
        try:
            hist_text = "\n".join(f"{t.get('role', 'user')}: {t.get('content', '')}" for t in history[-4:])
            return (
                chat_completion(
                    base_url=self.llm_base_url,
                    api_key=self.llm_api_key,
                    model=self.llm_model,
                    timeout_seconds=self.llm_timeout_seconds,
                    max_tokens=self.max_output_tokens,
                    messages=[
                        {
                            "role": "system",
                            "content": "Rewrite follow-up into a standalone search query. Output query only.",
                        },
                        {"role": "user", "content": f"History:\n{hist_text}\nFollow-up: {query}"},
                    ],
                )
                or None
            )
        except Exception as exc:
            logger.warning("LLM query rewrite failed; using deterministic coreference: %s", exc)
            return None

    def rewrite(self, query: str, history: list[dict[str, str]] | None = None) -> RewriteResult:
        rewritten = query.strip()
        norm = normalize_query(rewritten)
        needs_coref = bool(history) and (len(norm) <= 8 or any(m in norm for m in _COREF_MARKERS))
        glossary_hits = self._match_glossary(rewritten)
        sub_queries = self._split_sub_queries(rewritten)
        extracted_filters = self._extract_filters(rewritten)

        if not needs_coref and not glossary_hits and not sub_queries:
            return RewriteResult(query, rewritten, True, ["skip_gate_clear_single_turn"], {}, extracted_filters, [])

        reasons: list[str] = []
        if needs_coref and history:
            llm_out = self._resolve_coref_llm(rewritten, history)
            if llm_out:
                rewritten = llm_out
                reasons.append("llm_coreference_resolved")
            else:
                prev_users = [
                    str(t.get("content", "")).strip() for t in history if t.get("role") == "user" and t.get("content")
                ]
                if prev_users:
                    rewritten = f"{prev_users[-1]} {rewritten}"
                    reasons.append("deterministic_coreference_resolved")
                    glossary_hits = self._match_glossary(rewritten)
                    extracted_filters = self._extract_filters(rewritten)

        if glossary_hits:
            rewritten = f"{rewritten} " + " ".join(f"{t}({d})" for t, d in glossary_hits.items())
            reasons.append("glossary_expanded")
        if sub_queries:
            reasons.append("sub_query_decomposed")
        return RewriteResult(query, rewritten, False, reasons, glossary_hits, extracted_filters, sub_queries)

    @classmethod
    def from_yaml(cls, path: str | Path, **kwargs: object) -> ConditionalQueryRewriter:
        target = Path(path)
        raw = (yaml.safe_load(target.read_text(encoding="utf-8")) if target.exists() else None) or {}
        return cls(
            glossary={str(k): str(v) for k, v in (raw.get("terms") or {}).items()},
            self_query_rules=raw.get("self_query_rules") or {},
            **kwargs,  # type: ignore[arg-type]
        )
