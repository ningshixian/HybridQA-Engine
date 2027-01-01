from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import httpx

from hybrid_qa_service.core.interfaces import BaseReranker
from hybrid_qa_service.core.llm import chat_completion
from hybrid_qa_service.core.models import SearchHit
from hybrid_qa_service.core.text import is_local_model_path, tokenize_text

logger = logging.getLogger(__name__)


def token_overlap_score(query: str, text: str) -> float:
    q_tokens = set(tokenize_text(query))
    t_tokens = set(tokenize_text(text))
    if not q_tokens or not t_tokens:
        return 0.0
    return len(q_tokens & t_tokens) / len(q_tokens | t_tokens)


def _token_overlap_rerank(query: str, candidates: list[SearchHit]) -> list[SearchHit]:
    scored = [
        candidate.copy_with(rerank_score=token_overlap_score(query, candidate.document.content))
        for candidate in candidates
    ]
    return sorted(scored, key=lambda item: item.rerank_score or 0.0, reverse=True)


class CrossEncoderReranker(BaseReranker):
    def __init__(
        self,
        model_name: str,
        *,
        allow_hash_fallback: bool = True,
        local_files_only: bool = True,
        backend: str = "local",
        remote_base_url: str = "",
        remote_api_key: str = "",
        remote_timeout_seconds: float = 5.0,
    ) -> None:
        self.model_name = model_name
        self.allow_hash_fallback = allow_hash_fallback
        self.local_files_only = local_files_only
        self.backend = backend
        self.remote_base_url = remote_base_url.rstrip("/")
        self.remote_api_key = remote_api_key
        self.remote_timeout_seconds = remote_timeout_seconds
        self._model: Any = None
        self.degraded: bool = False
        self.degraded_reason: str | None = None

    def _rerank_remote(self, query: str, candidates: list[SearchHit]) -> list[SearchHit]:
        if not self.remote_base_url:
            raise ValueError(f"Remote reranker backend '{self.backend}' requires remote_base_url")
        docs = [hit.document.content for hit in candidates]
        headers = {"Authorization": f"Bearer {self.remote_api_key}"} if self.remote_api_key else {}
        with httpx.Client(timeout=self.remote_timeout_seconds, trust_env=False) as client:
            if self.backend == "infinity":
                resp = client.post(
                    f"{self.remote_base_url}/rerank",
                    headers=headers,
                    json={"model": self.model_name, "query": query, "documents": docs},
                )
                resp.raise_for_status()
                items = resp.json()["results"]
                score_map = {int(item["index"]): float(item["relevance_score"]) for item in items}
            elif self.backend == "tei":
                resp = client.post(
                    f"{self.remote_base_url}/rerank",
                    headers=headers,
                    json={"query": query, "texts": docs},
                )
                resp.raise_for_status()
                score_map = {int(item["index"]): float(item["score"]) for item in resp.json()}
            else:
                raise ValueError(f"Unsupported reranker backend: {self.backend}")
        scored = [candidate.copy_with(rerank_score=score_map.get(idx, 0.0)) for idx, candidate in enumerate(candidates)]
        return sorted(scored, key=lambda item: item.rerank_score or 0.0, reverse=True)

    def _mark_degraded(self, reason: str) -> None:
        if not self.degraded:
            logger.warning("CrossEncoderReranker degraded: %s", reason)
        self.degraded = True
        self.degraded_reason = reason

    def rerank(
        self,
        query: str,
        candidates: list[SearchHit],
        context: dict[str, Any] | None = None,
    ) -> list[SearchHit]:
        if not candidates:
            return []
        if self.backend in {"infinity", "tei"}:
            try:
                return self._rerank_remote(query, candidates)
            except Exception as exc:
                reason = f"reranker_remote_failed:{self.backend}:{type(exc).__name__}"
                if not self.allow_hash_fallback:
                    raise RuntimeError(f"Remote reranker call ({self.backend}) failed: {exc}") from exc
                self._mark_degraded(reason)
                return _token_overlap_rerank(query, candidates)
        is_local = is_local_model_path(self.model_name)
        model_path = Path(self.model_name).expanduser()
        if is_local and not model_path.exists():
            reason = f"reranker_local_path_missing:{self.model_name}"
            if not self.allow_hash_fallback:
                raise RuntimeError(f"Reranker model local path does not exist: {self.model_name}")
            self._mark_degraded(reason)
            return _token_overlap_rerank(query, candidates)
        try:
            from sentence_transformers import CrossEncoder

            if self._model is None:
                load_target = str(model_path) if is_local else self.model_name
                self._model = CrossEncoder(load_target, local_files_only=self.local_files_only)
            model = self._model
            pairs = [(query, candidate.document.content) for candidate in candidates]
            scores = model.predict(pairs)
            scored = [candidate.copy_with(rerank_score=float(scores[idx])) for idx, candidate in enumerate(candidates)]
            return sorted(scored, key=lambda item: item.rerank_score or 0.0, reverse=True)
        except Exception as exc:
            reason = f"reranker_load_failed:{self.model_name}:{type(exc).__name__}"
            if not self.allow_hash_fallback:
                raise RuntimeError(f"Failed to load reranker model '{self.model_name}': {exc}") from exc
            self._mark_degraded(reason)
            return _token_overlap_rerank(query, candidates)


class LLMRerankerAdapter(BaseReranker):
    """OpenAI-compatible / HTTP LLM reranker with explicit timeout, validation, and degradation reporting."""

    def __init__(
        self,
        provider: str,
        *,
        base_url: str = "",
        api_key: str = "",
        model: str = "",
        timeout_seconds: float = 5.0,
        allow_fallback: bool = True,
    ) -> None:
        self.provider = provider
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model or "gpt-4o-mini"
        self.timeout_seconds = timeout_seconds
        self.allow_fallback = allow_fallback
        self.degraded: bool = False
        self.degraded_reason: str | None = None

    def _mark_degraded(self, reason: str) -> None:
        if not self.degraded:
            logger.warning("LLMRerankerAdapter degraded: %s", reason)
        self.degraded = True
        self.degraded_reason = reason

    def rerank(
        self,
        query: str,
        candidates: list[SearchHit],
        context: dict[str, Any] | None = None,
    ) -> list[SearchHit]:
        if not candidates:
            return []
        if not self.provider:
            raise ValueError("LLM reranker provider is required when LLM reranking is enabled")
        if not self.base_url or not self.api_key:
            reason = f"llm_reranker_unconfigured:{self.provider}"
            if not self.allow_fallback:
                raise NotImplementedError(
                    f"LLMRerankerAdapter({self.provider}) requires llm_base_url and llm_api_key "
                    "when fallback is disabled"
                )
            self._mark_degraded(reason)
            return _token_overlap_rerank(query, candidates)
        try:
            prompt_docs = "\n".join(f"[{idx}] {hit.document.content[:200]}" for idx, hit in enumerate(candidates))
            content = chat_completion(
                base_url=self.base_url,
                api_key=self.api_key,
                model=self.model,
                timeout_seconds=self.timeout_seconds,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Score each candidate document's relevance to the user query on [0, 1]. "
                            "Return strict JSON array of floats with the exact same length."
                        ),
                    },
                    {"role": "user", "content": f"Query: {query}\nCandidates:\n{prompt_docs}"},
                ],
            )
            scores = json.loads(content)
            if not isinstance(scores, list) or len(scores) != len(candidates):
                raise ValueError("LLM reranker returned malformed score list")
            scored = [candidate.copy_with(rerank_score=float(scores[idx])) for idx, candidate in enumerate(candidates)]
            return sorted(scored, key=lambda item: item.rerank_score or 0.0, reverse=True)
        except Exception as exc:
            reason = f"llm_reranker_failed:{self.provider}:{type(exc).__name__}"
            if not self.allow_fallback:
                raise RuntimeError(f"LLM reranker call failed: {exc}") from exc
            self._mark_degraded(reason)
            return _token_overlap_rerank(query, candidates)
