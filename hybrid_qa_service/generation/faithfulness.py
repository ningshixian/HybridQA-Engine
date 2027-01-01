from __future__ import annotations

import json
import logging
import re
from typing import Any

from hybrid_qa_service.core.llm import chat_completion
from hybrid_qa_service.core.models import FaithfulnessResult
from hybrid_qa_service.core.text import tokenize_text

logger = logging.getLogger(__name__)

_SPLIT_SPAN_RE = re.compile(r"[。！？!?\n；;]+")
_CITATION_TAG_RE = re.compile(r"\[\d+\]")
_NUMERIC_UNIT_RE = re.compile(
    r"\d+(?:\.\d+)?\s*(?:天|小时|分钟|秒|元|%|折|年|个月|次|公里|km|kW|V|GB|米|厘米|度|晚|张|条|人|笔)",
    re.IGNORECASE,
)
_ANY_NUM_RE = re.compile(r"(?<![0-9.])\d+(?:\.\d+)?(?![0-9.])")
_ABSOLUTISM_TERMS = ("永久", "免费", "全额", "必须", "禁止", "无需", "终身", "保证")


def _normalize_marker(text: str) -> str:
    return re.sub(r"\s+", "", text).lower()


def _extract_factual_markers(text: str) -> tuple[set[str], set[str]]:
    numeric = {_normalize_marker(m.group(0)) for m in _NUMERIC_UNIT_RE.finditer(text)}
    numeric.update(m.group(0) for m in _ANY_NUM_RE.finditer(text))
    absolutes = {term for term in _ABSOLUTISM_TERMS if term in text}
    return numeric, absolutes


def _marker_in_context(marker: str, ctx_norm: str) -> bool:
    escaped = re.escape(marker)
    if marker[-1].isdigit():
        return re.search(rf"(?<![0-9.]){escaped}(?![0-9.])", ctx_norm) is not None
    return re.search(rf"(?<![0-9.]){escaped}", ctx_norm) is not None


def _char_bigrams(text: str) -> set[str]:
    compact = re.sub(r"\s+", "", text.lower())
    if len(compact) < 2:
        return {compact} if compact else set()
    return {compact[i : i + 2] for i in range(len(compact) - 1)}


def _span_grounding_score(span: str, context_tokens: set[str], context_bigrams: set[str]) -> float:
    s_tokens = set(tokenize_text(span))
    s_bigrams = _char_bigrams(span)
    token_prec = len(s_tokens & context_tokens) / len(s_tokens) if s_tokens else 1.0
    bigram_prec = len(s_bigrams & context_bigrams) / len(s_bigrams) if s_bigrams else 1.0
    return max(token_prec, bigram_prec)


class GroundedFaithfulnessVerifier:
    """Span/claim-level grounding verifier supporting heuristic NLI, LettuceDetect, and LLM judge."""

    def __init__(
        self,
        *,
        backend: str = "heuristic_nli",
        min_score: float = 0.60,
        overlap_threshold: float = 0.30,
        lettucedetect_model: str = "KRLabsOrg/lettucedect-base-modernbert-en-v1",
        llm_base_url: str = "",
        llm_api_key: str = "",
        llm_model: str = "",
        llm_timeout_seconds: float = 6.0,
        allow_fallback: bool = True,
    ) -> None:
        self.backend = backend
        self.min_score = min_score
        self.overlap_threshold = overlap_threshold
        self.lettucedetect_model = lettucedetect_model
        self.llm_base_url = llm_base_url.rstrip("/")
        self.llm_api_key = llm_api_key
        self.llm_model = llm_model or "gpt-4o-mini"
        self.llm_timeout_seconds = llm_timeout_seconds
        self.allow_fallback = allow_fallback
        self._detector: Any = None
        self.degraded: bool = False
        self.degraded_reason: str | None = None

    def _mark_degraded(self, reason: str) -> None:
        if not self.degraded:
            logger.warning("FaithfulnessVerifier degraded: %s", reason)
        self.degraded = True
        self.degraded_reason = reason

    def verify(self, query: str, answer: str, contexts: list[dict[str, Any]]) -> FaithfulnessResult:
        if not answer.strip():
            return FaithfulnessResult(score=1.0, supported=True, verifier_backend=self.backend)
        if not contexts:
            return FaithfulnessResult(
                score=0.0,
                supported=False,
                unsupported_spans=[answer.strip()],
                verifier_backend=self.backend,
            )

        if self.backend == "lettucedetect":
            try:
                return self._verify_lettucedetect(query, answer, contexts)
            except Exception as exc:
                reason = f"lettucedetect_unavailable:{type(exc).__name__}"
                if not self.allow_fallback:
                    raise RuntimeError(f"LettuceDetect verifier failed: {exc}") from exc
                self._mark_degraded(reason)
                res = self._verify_heuristic(answer, contexts)
                res.degraded = True
                res.degraded_reason = reason
                return res

        if self.backend == "llm_judge":
            try:
                return self._verify_llm_judge(query, answer, contexts)
            except Exception as exc:
                reason = f"llm_judge_failed:{type(exc).__name__}"
                if not self.allow_fallback:
                    raise RuntimeError(f"LLM judge verifier failed: {exc}") from exc
                self._mark_degraded(reason)
                res = self._verify_heuristic(answer, contexts)
                res.degraded = True
                res.degraded_reason = reason
                return res

        return self._verify_heuristic(answer, contexts)

    def _verify_heuristic(self, answer: str, contexts: list[dict[str, Any]]) -> FaithfulnessResult:
        joined_context = "\n".join(f"{ctx.get('content', '')}\n{ctx.get('answer', '')}" for ctx in contexts)
        ctx_norm = _normalize_marker(joined_context)
        ctx_tokens = set(tokenize_text(joined_context))
        ctx_bigrams = _char_bigrams(joined_context)
        _, ctx_absolutes = _extract_factual_markers(joined_context)

        cleaned = _CITATION_TAG_RE.sub("", answer).strip()
        spans = [part.strip(" ,，、") for part in _SPLIT_SPAN_RE.split(cleaned) if part.strip(" ,，、")]
        if not spans:
            return FaithfulnessResult(score=1.0, supported=True, verifier_backend="heuristic_nli")

        unsupported: list[str] = []
        critical_mismatch = False
        supported_count = 0
        for span in spans:
            nums, absolutes = _extract_factual_markers(span)
            num_mismatch = any(not _marker_in_context(marker, ctx_norm) for marker in nums)
            abs_mismatch = any(term not in ctx_absolutes for term in absolutes)
            overlap = _span_grounding_score(span, ctx_tokens, ctx_bigrams)
            if num_mismatch:
                critical_mismatch = True
                unsupported.append(span)
            elif abs_mismatch and overlap < 0.70:
                critical_mismatch = True
                unsupported.append(span)
            elif overlap < self.overlap_threshold:
                unsupported.append(span)
            else:
                supported_count += 1

        score = round(supported_count / len(spans), 4)
        supported = (score >= self.min_score) and (not critical_mismatch)
        return FaithfulnessResult(
            score=score,
            supported=supported,
            unsupported_spans=unsupported,
            verifier_backend="heuristic_nli",
        )

    def _verify_lettucedetect(self, query: str, answer: str, contexts: list[dict[str, Any]]) -> FaithfulnessResult:
        if self._detector is None:
            from lettucedetect.models.inference import HallucinationDetector  # type: ignore[import-not-found]

            self._detector = HallucinationDetector(method="transformer", model_path=self.lettucedetect_model)
        docs = [f"{ctx.get('content', '')}\n{ctx.get('answer', '')}" for ctx in contexts]
        predictions = self._detector.predict(context=docs, question=query, answer=answer, output_format="spans")
        spans = [str(item.get("text", "")).strip() for item in predictions if item.get("text")]
        score = round(max(0.0, 1.0 - min(1.0, len(spans) * 0.35)), 4)
        return FaithfulnessResult(
            score=score,
            supported=(len(spans) == 0 and score >= self.min_score),
            unsupported_spans=spans,
            verifier_backend="lettucedetect",
        )

    def _verify_llm_judge(self, query: str, answer: str, contexts: list[dict[str, Any]]) -> FaithfulnessResult:
        if not (self.llm_base_url and self.llm_api_key):
            raise ValueError("LLM judge requires llm_base_url and llm_api_key")
        ctx_text = "\n---\n".join(
            f"[{idx}] {ctx.get('content', '')} -> {ctx.get('answer', '')}" for idx, ctx in enumerate(contexts, 1)
        )
        raw = chat_completion(
            base_url=self.llm_base_url,
            api_key=self.llm_api_key,
            model=self.llm_model,
            timeout_seconds=self.llm_timeout_seconds,
            temperature=0.0,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Verify whether every factual claim in the answer is strictly supported by the context. "
                        'Return strict JSON: {"score": 0.0-1.0, "unsupported_spans": ["..."]}.'
                    ),
                },
                {
                    "role": "user",
                    "content": f"Question: {query}\nContext:\n{ctx_text}\nAnswer:\n{answer}",
                },
            ],
        )
        parsed = json.loads(raw)
        score = float(parsed.get("score", 0.0))
        unsupported = [str(item) for item in parsed.get("unsupported_spans", []) if str(item).strip()]
        return FaithfulnessResult(
            score=round(max(0.0, min(1.0, score)), 4),
            supported=(score >= self.min_score and not unsupported),
            unsupported_spans=unsupported,
            verifier_backend="llm_judge",
        )
