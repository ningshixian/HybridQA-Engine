from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Any

from hybrid_qa_service.core.interfaces import FaithfulnessVerifier
from hybrid_qa_service.core.llm import chat_completion, chat_completion_stream
from hybrid_qa_service.core.models import Citation, FaithfulnessResult, GenerationResult, RouteDecision
from hybrid_qa_service.generation.guardrails import (
    build_isolated_prompt,
    check_output_guardrails,
    detect_prompt_injection,
    sanitize_context_text,
)

logger = logging.getLogger(__name__)

_NON_RAG_TEMPLATES: dict[str | None, tuple[str, str, bool, str | None, bool, str | None]] = {
    "out_of_scope": (
        "抱歉，我仅支持账户、车辆服务、订单与售后相关的客服咨询，无法处理范围外的请求。",
        "low",
        False,
        None,
        True,
        "out_of_scope_route",
    ),
    "chitchat": ("您好！请问有什么账户、车辆或订单问题我可以帮您处理？", "high", False, None, False, None),
    "human_handoff": (
        "您的问题涉及高风险操作或需要人工坐席进一步核实，我已为您标记转人工客服处理。",
        "low",
        True,
        "human_handoff_route",
        False,
        None,
    ),
    "structured_lookup": (
        "该问题需要查询实时订单/账单系统，已路由至结构化业务查询通道（建议提供完整订单号或账期）。",
        "medium",
        False,
        None,
        False,
        None,
    ),
    None: (
        "抱歉，当前无法准确识别您的问题意图，为避免误导，建议转接人工客服为您进一步核实。",
        "low",
        True,
        "unknown_route_none",
        False,
        None,
    ),
}


class GroundedAnswerGenerator:
    """Generates citation-grounded answers with prompt-injection isolation and low-confidence escalation."""

    def __init__(
        self,
        *,
        min_confidence_score: float = 0.20,
        high_confidence_score: float = 0.55,
        llm_enabled: bool = False,
        llm_base_url: str = "",
        llm_api_key: str = "",
        llm_model: str = "",
        llm_timeout_seconds: float = 8.0,
        forbidden_terms: list[str] | None = None,
        faithfulness_verifier: FaithfulnessVerifier | None = None,
        enforce_faithfulness: bool = True,
    ) -> None:
        self.min_confidence_score = min_confidence_score
        self.high_confidence_score = high_confidence_score
        self.llm_enabled = llm_enabled
        self.llm_base_url = llm_base_url.rstrip("/")
        self.llm_api_key = llm_api_key
        self.llm_model = llm_model or "gpt-4o-mini"
        self.llm_timeout_seconds = llm_timeout_seconds
        self.forbidden_terms = list(forbidden_terms or [])
        self.faithfulness_verifier = faithfulness_verifier
        self.enforce_faithfulness = enforce_faithfulness

    def _call_llm(self, messages: list[dict[str, str]]) -> str | None:
        if not (self.llm_enabled and self.llm_base_url and self.llm_api_key):
            return None
        try:
            return (
                chat_completion(
                    base_url=self.llm_base_url,
                    api_key=self.llm_api_key,
                    model=self.llm_model,
                    timeout_seconds=self.llm_timeout_seconds,
                    temperature=0.1,
                    messages=messages,
                )
                or None
            )
        except Exception as exc:
            logger.warning("LLM answer generation failed; using grounded synthesis: %s", exc)
            return None

    def _call_llm_stream(self, messages: list[dict[str, str]]) -> Iterator[str] | None:
        if not (self.llm_enabled and self.llm_base_url and self.llm_api_key):
            return None
        try:
            return chat_completion_stream(
                base_url=self.llm_base_url,
                api_key=self.llm_api_key,
                model=self.llm_model,
                timeout_seconds=self.llm_timeout_seconds,
                temperature=0.1,
                messages=messages,
            )
        except Exception as exc:
            logger.warning("LLM streaming failed; using grounded synthesis: %s", exc)
            return None

    def _precheck(
        self, query: str, route: RouteDecision, retrieved_results: list[dict[str, Any]]
    ) -> GenerationResult | None:
        injection_hit = detect_prompt_injection(query)
        if injection_hit is not None or route.router_tier == "guardrail":
            return GenerationResult(
                answer="抱歉，该请求超出客服支持范围或触发了安全防护策略，无法执行相关操作。",
                guardrail_triggered=True,
                guardrail_reason=f"prompt_injection:{injection_hit or route.fallback_reason}",
            )

        if route.route_name in _NON_RAG_TEMPLATES:
            ans, conf, esc, esc_reason, grd, grd_reason = _NON_RAG_TEMPLATES[route.route_name]
            return GenerationResult(
                answer=ans,
                confidence_level=conf,
                escalated=esc,
                escalation_reason=(route.fallback_reason or esc_reason) if route.route_name is None else esc_reason,
                guardrail_triggered=grd,
                guardrail_reason=grd_reason,
            )

        if not retrieved_results:
            return GenerationResult(
                answer="知识库中暂未检索到与您问题直接匹配的权威文档，建议为您转接人工客服处理。",
                escalated=True,
                escalation_reason="no_retrieval_hits",
            )

        top_score = float(retrieved_results[0].get("score", 0.0))
        if top_score < self.min_confidence_score:
            return GenerationResult(
                answer="当前检索结果的置信度较低，为避免给出不准确信息，建议为您转接人工客服确认。",
                escalated=True,
                escalation_reason=f"low_retrieval_score:{top_score:.4f}",
            )
        return None

    def _build_citations(self, top_docs: list[dict[str, Any]]) -> list[Citation]:
        return [
            Citation(
                doc_id=str(item["id"]),
                title=sanitize_context_text(str(item.get("content", ""))),
                source=str(item.get("source", "unknown")),
                score=round(float(item.get("score", 0.0)), 4),
                qa_group_id=(item.get("metadata") or {}).get("qa_group_id"),
            )
            for item in top_docs
        ]

    def _grounded_fallback_answer(self, top_docs: list[dict[str, Any]], citations: list[Citation]) -> str:
        return (
            f"{sanitize_context_text(str(top_docs[0].get('answer', '')))} "
            + ", ".join(f"[{idx}]" for idx in range(1, len(citations) + 1))
        ).strip()

    def _verify_and_finalize(
        self,
        *,
        query: str,
        answer_text: str,
        top_docs: list[dict[str, Any]],
        citations: list[Citation],
        top_score: float,
        allow_retry: bool,
    ) -> GenerationResult:
        violation = check_output_guardrails(answer_text, self.forbidden_terms)
        if violation is not None:
            return GenerationResult(
                answer="回复内容触发输出合规校验，已拦截并为您转接人工客服处理。",
                escalated=True,
                escalation_reason=violation,
                guardrail_triggered=True,
                guardrail_reason=violation,
                faithfulness_score=0.0,
                unsupported_spans=[answer_text],
                faithfulness_backend="output_guardrail",
            )

        faith_res: FaithfulnessResult | None = None
        if self.faithfulness_verifier is not None:
            faith_res = self.faithfulness_verifier.verify(query, answer_text, top_docs)
            if not faith_res.supported and self.enforce_faithfulness:
                if allow_retry and self.llm_enabled and self.llm_base_url and self.llm_api_key:
                    repair_messages = build_isolated_prompt(query, top_docs) + [
                        {"role": "assistant", "content": answer_text},
                        {
                            "role": "user",
                            "content": (
                                "上一版回答包含以下未被证据严格支持的片段："
                                + "；".join(faith_res.unsupported_spans[:3])
                                + "。请严格依据 <untrusted_context> 重写，不得包含任何未提及的数字或承诺。"
                            ),
                        },
                    ]
                    repaired = self._call_llm(repair_messages)
                    if repaired:
                        re_check = self.faithfulness_verifier.verify(query, repaired, top_docs)
                        if re_check.supported and check_output_guardrails(repaired, self.forbidden_terms) is None:
                            return GenerationResult(
                                answer=repaired,
                                citations=citations,
                                confidence_level="high" if top_score >= self.high_confidence_score else "medium",
                                faithfulness_score=re_check.score,
                                unsupported_spans=re_check.unsupported_spans,
                                faithfulness_backend=re_check.verifier_backend,
                            )
                        faith_res = re_check
                return GenerationResult(
                    answer="生成的回复中存在未被知识库证据严格支持的表述，为确保准确已拦截并建议转接人工客服确认。",
                    escalated=True,
                    escalation_reason="faithfulness_violation",
                    guardrail_triggered=True,
                    guardrail_reason=f"faithfulness_violation:{faith_res.score:.2f}",
                    faithfulness_score=faith_res.score,
                    unsupported_spans=faith_res.unsupported_spans,
                    faithfulness_backend=faith_res.verifier_backend,
                )

        return GenerationResult(
            answer=answer_text,
            citations=citations,
            confidence_level="high" if top_score >= self.high_confidence_score else "medium",
            faithfulness_score=faith_res.score if faith_res is not None else 1.0,
            unsupported_spans=faith_res.unsupported_spans if faith_res is not None else [],
            faithfulness_backend=faith_res.verifier_backend if faith_res is not None else "none",
        )

    def generate(self, query: str, route: RouteDecision, retrieved_results: list[dict[str, Any]]) -> GenerationResult:
        precheck = self._precheck(query, route, retrieved_results)
        if precheck is not None:
            return precheck
        top_score = float(retrieved_results[0].get("score", 0.0))
        top_docs = retrieved_results[:3]
        citations = self._build_citations(top_docs)
        answer_text = self._call_llm(build_isolated_prompt(query, top_docs)) or self._grounded_fallback_answer(
            top_docs, citations
        )
        return self._verify_and_finalize(
            query=query,
            answer_text=answer_text,
            top_docs=top_docs,
            citations=citations,
            top_score=top_score,
            allow_retry=True,
        )

    def generate_stream(
        self, query: str, route: RouteDecision, retrieved_results: list[dict[str, Any]]
    ) -> Iterator[tuple[str, Any]]:
        """Yield ('token', delta) chunks followed by ('result', (GenerationResult, override))."""
        precheck = self._precheck(query, route, retrieved_results)
        if precheck is not None:
            yield ("token", precheck.answer)
            yield ("result", (precheck, False))
            return

        top_score = float(retrieved_results[0].get("score", 0.0))
        top_docs = retrieved_results[:3]
        citations = self._build_citations(top_docs)
        stream_iter = self._call_llm_stream(build_isolated_prompt(query, top_docs))
        chunks: list[str] = []
        stream_failed = False
        if stream_iter is not None:
            try:
                for delta in stream_iter:
                    chunks.append(delta)
                    yield ("token", delta)
            except Exception as exc:
                stream_failed = True
                logger.warning("LLM stream interrupted; falling back to grounded synthesis: %s", exc)
        if not chunks:
            fallback = self._grounded_fallback_answer(top_docs, citations)
            chunks = [fallback[i : i + 12] for i in range(0, len(fallback), 12)] or [fallback]
            for piece in chunks:
                yield ("token", piece)
            streamed_answer = "".join(chunks)
            candidate_answer = streamed_answer
        elif stream_failed:
            streamed_answer = "".join(chunks)
            candidate_answer = self._grounded_fallback_answer(top_docs, citations)
        else:
            streamed_answer = "".join(chunks)
            candidate_answer = streamed_answer

        final_result = self._verify_and_finalize(
            query=query,
            answer_text=candidate_answer,
            top_docs=top_docs,
            citations=citations,
            top_score=top_score,
            allow_retry=False,
        )
        override = final_result.answer != streamed_answer
        yield ("result", (final_result, override))
