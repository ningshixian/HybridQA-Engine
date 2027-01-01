from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    session_id: str = Field(default="default-session", min_length=1)
    query: str = Field(min_length=1)
    history: list[dict[str, str]] | None = None
    top_k: int = Field(default=5, ge=1, le=50)
    mode: str = Field(default="hybrid", pattern="^(semantic|bm25|hybrid)$")
    filters: dict[str, Any] | None = None
    acl_groups: list[str] | None = None
    use_cache: bool = True
    use_rerank: bool = True


class CitationItem(BaseModel):
    doc_id: str
    title: str
    source: str
    score: float
    qa_group_id: str | None = None


class RouteDecisionItem(BaseModel):
    route_name: str | None = None
    confidence: float
    calibrated_prob: float
    router_tier: str
    fallback_reason: str | None = None
    scores: dict[str, float] = Field(default_factory=dict)


class ChatResponse(BaseModel):
    session_id: str
    query: str
    rewritten_query: str
    rewrite_skipped: bool
    route: RouteDecisionItem
    answer: str
    citations: list[CitationItem] = Field(default_factory=list)
    confidence_level: str
    escalated: bool
    escalation_reason: str | None = None
    guardrail_triggered: bool = False
    guardrail_reason: str | None = None
    faithfulness_score: float = 1.0
    unsupported_spans: list[str] = Field(default_factory=list)
    faithfulness_backend: str = "none"
    cache_hit: bool = False
    cache_type: str = "none"
    trace_id: str | None = None
    degraded: bool = False
    degraded_reasons: list[str] = Field(default_factory=list)
    stage_latencies_ms: dict[str, float] = Field(default_factory=dict)
    retrieved_doc_ids: list[str] = Field(default_factory=list)
