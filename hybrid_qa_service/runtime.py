from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator
from functools import lru_cache
from typing import Any

from hybrid_qa_service.conversation.store import ConversationStore
from hybrid_qa_service.core.config import Settings, get_settings
from hybrid_qa_service.core.interfaces import (
    ConversationManager,
    EventBus,
    ExternalRetriever,
    FaithfulnessVerifier,
    QueryRewriter,
    QueryRouter,
)
from hybrid_qa_service.core.logging import configure_logging
from hybrid_qa_service.core.models import QueryAuditEntry, SearchMode
from hybrid_qa_service.core.tracing import TraceRecorder
from hybrid_qa_service.db.base import Base
from hybrid_qa_service.db.repositories import QueryAuditRepository
from hybrid_qa_service.db.session import (
    create_postgres_engine,
    create_session_factory,
    ensure_audit_routing_columns,
)
from hybrid_qa_service.generation.faithfulness import GroundedFaithfulnessVerifier
from hybrid_qa_service.generation.generator import GroundedAnswerGenerator
from hybrid_qa_service.ingestion.kafka_bus import build_event_bus
from hybrid_qa_service.ingestion.normalizer import KnowledgeNormalizer
from hybrid_qa_service.ingestion.qa_converter import QAJsonConverter
from hybrid_qa_service.retrieval.cache import QueryCache
from hybrid_qa_service.retrieval.filters import acl_filter
from hybrid_qa_service.retrieval.semantic_cache import SemanticAnswerCache
from hybrid_qa_service.retrieval.service import HybridIndexRegistry, RetrievalService
from hybrid_qa_service.rewriting.conditional_rewriter import ConditionalQueryRewriter
from hybrid_qa_service.routing.cascade_router import IndexedCascadeRouter

logger = logging.getLogger(__name__)


class ServiceContainer:
    """Application composition root shared across API and background workers."""

    def __init__(
        self,
        settings: Settings,
        *,
        bootstrap_demo: bool = True,
        external_retrievers: dict[str, ExternalRetriever] | None = None,
    ) -> None:
        configure_logging()
        self.settings = settings
        self.external_retrievers: dict[str, ExternalRetriever] = dict(external_retrievers or {})
        self._ensure_directories()

        self.engine = create_postgres_engine(settings)
        self.session_factory = create_session_factory(self.engine)
        Base.metadata.create_all(bind=self.engine)
        ensure_audit_routing_columns(self.engine)

        self.tracer = TraceRecorder(
            enabled=settings.observability.tracing_enabled,
            otel_enabled=settings.observability.otel_enabled,
            otlp_endpoint=settings.observability.otlp_endpoint,
            service_name=settings.observability.service_name,
            max_traces=settings.observability.in_memory_max_traces,
        )
        self.converter = QAJsonConverter(settings.rules)
        self.normalizer = KnowledgeNormalizer(self.converter)
        self.cache = QueryCache(settings.redis.url, settings.redis.ttl_seconds)
        self.registry = HybridIndexRegistry(settings)
        self.audit_repository = QueryAuditRepository(self.session_factory)
        self.retrieval_service = RetrievalService(
            settings,
            self.registry,
            self.cache,
            audit_hook=self._record_audit,
        )
        self.event_bus: EventBus = build_event_bus(settings)
        self.router: QueryRouter = IndexedCascadeRouter.from_yaml(
            settings.resolve_path(settings.routing.routes_config_path),
            encoder=self.registry.vector_processor,
            calibration_path=settings.resolve_path(settings.routing.calibration_path),
            low_threshold=settings.routing.low_threshold,
            high_threshold=settings.routing.high_threshold,
            dense_weight=settings.routing.dense_weight,
            sparse_weight=settings.routing.sparse_weight,
            tier2_enabled=settings.routing.tier2_enabled,
            tier2_base_url=settings.routing.tier2_base_url,
            tier2_api_key=settings.routing.tier2_api_key,
            tier2_model=settings.routing.tier2_model,
            tier2_timeout_seconds=settings.routing.tier2_timeout_seconds,
        )
        self.semantic_cache = SemanticAnswerCache(
            encoder=self.registry.vector_processor,
            enabled=settings.semantic_cache.enabled,
            similarity_threshold=settings.semantic_cache.similarity_threshold,
            max_entries=settings.semantic_cache.max_entries,
            ttl_seconds=settings.semantic_cache.ttl_seconds,
            require_numeric_parity=settings.semantic_cache.require_numeric_parity,
        )
        self.conversation_store: ConversationManager = ConversationStore(
            settings.redis.url,
            max_turns=settings.conversation.max_turns,
            ttl_seconds=settings.conversation.ttl_seconds,
            local_cache_size=settings.conversation.local_cache_size,
            redact_pii=settings.conversation.redact_pii,
        )
        self.rewriter: QueryRewriter = ConditionalQueryRewriter.from_yaml(
            settings.resolve_path(settings.rewriting.glossary_path),
            enable_self_query=settings.rewriting.enable_self_query,
            enable_sub_queries=settings.rewriting.enable_sub_queries,
            llm_enabled=settings.rewriting.llm_enabled,
            llm_base_url=settings.rewriting.llm_base_url,
            llm_api_key=settings.rewriting.llm_api_key,
            llm_model=settings.rewriting.llm_model,
            llm_timeout_seconds=settings.rewriting.llm_timeout_seconds,
            max_output_tokens=settings.rewriting.max_output_tokens,
        )
        self.faithfulness_verifier: FaithfulnessVerifier | None = (
            GroundedFaithfulnessVerifier(
                backend=settings.generation.faithfulness_backend,
                min_score=settings.generation.faithfulness_min_score,
                lettucedetect_model=settings.generation.lettucedetect_model,
                llm_base_url=settings.generation.llm_base_url,
                llm_api_key=settings.generation.llm_api_key,
                llm_model=settings.generation.llm_model,
                llm_timeout_seconds=settings.generation.llm_timeout_seconds,
                allow_fallback=settings.generation.allow_verifier_fallback,
            )
            if settings.generation.faithfulness_enabled
            else None
        )
        self.generator = GroundedAnswerGenerator(
            min_confidence_score=settings.generation.min_confidence_score,
            high_confidence_score=settings.generation.high_confidence_score,
            llm_enabled=settings.generation.llm_enabled,
            llm_base_url=settings.generation.llm_base_url,
            llm_api_key=settings.generation.llm_api_key,
            llm_model=settings.generation.llm_model,
            llm_timeout_seconds=settings.generation.llm_timeout_seconds,
            forbidden_terms=settings.generation.forbidden_terms,
            faithfulness_verifier=self.faithfulness_verifier,
            enforce_faithfulness=settings.generation.enforce_faithfulness,
        )
        if bootstrap_demo and self.registry.status()["document_count"] == 0:
            self.bootstrap_from_demo()

    def degradation_status(self) -> dict[str, Any]:
        """Aggregate degradation flags across retrieval models and faithfulness verifier."""
        status = self.retrieval_service.degradation_status()
        reasons = list(status["degraded_reasons"])
        if (
            isinstance(self.faithfulness_verifier, GroundedFaithfulnessVerifier)
            and self.faithfulness_verifier.degraded
            and self.faithfulness_verifier.degraded_reason
        ):
            reasons.append(self.faithfulness_verifier.degraded_reason)
        return {"degraded": bool(reasons), "degraded_reasons": reasons}

    def _run_retrieval_for_route(
        self,
        *,
        route_name: str | None,
        rewrite_result: Any,
        top_k: int,
        mode: SearchMode,
        filters: dict[str, Any] | None,
        acl_groups: list[str] | None,
        use_cache: bool,
        use_rerank: bool,
    ) -> list[dict[str, object]]:
        merged_filters: dict[str, Any] | None = dict(filters) if filters else None
        if rewrite_result.extracted_filters:
            merged_filters = dict(merged_filters or {})
            for key, val in rewrite_result.extracted_filters.items():
                merged_filters.setdefault(key, val)

        if route_name and route_name in self.external_retrievers:
            ext_hits = self.external_retrievers[route_name].retrieve(
                rewrite_result.rewritten_query, top_k=top_k, filters=merged_filters
            )
            if self.settings.retrieval.enforce_acl:
                ext_hits = acl_filter(ext_hits, acl_groups)
            return [
                {
                    "id": hit.document.id,
                    "content": hit.document.content,
                    "answer": hit.document.answer,
                    "topic": hit.document.topic,
                    "score": hit.fused_score,
                    "metadata": hit.document.metadata,
                    "source": hit.document.source,
                }
                for hit in ext_hits[:top_k]
            ]

        if route_name != "faq_rag":
            return []

        if len(rewrite_result.sub_queries) >= 2:
            search_payload = self.retrieval_service.search_multi_query(
                rewrite_result.sub_queries,
                top_k=top_k,
                mode=mode,
                filters=merged_filters,
                acl_groups=acl_groups,
                use_rerank=use_rerank,
            )
        else:
            search_payload = self.retrieval_service.search(
                query=rewrite_result.rewritten_query,
                top_k=top_k,
                mode=mode,
                filters=merged_filters,
                acl_groups=acl_groups,
                use_cache=use_cache,
                use_rerank=use_rerank,
            )
        return list(search_payload.get("results", []))

    def chat(
        self,
        *,
        session_id: str,
        query: str,
        history: list[dict[str, str]] | None = None,
        top_k: int = 5,
        mode: SearchMode = SearchMode.HYBRID,
        filters: dict[str, Any] | None = None,
        acl_groups: list[str] | None = None,
        use_cache: bool = True,
        use_rerank: bool = True,
    ) -> dict[str, object]:
        """Execute full chat pipeline with semantic cache, faithfulness verification, and tracing."""
        total_start = time.perf_counter()
        tenant = str((filters or {}).get("tenant", self.settings.rules.default_tenant))
        with self.tracer.start_trace("hybrid_qa.chat", attributes={"hybrid_qa.session_id": session_id}) as trace_rec:
            with self.tracer.span(trace_rec, "conversation", kind="CHAIN"):
                t0 = time.perf_counter()
                state = self.conversation_store.get_state(session_id)
                effective_history = list(history) if history is not None else state.to_history_dicts()
                conv_ms = (time.perf_counter() - t0) * 1000.0

            with self.tracer.span(trace_rec, "routing", kind="CHAIN") as attrs:
                t1 = time.perf_counter()
                route_decision = self.router.route(query, history=effective_history)
                routing_ms = (time.perf_counter() - t1) * 1000.0
                attrs["hybrid_qa.route_name"] = route_decision.route_name or "none"

            if use_cache:
                with self.tracer.span(trace_rec, "semantic_cache", kind="RETRIEVER") as attrs:
                    cached_payload, sim_score = self.semantic_cache.lookup(
                        query,
                        index_version=self.registry.current_version,
                        tenant=tenant,
                        acl_groups=acl_groups,
                        filters=filters,
                        route_name=route_decision.route_name,
                        history=effective_history,
                    )
                    attrs["hybrid_qa.cache_hit"] = cached_payload is not None
                    attrs["hybrid_qa.similarity"] = sim_score
                if cached_payload is not None:
                    self.conversation_store.append_turn(session_id, "user", query)
                    self.conversation_store.append_turn(session_id, "assistant", str(cached_payload["answer"]))
                    total_ms = (time.perf_counter() - total_start) * 1000.0
                    hit_payload: dict[str, object] = {
                        **cached_payload,
                        "session_id": session_id,
                        "query": query,
                        "cache_hit": True,
                        "cache_type": "semantic",
                        "trace_id": trace_rec.trace_id,
                        "stage_latencies_ms": {
                            "conversation_ms": round(conv_ms, 3),
                            "routing_ms": round(routing_ms, 3),
                            "rewriting_ms": 0.0,
                            "retrieval_ms": 0.0,
                            "generation_ms": 0.0,
                            "total_ms": round(total_ms, 3),
                        },
                    }
                    self._record_audit(
                        QueryAuditEntry(
                            query=query,
                            mode=mode,
                            filters=filters,
                            top_k=top_k,
                            response_payload=hit_payload,
                            cache_hit=True,
                            latency_ms=round(total_ms, 3),
                            route_name=route_decision.route_name,
                            calibrated_prob=route_decision.calibrated_prob,
                            router_tier=route_decision.router_tier,
                        )
                    )
                    return hit_payload

            with self.tracer.span(trace_rec, "rewriting", kind="CHAIN") as attrs:
                t2 = time.perf_counter()
                rewrite_result = self.rewriter.rewrite(query, history=effective_history)
                rewriting_ms = (time.perf_counter() - t2) * 1000.0
                attrs["hybrid_qa.rewrite_skipped"] = rewrite_result.skipped

            with self.tracer.span(trace_rec, "retrieval", kind="RETRIEVER") as attrs:
                t3 = time.perf_counter()
                retrieved_results = self._run_retrieval_for_route(
                    route_name=route_decision.route_name,
                    rewrite_result=rewrite_result,
                    top_k=top_k,
                    mode=mode,
                    filters=filters,
                    acl_groups=acl_groups,
                    use_cache=use_cache,
                    use_rerank=use_rerank,
                )
                retrieval_ms = (time.perf_counter() - t3) * 1000.0
                attrs["hybrid_qa.hit_count"] = len(retrieved_results)

            with self.tracer.span(trace_rec, "generation", kind="LLM") as attrs:
                t4 = time.perf_counter()
                gen_result = self.generator.generate(query, route_decision, retrieved_results)
                generation_ms = (time.perf_counter() - t4) * 1000.0
                attrs["hybrid_qa.faithfulness_score"] = gen_result.faithfulness_score
                attrs["hybrid_qa.escalated"] = gen_result.escalated

            self.conversation_store.append_turn(session_id, "user", query)
            self.conversation_store.append_turn(session_id, "assistant", gen_result.answer)

            total_ms = (time.perf_counter() - total_start) * 1000.0
            degradation = self.degradation_status()
            stage_latencies = {
                "conversation_ms": round(conv_ms, 3),
                "routing_ms": round(routing_ms, 3),
                "rewriting_ms": round(rewriting_ms, 3),
                "retrieval_ms": round(retrieval_ms, 3),
                "generation_ms": round(generation_ms, 3),
                "total_ms": round(total_ms, 3),
            }
            response_payload: dict[str, object] = {
                "session_id": session_id,
                "query": query,
                "rewritten_query": rewrite_result.rewritten_query,
                "rewrite_skipped": rewrite_result.skipped,
                "route": route_decision.to_dict(),
                "answer": gen_result.answer,
                "citations": [c.to_dict() for c in gen_result.citations],
                "confidence_level": gen_result.confidence_level,
                "escalated": gen_result.escalated,
                "escalation_reason": gen_result.escalation_reason,
                "guardrail_triggered": gen_result.guardrail_triggered,
                "guardrail_reason": gen_result.guardrail_reason,
                "faithfulness_score": gen_result.faithfulness_score,
                "unsupported_spans": list(gen_result.unsupported_spans),
                "faithfulness_backend": gen_result.faithfulness_backend,
                "cache_hit": False,
                "cache_type": "none",
                "trace_id": trace_rec.trace_id,
                "degraded": degradation["degraded"],
                "degraded_reasons": degradation["degraded_reasons"],
                "stage_latencies_ms": stage_latencies,
                "retrieved_doc_ids": [str(item["id"]) for item in retrieved_results],
            }
            if use_cache:
                self.semantic_cache.store(
                    query,
                    response_payload,
                    index_version=self.registry.current_version,
                    tenant=tenant,
                    acl_groups=acl_groups,
                    filters=filters,
                    route_name=route_decision.route_name,
                    history=effective_history,
                )
            self._record_audit(
                QueryAuditEntry(
                    query=query,
                    mode=mode,
                    filters=filters,
                    top_k=top_k,
                    response_payload=response_payload,
                    cache_hit=False,
                    latency_ms=round(total_ms, 3),
                    route_name=route_decision.route_name,
                    calibrated_prob=route_decision.calibrated_prob,
                    router_tier=route_decision.router_tier,
                )
            )
            return response_payload

    def chat_stream(
        self,
        *,
        session_id: str,
        query: str,
        history: list[dict[str, str]] | None = None,
        top_k: int = 5,
        mode: SearchMode = SearchMode.HYBRID,
        filters: dict[str, Any] | None = None,
        acl_groups: list[str] | None = None,
        use_cache: bool = True,
        use_rerank: bool = True,
        trace_id: str | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Yield staged SSE events: stage -> token* -> final (with override flag)."""
        total_start = time.perf_counter()
        tenant = str((filters or {}).get("tenant", self.settings.rules.default_tenant))
        with self.tracer.start_trace(
            "hybrid_qa.chat_stream",
            trace_id=trace_id,
            attributes={"hybrid_qa.session_id": session_id},
        ) as trace_rec:
            with self.tracer.span(trace_rec, "conversation", kind="CHAIN"):
                t0 = time.perf_counter()
                state = self.conversation_store.get_state(session_id)
                effective_history = list(history) if history is not None else state.to_history_dicts()
                conv_ms = (time.perf_counter() - t0) * 1000.0

            with self.tracer.span(trace_rec, "routing", kind="CHAIN") as attrs:
                t1 = time.perf_counter()
                route_decision = self.router.route(query, history=effective_history)
                routing_ms = (time.perf_counter() - t1) * 1000.0
                attrs["hybrid_qa.route_name"] = route_decision.route_name or "none"
            yield {
                "event": "stage",
                "data": {
                    "stage": "routing",
                    "route_name": route_decision.route_name,
                    "latency_ms": round(routing_ms, 3),
                },
            }

            if use_cache:
                with self.tracer.span(trace_rec, "semantic_cache", kind="RETRIEVER") as attrs:
                    cached_payload, sim_score = self.semantic_cache.lookup(
                        query,
                        index_version=self.registry.current_version,
                        tenant=tenant,
                        acl_groups=acl_groups,
                        filters=filters,
                        route_name=route_decision.route_name,
                        history=effective_history,
                    )
                    attrs["hybrid_qa.cache_hit"] = cached_payload is not None
                    attrs["hybrid_qa.similarity"] = sim_score
                if cached_payload is not None:
                    yield {"event": "stage", "data": {"stage": "semantic_cache", "cache_hit": True}}
                    ans = str(cached_payload["answer"])
                    yield {"event": "token", "data": {"delta": ans}}
                    self.conversation_store.append_turn(session_id, "user", query)
                    self.conversation_store.append_turn(session_id, "assistant", ans)
                    total_ms = (time.perf_counter() - total_start) * 1000.0
                    hit_payload: dict[str, Any] = {
                        **cached_payload,
                        "session_id": session_id,
                        "query": query,
                        "cache_hit": True,
                        "cache_type": "semantic",
                        "trace_id": trace_rec.trace_id,
                        "override": False,
                        "stage_latencies_ms": {
                            "conversation_ms": round(conv_ms, 3),
                            "routing_ms": round(routing_ms, 3),
                            "rewriting_ms": 0.0,
                            "retrieval_ms": 0.0,
                            "generation_ms": 0.0,
                            "total_ms": round(total_ms, 3),
                        },
                    }
                    self._record_audit(
                        QueryAuditEntry(
                            query=query,
                            mode=mode,
                            filters=filters,
                            top_k=top_k,
                            response_payload=hit_payload,
                            cache_hit=True,
                            latency_ms=round(total_ms, 3),
                            route_name=route_decision.route_name,
                            calibrated_prob=route_decision.calibrated_prob,
                            router_tier=route_decision.router_tier,
                        )
                    )
                    yield {"event": "final", "data": hit_payload}
                    return

            with self.tracer.span(trace_rec, "rewriting", kind="CHAIN") as attrs:
                t2 = time.perf_counter()
                rewrite_result = self.rewriter.rewrite(query, history=effective_history)
                rewriting_ms = (time.perf_counter() - t2) * 1000.0
                attrs["hybrid_qa.rewrite_skipped"] = rewrite_result.skipped
            yield {
                "event": "stage",
                "data": {
                    "stage": "rewriting",
                    "rewritten_query": rewrite_result.rewritten_query,
                    "skipped": rewrite_result.skipped,
                    "latency_ms": round(rewriting_ms, 3),
                },
            }

            with self.tracer.span(trace_rec, "retrieval", kind="RETRIEVER") as attrs:
                t3 = time.perf_counter()
                retrieved_results = self._run_retrieval_for_route(
                    route_name=route_decision.route_name,
                    rewrite_result=rewrite_result,
                    top_k=top_k,
                    mode=mode,
                    filters=filters,
                    acl_groups=acl_groups,
                    use_cache=use_cache,
                    use_rerank=use_rerank,
                )
                retrieval_ms = (time.perf_counter() - t3) * 1000.0
                attrs["hybrid_qa.hit_count"] = len(retrieved_results)
            yield {
                "event": "stage",
                "data": {
                    "stage": "retrieval",
                    "hit_count": len(retrieved_results),
                    "cache_hit": False,
                    "cache_type": "none",
                    "latency_ms": round(retrieval_ms, 3),
                },
            }

            with self.tracer.span(trace_rec, "generation", kind="LLM") as attrs:
                t4 = time.perf_counter()
                gen_result = None
                override = False
                for kind, value in self.generator.generate_stream(query, route_decision, retrieved_results):
                    if kind == "token":
                        yield {"event": "token", "data": {"delta": str(value)}}
                    elif kind == "result":
                        gen_result, override = value
                generation_ms = (time.perf_counter() - t4) * 1000.0
                assert gen_result is not None
                attrs["hybrid_qa.faithfulness_score"] = gen_result.faithfulness_score
                attrs["hybrid_qa.escalated"] = gen_result.escalated
                attrs["hybrid_qa.override"] = override

            self.conversation_store.append_turn(session_id, "user", query)
            self.conversation_store.append_turn(session_id, "assistant", gen_result.answer)

            total_ms = (time.perf_counter() - total_start) * 1000.0
            degradation = self.degradation_status()
            final_payload: dict[str, Any] = {
                "session_id": session_id,
                "query": query,
                "rewritten_query": rewrite_result.rewritten_query,
                "rewrite_skipped": rewrite_result.skipped,
                "route": route_decision.to_dict(),
                "answer": gen_result.answer,
                "citations": [c.to_dict() for c in gen_result.citations],
                "confidence_level": gen_result.confidence_level,
                "escalated": gen_result.escalated,
                "escalation_reason": gen_result.escalation_reason,
                "guardrail_triggered": gen_result.guardrail_triggered,
                "guardrail_reason": gen_result.guardrail_reason,
                "faithfulness_score": gen_result.faithfulness_score,
                "unsupported_spans": list(gen_result.unsupported_spans),
                "faithfulness_backend": gen_result.faithfulness_backend,
                "cache_hit": False,
                "cache_type": "none",
                "trace_id": trace_rec.trace_id,
                "degraded": degradation["degraded"],
                "degraded_reasons": degradation["degraded_reasons"],
                "stage_latencies_ms": {
                    "conversation_ms": round(conv_ms, 3),
                    "routing_ms": round(routing_ms, 3),
                    "rewriting_ms": round(rewriting_ms, 3),
                    "retrieval_ms": round(retrieval_ms, 3),
                    "generation_ms": round(generation_ms, 3),
                    "total_ms": round(total_ms, 3),
                },
                "retrieved_doc_ids": [str(item["id"]) for item in retrieved_results],
                "override": override,
            }
            if use_cache:
                self.semantic_cache.store(
                    query,
                    {k: v for k, v in final_payload.items() if k != "override"},
                    index_version=self.registry.current_version,
                    tenant=tenant,
                    acl_groups=acl_groups,
                    filters=filters,
                    route_name=route_decision.route_name,
                    history=effective_history,
                )
            self._record_audit(
                QueryAuditEntry(
                    query=query,
                    mode=mode,
                    filters=filters,
                    top_k=top_k,
                    response_payload=final_payload,
                    cache_hit=False,
                    latency_ms=round(total_ms, 3),
                    route_name=route_decision.route_name,
                    calibrated_prob=route_decision.calibrated_prob,
                    router_tier=route_decision.router_tier,
                )
            )
            yield {"event": "final", "data": final_payload}

    def bootstrap_from_demo(self) -> None:
        """Build an initial searchable index from demo data on cold start."""
        data_path = self.settings.resolve_path(self.settings.app.data_path)
        payload = json.loads(data_path.read_text(encoding="utf-8"))
        documents = self.converter.convert_many(payload)
        self.registry.rebuild(documents)

    def _record_audit(self, entry: QueryAuditEntry) -> None:
        try:
            self.audit_repository.add(
                query=entry.query,
                mode=entry.mode.value,
                top_k=entry.top_k,
                filters=entry.filters,
                response=entry.response_payload,
                cache_hit=entry.cache_hit,
                latency_ms=entry.latency_ms,
                route_name=entry.route_name,
                calibrated_prob=entry.calibrated_prob,
                router_tier=entry.router_tier,
            )
        except Exception as exc:
            logger.warning("Failed to record query audit entry: %s", exc)

    def _ensure_directories(self) -> None:
        self.settings.resolve_path(self.settings.app.artifacts_dir).mkdir(parents=True, exist_ok=True)
        self.settings.resolve_path(self.settings.app.index_manifest_path).parent.mkdir(parents=True, exist_ok=True)
        self.settings.resolve_path(self.settings.training.whitening_path).parent.mkdir(parents=True, exist_ok=True)

    def close(self) -> None:
        """Release external connections and database engine pools on shutdown."""
        self.cache.close()
        if isinstance(self.conversation_store, ConversationStore):
            self.conversation_store.close()
        self.engine.dispose()


@lru_cache(maxsize=1)
def get_container() -> ServiceContainer:
    """Return the process-wide default ServiceContainer."""
    return ServiceContainer(get_settings())


def reset_container_cache() -> None:
    get_container.cache_clear()
