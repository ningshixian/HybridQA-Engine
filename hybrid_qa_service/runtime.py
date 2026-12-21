from __future__ import annotations

import json
import logging
from functools import lru_cache

from hybrid_qa_service.conversation.store import ConversationStore
from hybrid_qa_service.core.config import Settings, get_settings
from hybrid_qa_service.core.interfaces import ConversationManager, EventBus, QueryRewriter, QueryRouter
from hybrid_qa_service.core.logging import configure_logging
from hybrid_qa_service.core.models import QueryAuditEntry, SearchMode
from hybrid_qa_service.db.base import Base
from hybrid_qa_service.db.repositories import QueryAuditRepository
from hybrid_qa_service.db.session import (
    create_postgres_engine,
    create_session_factory,
    ensure_audit_routing_columns,
)
from hybrid_qa_service.generation.generator import GroundedAnswerGenerator
from hybrid_qa_service.ingestion.kafka_bus import build_event_bus
from hybrid_qa_service.ingestion.normalizer import KnowledgeNormalizer
from hybrid_qa_service.ingestion.qa_converter import QAJsonConverter
from hybrid_qa_service.retrieval.cache import QueryCache
from hybrid_qa_service.retrieval.service import HybridIndexRegistry, RetrievalService
from hybrid_qa_service.rewriting.conditional_rewriter import ConditionalQueryRewriter
from hybrid_qa_service.routing.cascade_router import IndexedCascadeRouter

logger = logging.getLogger(__name__)


class ServiceContainer:
    """Application composition root shared across API and background workers."""

    def __init__(self, settings: Settings, *, bootstrap_demo: bool = True) -> None:
        configure_logging()
        self.settings = settings
        self._ensure_directories()

        self.engine = create_postgres_engine(settings)
        self.session_factory = create_session_factory(self.engine)
        Base.metadata.create_all(bind=self.engine)
        ensure_audit_routing_columns(self.engine)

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
        self.generator = GroundedAnswerGenerator(
            min_confidence_score=settings.generation.min_confidence_score,
            high_confidence_score=settings.generation.high_confidence_score,
            llm_enabled=settings.generation.llm_enabled,
            llm_base_url=settings.generation.llm_base_url,
            llm_api_key=settings.generation.llm_api_key,
            llm_model=settings.generation.llm_model,
            llm_timeout_seconds=settings.generation.llm_timeout_seconds,
            forbidden_terms=settings.generation.forbidden_terms,
        )
        if bootstrap_demo and self.registry.status()["document_count"] == 0:
            self.bootstrap_from_demo()

    def chat(
        self,
        *,
        session_id: str,
        query: str,
        history: list[dict[str, str]] | None = None,
        top_k: int = 5,
        mode: SearchMode = SearchMode.HYBRID,
        filters: dict[str, object] | None = None,
        use_cache: bool = True,
        use_rerank: bool = True,
    ) -> dict[str, object]:
        """Execute full chat pipeline: conversation -> routing -> rewriting -> retrieval -> generation."""
        import time

        total_start = time.perf_counter()

        t0 = time.perf_counter()
        state = self.conversation_store.get_state(session_id)
        effective_history = list(history) if history is not None else state.to_history_dicts()
        conv_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        route_decision = self.router.route(query, history=effective_history)
        routing_ms = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        rewrite_result = self.rewriter.rewrite(query, history=effective_history)
        rewriting_ms = (time.perf_counter() - t2) * 1000.0

        t3 = time.perf_counter()
        merged_filters: dict[str, object] | None = dict(filters) if filters else None
        if rewrite_result.extracted_filters:
            if merged_filters is None:
                merged_filters = dict(rewrite_result.extracted_filters)
            else:
                for key, val in rewrite_result.extracted_filters.items():
                    merged_filters.setdefault(key, val)

        retrieved_results: list[dict[str, object]] = []
        if route_decision.route_name == "faq_rag":
            if len(rewrite_result.sub_queries) >= 2:
                search_payload = self.retrieval_service.search_multi_query(
                    rewrite_result.sub_queries,
                    top_k=top_k,
                    mode=mode,
                    filters=merged_filters,
                    use_rerank=use_rerank,
                )
            else:
                search_payload = self.retrieval_service.search(
                    query=rewrite_result.rewritten_query,
                    top_k=top_k,
                    mode=mode,
                    filters=merged_filters,
                    use_cache=use_cache,
                    use_rerank=use_rerank,
                )
            retrieved_results = list(search_payload.get("results", []))
        retrieval_ms = (time.perf_counter() - t3) * 1000.0

        t4 = time.perf_counter()
        gen_result = self.generator.generate(query, route_decision, retrieved_results)
        generation_ms = (time.perf_counter() - t4) * 1000.0

        self.conversation_store.append_turn(session_id, "user", query)
        self.conversation_store.append_turn(session_id, "assistant", gen_result.answer)

        total_ms = (time.perf_counter() - total_start) * 1000.0
        degradation = self.retrieval_service.degradation_status()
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
            "degraded": degradation["degraded"],
            "degraded_reasons": degradation["degraded_reasons"],
            "stage_latencies_ms": stage_latencies,
            "retrieved_doc_ids": [str(item["id"]) for item in retrieved_results],
        }
        self._record_audit(
            QueryAuditEntry(
                query=query,
                mode=mode,
                filters=merged_filters,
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
