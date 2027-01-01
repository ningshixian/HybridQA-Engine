from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import uuid4

from hybrid_qa_service.core.config import Settings
from hybrid_qa_service.core.models import Document, QueryAuditEntry, SearchHit, SearchMode
from hybrid_qa_service.core.text import normalize_query
from hybrid_qa_service.retrieval.bm25_index import BM25MicroBatchIndexer
from hybrid_qa_service.retrieval.cache import QueryCache
from hybrid_qa_service.retrieval.dense_index import DenseFaissIndex
from hybrid_qa_service.retrieval.filters import (
    acl_filter,
    pre_filter,
    priority_rule_filter,
    time_decay_filter,
    validity_filter,
)
from hybrid_qa_service.retrieval.fusion import (
    FusionStrategy,
    apply_rerank_scores,
    fuse_hits,
    similarity_payload,
)
from hybrid_qa_service.retrieval.rerankers import CrossEncoderReranker, LLMRerankerAdapter
from hybrid_qa_service.retrieval.store import InMemoryDocumentStore
from hybrid_qa_service.retrieval.vector_processor import VectorProcessor

logger = logging.getLogger(__name__)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class HybridIndexRegistry:
    """Manages active & optional shadow dense/sparse indexes and checksum-verified atomic snapshots."""

    def __init__(self, settings: Settings, *, load_shadow: bool = True) -> None:
        self.settings = settings
        self.store = InMemoryDocumentStore()
        self.vector_processor = VectorProcessor(
            model_name=settings.training.encoder_model_name,
            whitening_dim=settings.training.whitening_dim,
            normalize_vectors=settings.training.normalize_vectors,
            allow_hash_fallback=settings.training.allow_hash_fallback,
            local_files_only=settings.training.local_files_only,
            use_whitening=settings.training.use_whitening,
            embedding_dim=settings.training.embedding_dim,
            backend=settings.training.backend,
            remote_base_url=settings.training.remote_base_url,
            remote_api_key=settings.training.remote_api_key,
            remote_timeout_seconds=settings.training.remote_timeout_seconds,
        )
        self.dense = DenseFaissIndex(
            self.vector_processor,
            self.store,
            index_type=settings.retrieval.dense_index_type,
            oversample_factor=settings.retrieval.quantized_oversample_factor,
        )
        self.sparse = BM25MicroBatchIndexer(
            self.store,
            rebuild_interval_seconds=settings.retrieval.bm25_rebuild_interval_seconds,
            rebuild_event_threshold=settings.retrieval.bm25_rebuild_event_threshold,
        )
        self.current_version = "bootstrap"
        self.shadow_version: str | None = None
        self.shadow_registry: HybridIndexRegistry | None = None
        self.manifest_path = settings.resolve_path(settings.app.index_manifest_path)
        self.indexes_dir = self.manifest_path.parent
        self.load_latest()
        if load_shadow and settings.retrieval.shadow_version:
            self.load_shadow(settings.retrieval.shadow_version)

    def rebuild(self, documents: list[Document]) -> str:
        """Full index rebuild with single-pass encoding and atomic snapshot publication."""
        self.store.replace_all(documents)
        transformed_vectors = None
        if documents:
            raw_vectors = self.vector_processor.encode_raw([document.content for document in documents])
            if self.settings.training.use_whitening:
                self.vector_processor.fit_whitening(raw_vectors)
                whitening_path = self.settings.resolve_path(self.settings.training.whitening_path)
                self.vector_processor.save_whitening(whitening_path)
            else:
                self.vector_processor.kernel = None
                self.vector_processor.bias = None
            transformed_vectors = self.vector_processor.transform_and_normalize(raw_vectors)
        self.dense.rebuild(documents, embeddings=transformed_vectors)
        self.sparse.rebuild(documents)
        self.current_version = self._snapshot()
        return self.current_version

    def upsert(self, documents: list[Document]) -> str:
        """Incrementally upsert documents across shared store, dense, and sparse indexes."""
        if not documents:
            return self.current_version
        self.store.upsert_many(documents)
        self.dense.upsert(documents)
        self.sparse.queue_documents(documents)
        self.sparse.apply_pending()
        self.current_version = self._snapshot()
        return self.current_version

    def delete_by_source(self, source_id: str) -> str:
        """Delete all expanded child documents matching a source_id."""
        document_ids = [document.id for document in self.store.all() if document.source_id == source_id]
        if not document_ids:
            return self.current_version
        self.store.delete_many(document_ids)
        self.dense.delete(document_ids)
        self.sparse.queue_deletes(document_ids)
        self.sparse.apply_pending()
        self.current_version = self._snapshot()
        return self.current_version

    def all_documents(self) -> list[Document]:
        return self.store.all()

    def status(self) -> dict[str, Any]:
        return {
            "index_version": self.current_version,
            "shadow_version": self.shadow_version,
            "available_versions": self.list_versions(),
            "document_count": self.store.size(),
            "manifest_path": str(self.manifest_path),
        }

    def list_versions(self) -> list[str]:
        """List persisted snapshot version directories available for rollback or shadow loading."""
        if not self.indexes_dir.exists():
            return []
        return sorted(
            entry.name for entry in self.indexes_dir.iterdir() if entry.is_dir() and (entry / "documents.json").exists()
        )

    def _load_snapshot_dir(self, version: str, version_dir: Path, checksums: dict[str, str] | None = None) -> bool:
        if not version_dir.exists() or not (version_dir / "documents.json").exists():
            return False
        if isinstance(checksums, dict) and not self._verify_checksums(version_dir, checksums):
            return False
        docs_store = InMemoryDocumentStore.load(version_dir / "documents.json")
        if docs_store.size() == 0:
            return False
        self.store.replace_all(docs_store.all())
        whitening_path = self.settings.resolve_path(self.settings.training.whitening_path)
        if self.settings.training.use_whitening and whitening_path.exists():
            self.vector_processor.load_whitening(whitening_path)
        dense_dir = version_dir / "dense"
        if (dense_dir / "embeddings.npz").exists():
            self.dense.load(dense_dir)
            if self.dense._embeddings.size > 0:
                probe_dim = self.vector_processor.encode_query("probe").shape[0]
                if self.dense._embeddings.shape[1] != probe_dim:
                    self.dense.rebuild(self.store.all())
        else:
            self.dense.rebuild(self.store.all())
        bm25_dir = version_dir / "bm25"
        if (bm25_dir / "meta.json").exists():
            self.sparse.load(bm25_dir)
        else:
            self.sparse.rebuild(self.store.all())
        self.current_version = version
        return True

    def _write_manifest(self, version: str, version_dir: Path, files: list[Path]) -> None:
        checksums = {str(path.relative_to(version_dir)): _sha256_file(path) for path in files}
        manifest = {
            "version": version,
            "version_dir": version,
            "document_count": self.store.size(),
            "checksums": checksums,
        }
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.manifest_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_path, self.manifest_path)

    def switch_version(self, target_version: str) -> dict[str, Any]:
        """Atomically switch active index to a previously persisted snapshot version (rollback / promotion)."""
        version_dir = (self.indexes_dir / target_version).resolve()
        if not version_dir.exists() or not (version_dir / "documents.json").exists():
            raise ValueError(f"Index snapshot version not found: {target_version}")
        if not self._load_snapshot_dir(target_version, version_dir):
            raise RuntimeError(f"Failed to load index snapshot version: {target_version}")
        self._write_manifest(target_version, version_dir, [p for p in version_dir.rglob("*") if p.is_file()])
        return self.status()

    def load_shadow(self, shadow_version: str | None) -> bool:
        """Load a secondary shadow snapshot for non-blocking traffic mirroring."""
        if not shadow_version:
            self.shadow_version = None
            self.shadow_registry = None
            return False
        version_dir = (self.indexes_dir / shadow_version).resolve()
        if not version_dir.exists() or not (version_dir / "documents.json").exists():
            logger.warning("Shadow index version not found: %s", shadow_version)
            return False
        shadow = HybridIndexRegistry(self.settings, load_shadow=False)
        if shadow._load_snapshot_dir(shadow_version, version_dir):
            self.shadow_version = shadow_version
            self.shadow_registry = shadow
            return True
        return False

    def _resolve_snapshot_dir(self, payload: dict[str, Any]) -> Path:
        raw_dir = payload.get("version_dir") or payload["version"]
        candidate = Path(raw_dir)
        if candidate.is_absolute():
            return candidate if candidate.exists() else self.indexes_dir / str(payload["version"])
        return (self.indexes_dir / candidate).resolve()

    @staticmethod
    def _verify_checksums(version_dir: Path, checksums: dict[str, str]) -> bool:
        for rel_path, expected_digest in checksums.items():
            target = (version_dir / rel_path).resolve()
            if not target.exists() or _sha256_file(target) != expected_digest:
                logger.warning("Snapshot integrity check failed for %s", target)
                return False
        return True

    def load_latest(self) -> None:
        """Restore the latest persisted index snapshot from the manifest."""
        if not self.manifest_path.exists():
            return
        payload = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        checksums = payload.get("checksums")
        self._load_snapshot_dir(
            str(payload["version"]),
            self._resolve_snapshot_dir(payload),
            checksums if isinstance(checksums, dict) else None,
        )

    def _snapshot(self) -> str:
        """Persist current indexes in pickle-free formats and atomically update manifest."""
        version = uuid4().hex
        version_dir = self.indexes_dir / version
        version_dir.mkdir(parents=True, exist_ok=True)
        docs_path = version_dir / "documents.json"
        self.store.save(docs_path)
        dense_files = self.dense.persist(version_dir / "dense")
        sparse_files = self.sparse.persist(version_dir / "bm25")
        self._write_manifest(version, version_dir, [docs_path, *dense_files, *sparse_files])
        return version


class RetrievalService:
    """Orchestrates query normalization, caching, hybrid recall, filtering, and reranking."""

    def __init__(
        self,
        settings: Settings,
        registry: HybridIndexRegistry,
        cache: QueryCache,
        audit_hook: Callable[[QueryAuditEntry], None] | None = None,
    ) -> None:
        self.settings = settings
        self.registry = registry
        self.cache = cache
        self.audit_hook = audit_hook
        self.cross_encoder = CrossEncoderReranker(
            settings.rerank.cross_encoder_model,
            allow_hash_fallback=settings.rerank.allow_hash_fallback,
            local_files_only=settings.rerank.local_files_only,
            backend=settings.rerank.backend,
            remote_base_url=settings.rerank.remote_base_url,
            remote_api_key=settings.rerank.remote_api_key,
            remote_timeout_seconds=settings.rerank.remote_timeout_seconds,
        )
        self.llm_reranker = (
            LLMRerankerAdapter(
                settings.rerank.llm_provider,
                base_url=settings.rerank.llm_base_url,
                api_key=settings.rerank.llm_api_key,
                model=settings.rerank.llm_model,
                timeout_seconds=settings.rerank.llm_timeout_seconds,
                allow_fallback=settings.rerank.allow_hash_fallback,
            )
            if settings.rerank.enable_llm
            else None
        )

    def degradation_status(self) -> dict[str, Any]:
        """Report explicit fallback degradation state across embedding and reranker components."""
        reasons: list[str] = []
        if self.registry.vector_processor.degraded and self.registry.vector_processor.degraded_reason:
            reasons.append(self.registry.vector_processor.degraded_reason)
        if self.cross_encoder.degraded and self.cross_encoder.degraded_reason:
            reasons.append(self.cross_encoder.degraded_reason)
        if self.llm_reranker is not None and self.llm_reranker.degraded and self.llm_reranker.degraded_reason:
            reasons.append(self.llm_reranker.degraded_reason)
        return {"degraded": bool(reasons), "degraded_reasons": reasons}

    def _recall_single(self, normalized_query: str, mode: SearchMode) -> list[SearchHit]:
        dense_hits = (
            self.registry.dense.search(normalized_query, self.settings.retrieval.dense_candidates)
            if mode in {SearchMode.SEMANTIC, SearchMode.HYBRID}
            else []
        )
        bm25_hits = (
            self.registry.sparse.search(normalized_query, self.settings.retrieval.bm25_candidates)
            if mode in {SearchMode.BM25, SearchMode.HYBRID}
            else []
        )
        if mode == SearchMode.SEMANTIC:
            return dense_hits
        if mode == SearchMode.BM25:
            return bm25_hits
        strategy: FusionStrategy = self.settings.retrieval.fusion_strategy
        return fuse_hits(
            dense_hits,
            bm25_hits,
            dense_weight=self.settings.retrieval.fusion_weights["dense"],
            bm25_weight=self.settings.retrieval.fusion_weights["bm25"],
            limit=self.settings.retrieval.fused_candidates,
            strategy=strategy,
            rrf_k=self.settings.retrieval.rrf_k,
        )

    def _finalize_hits(
        self,
        hits: list[SearchHit],
        *,
        query: str,
        normalized_query: str,
        top_k: int,
        mode: SearchMode,
        filters: dict[str, Any] | None,
        acl_groups: list[str] | None,
        use_rerank: bool,
        debug: bool,
    ) -> dict[str, Any]:
        filtered_hits = validity_filter(pre_filter(hits, filters))
        if self.settings.retrieval.enforce_acl:
            filtered_hits = acl_filter(filtered_hits, acl_groups)
        hits = priority_rule_filter(filtered_hits, self.settings.rules.source_priority)
        if self.settings.retrieval.time_decay_enabled:
            hits = time_decay_filter(
                hits,
                half_life_days=self.settings.retrieval.time_decay_half_life_days,
                weight=self.settings.retrieval.time_decay_weight,
            )
        rerank_k = self.settings.retrieval.rerank_candidates
        if use_rerank and hits[:rerank_k]:
            active_reranker = self.llm_reranker or self.cross_encoder
            reranked = active_reranker.rerank(normalized_query, hits[:rerank_k], {"mode": mode.value})
            reranked = apply_rerank_scores(
                reranked,
                fused_weight=self.settings.retrieval.final_score_weights["fused"],
                rerank_weight=self.settings.retrieval.final_score_weights["rerank"],
            )
            hits = reranked + hits[rerank_k:]

        degradation = self.degradation_status()
        return {
            "query": query,
            "normalized_query": normalized_query,
            "mode": mode.value,
            "top_k": top_k,
            "topic": hits[0].document.topic if hits else None,
            "index_version": self.registry.current_version,
            "cache_hit": False,
            "degraded": degradation["degraded"],
            "degraded_reasons": degradation["degraded_reasons"],
            "results": [
                {
                    "id": hit.document.id,
                    "content": hit.document.content,
                    "answer": hit.document.answer,
                    "topic": hit.document.topic,
                    "score": hit.fused_score,
                    "metadata": hit.document.metadata,
                    "source": hit.document.source,
                    "debug": hit.to_dict() if debug else None,
                }
                for hit in hits[:top_k]
            ],
        }

    def search(
        self,
        query: str,
        top_k: int,
        mode: SearchMode,
        filters: dict[str, Any] | None = None,
        acl_groups: list[str] | None = None,
        use_cache: bool = True,
        use_rerank: bool = True,
        debug: bool = False,
    ) -> dict[str, Any]:
        """Execute a full retrieval pipeline."""
        started = time.perf_counter()
        normalized_query = normalize_query(query)
        tenant = str((filters or {}).get("tenant", self.settings.rules.default_tenant))
        language = str((filters or {}).get("language", self.settings.rules.default_language))
        cache_key = self.cache.key_for(normalized_query, filters, tenant, language, acl_groups=acl_groups)
        if use_cache:
            cached = self.cache.get(cache_key, self.registry.current_version)
            if cached:
                result = {**cached, "cache_hit": True}
                self._emit_audit(query, mode, filters, top_k, result, cache_hit=True, started=started)
                return result

        hits = self._recall_single(normalized_query, mode)
        payload = self._finalize_hits(
            hits,
            query=query,
            normalized_query=normalized_query,
            top_k=top_k,
            mode=mode,
            filters=filters,
            acl_groups=acl_groups,
            use_rerank=use_rerank,
            debug=debug,
        )
        if use_cache:
            self.cache.set(cache_key, payload)
        self._maybe_mirror_shadow(normalized_query, top_k, mode, filters, payload)
        self._emit_audit(query, mode, filters, top_k, payload, cache_hit=False, started=started)
        return payload

    def search_multi_query(
        self,
        queries: list[str],
        top_k: int,
        mode: SearchMode = SearchMode.HYBRID,
        filters: dict[str, Any] | None = None,
        acl_groups: list[str] | None = None,
        use_rerank: bool = True,
        debug: bool = False,
    ) -> dict[str, Any]:
        """Run recall per sub-query, fuse across sub-queries with RRF, then filter and rerank."""
        cleaned = [q.strip() for q in queries if q and q.strip()]
        if len(cleaned) <= 1:
            return self.search(
                cleaned[0] if cleaned else "",
                top_k=top_k,
                mode=mode,
                filters=filters,
                acl_groups=acl_groups,
                use_cache=False,
                use_rerank=use_rerank,
                debug=debug,
            )

        started = time.perf_counter()
        rrf_k = max(1, self.settings.retrieval.rrf_k)
        rrf_scores: dict[str, float] = {}
        hit_by_id: dict[str, SearchHit] = {}
        for sub_query in cleaned:
            for rank, hit in enumerate(self._recall_single(normalize_query(sub_query), mode), start=1):
                doc_id = hit.document.id
                rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (1.0 / (rrf_k + rank))
                hit_by_id.setdefault(doc_id, hit)

        merged_hits = [
            hit_by_id[doc_id].copy_with(fused_score=score)
            for doc_id, score in sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)
        ][: self.settings.retrieval.fused_candidates]

        combined_query = " ".join(cleaned)
        payload = self._finalize_hits(
            merged_hits,
            query=combined_query,
            normalized_query=normalize_query(combined_query),
            top_k=top_k,
            mode=mode,
            filters=filters,
            acl_groups=acl_groups,
            use_rerank=use_rerank,
            debug=debug,
        )
        self._emit_audit(combined_query, mode, filters, top_k, payload, cache_hit=False, started=started)
        return payload

    def _maybe_mirror_shadow(
        self,
        normalized_query: str,
        top_k: int,
        mode: SearchMode,
        filters: dict[str, Any] | None,
        primary_payload: dict[str, Any],
    ) -> None:
        shadow = self.registry.shadow_registry
        ratio = self.settings.retrieval.shadow_traffic_ratio
        if shadow is None or ratio <= 0.0:
            return
        bucket = int(hashlib.sha256(normalized_query.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
        if bucket > ratio:
            return
        try:
            shadow_hits = (
                shadow.dense.search(normalized_query, top_k)
                if mode != SearchMode.BM25
                else shadow.sparse.search(normalized_query, top_k)
            )
            primary_top = [item["id"] for item in primary_payload.get("results", [])]
            shadow_top = [hit.document.id for hit in shadow_hits[:top_k]]
            overlap = len(set(primary_top) & set(shadow_top)) / max(1, len(primary_top))
            logger.info(
                "Shadow index comparison active=%s shadow=%s overlap@%d=%.3f",
                self.registry.current_version,
                shadow.current_version,
                top_k,
                overlap,
            )
        except Exception as exc:
            logger.warning("Shadow index mirror failed: %s", exc)

    def _emit_audit(
        self,
        query: str,
        mode: SearchMode,
        filters: dict[str, Any] | None,
        top_k: int,
        payload: dict[str, Any],
        *,
        cache_hit: bool,
        started: float,
    ) -> None:
        if self.audit_hook is None:
            return
        latency_ms = (time.perf_counter() - started) * 1000.0
        self.audit_hook(
            QueryAuditEntry(
                query=query,
                mode=mode,
                filters=filters,
                top_k=top_k,
                response_payload=payload,
                cache_hit=cache_hit,
                latency_ms=latency_ms,
            )
        )

    def similarity(self, query: str, top_k: int = 5) -> dict[str, Any]:
        """Rank existing documents by cosine similarity to the query."""
        documents = self.registry.all_documents()
        query_vector = self.registry.vector_processor.encode_query(normalize_query(query))
        ranked = similarity_payload(query_vector, documents, self.registry.vector_processor)[:top_k]
        return {"query": query, "results": ranked}

    def rebuild(self, documents: list[Document]) -> dict[str, Any]:
        """Rebuild all retrieval indexes from the supplied documents."""
        version = self.registry.rebuild(documents)
        return {"status": "ok", "index_version": version, "document_count": len(documents)}
