from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from hybrid_qa_service.core.config import load_settings
from hybrid_qa_service.core.models import Document, SearchHit, SearchMode
from hybrid_qa_service.retrieval.filters import acl_filter, time_decay_filter
from hybrid_qa_service.runtime import ServiceContainer


class _StubExternalRetriever:
    def retrieve(self, query: str, *, top_k: int = 5, filters: dict | None = None) -> list[SearchHit]:
        return [
            SearchHit(
                document=Document(
                    id="ext-secret-001",
                    content=f"内部树节点：{query}",
                    answer="仅内部坐席可见。",
                    topic="long_doc",
                    source="pageindex",
                    metadata={"acl_groups": ["internal_agent"]},
                ),
                fused_score=0.99,
            ),
            SearchHit(
                document=Document(
                    id="ext-tree-001",
                    content=f"长文档树节点：{query}",
                    answer="来自外部树索引的权威长文档条款。",
                    topic="long_doc",
                    source="pageindex",
                    metadata={"acl_groups": ["public"]},
                ),
                fused_score=0.92,
            ),
        ][:top_k]


def test_acl_filter_fail_closed_and_time_decay_scale_invariant() -> None:
    now = datetime(2026, 12, 31, tzinfo=timezone.utc)
    pub = SearchHit(
        document=Document(
            id="pub",
            content="p",
            answer="a",
            topic="t",
            metadata={"acl_groups": ["public"]},
            updated_at=now - timedelta(days=500),
        ),
        fused_score=0.016,
    )
    vip = SearchHit(
        document=Document(
            id="vip",
            content="v",
            answer="a",
            topic="t",
            metadata={"acl_groups": ["vip"]},
            updated_at=now - timedelta(days=1),
        ),
        fused_score=0.016,
    )
    internal = SearchHit(
        document=Document(
            id="int", content="i", answer="a", topic="t", metadata={"acl_groups": ["internal_agent"]}, updated_at=now
        ),
        fused_score=0.016,
    )
    assert [h.document.id for h in acl_filter([pub, vip, internal], None)] == ["pub"]
    assert [h.document.id for h in acl_filter([pub, vip, internal], ["vip"])] == ["pub", "vip"]
    assert [h.document.id for h in acl_filter([pub, vip, internal], ["internal_agent"])] == ["pub", "int"]

    # Newer doc beats tied older doc, while exact-match old doc still beats weak irrelevant new doc
    decayed_tie = time_decay_filter([pub, vip], half_life_days=180.0, weight=0.08, now=now)
    assert [h.document.id for h in decayed_tie] == ["vip", "pub"]

    strong_old = SearchHit(
        document=Document(id="strong-old", content="o", answer="a", topic="t", updated_at=now - timedelta(days=700)),
        fused_score=0.0164,
    )
    weak_new = SearchHit(
        document=Document(id="weak-new", content="n", answer="a", topic="t", updated_at=now),
        fused_score=0.0080,
    )
    decayed_rrf = time_decay_filter([weak_new, strong_old], half_life_days=180.0, weight=0.08, now=now)
    assert [h.document.id for h in decayed_rrf] == ["strong-old", "weak-new"]


def test_acl_enforcement_in_retrieval_service_and_external_retriever_hook(tmp_path: Path) -> None:
    settings = load_settings(app_env="dev")
    settings.app.artifacts_dir = str(tmp_path)
    settings.app.index_manifest_path = str(tmp_path / "indexes" / "manifest.json")
    settings.postgres.url = f"sqlite+pysqlite:///{tmp_path / 'p8.db'}"
    settings.training.whitening_path = str(tmp_path / "models" / "whitening.npz")
    settings.retrieval.enforce_acl = True
    settings.retrieval.time_decay_enabled = True

    container = ServiceContainer(
        settings,
        bootstrap_demo=False,
        external_retrievers={"faq_rag": _StubExternalRetriever()},
    )
    try:
        docs = [
            Document(
                id="doc-pub",
                content="公开退款政策",
                answer="7天无理由退款。",
                topic="refund",
                metadata={"acl_groups": ["public"]},
            ),
            Document(
                id="doc-internal",
                content="内部风控退款 SOP 政策",
                answer="仅限内部坐席查看。",
                topic="refund",
                metadata={"acl_groups": ["internal_agent"]},
            ),
        ]
        container.registry.rebuild(docs)

        pub_res = container.retrieval_service.search("退款政策", top_k=5, mode=SearchMode.HYBRID, acl_groups=None)
        assert all(item["id"] != "doc-internal" for item in pub_res["results"])

        int_res = container.retrieval_service.search(
            "退款政策", top_k=5, mode=SearchMode.HYBRID, acl_groups=["internal_agent"]
        )
        assert any(item["id"] == "doc-internal" for item in int_res["results"])

        ext_chat = container.chat(session_id="ext-1", query="如何重置密码？", use_cache=False)
        assert "ext-tree-001" in ext_chat["retrieved_doc_ids"]
        assert "ext-secret-001" not in ext_chat["retrieved_doc_ids"]

        ext_internal = container.chat(
            session_id="ext-2", query="如何重置密码？", acl_groups=["internal_agent"], use_cache=False
        )
        assert "ext-secret-001" in ext_internal["retrieved_doc_ids"]
    finally:
        container.close()
