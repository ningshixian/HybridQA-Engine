from __future__ import annotations

from pathlib import Path

from hybrid_qa_service.conversation.store import ConversationStore, scrub_pii
from hybrid_qa_service.core.config import load_settings
from hybrid_qa_service.core.models import SearchMode
from hybrid_qa_service.ingestion.events import EventOperation, KnowledgeEvent
from hybrid_qa_service.ingestion.normalizer import KnowledgeNormalizer
from hybrid_qa_service.rewriting.conditional_rewriter import ConditionalQueryRewriter
from hybrid_qa_service.runtime import ServiceContainer


def test_conversation_store_pii_redaction_and_windowing() -> None:
    store = ConversationStore(redis_url="", max_turns=2, ttl_seconds=60, redact_pii=True)
    assert "138****5678" in scrub_pii("我的手机号是13812345678")
    assert "t***@example.com" in scrub_pii("邮箱 testuser@example.com")

    store.append_turn("sess-1", "user", "手机号13812345678，想重置密码")
    store.append_turn("sess-1", "assistant", "请前往安全中心")
    store.append_turn("sess-1", "user", "第二个问题")
    store.append_turn("sess-1", "assistant", "第二个回复")
    store.append_turn("sess-1", "user", "第三个问题")

    state = store.get_state("sess-1")
    assert len(state.turns) <= 4
    assert "13812345678" not in state.summary
    assert "138****5678" in state.summary


def test_conditional_rewriter_skip_gate_glossary_coref_and_subqueries() -> None:
    rewriter = ConditionalQueryRewriter.from_yaml(Path("configs/glossary.yaml"))

    # 1. Clear single-turn query -> Skip Gate triggers
    clear = rewriter.rewrite("如何重置密码？")
    assert clear.skipped is True
    assert "skip_gate_clear_single_turn" in clear.reasons
    assert clear.extracted_filters.get("category") == "account"

    # 2. Acronym query -> Glossary expansion triggers
    acronym = rewriter.rewrite("车辆 OTA 升级失败怎么办")
    assert acronym.skipped is False
    assert "OTA" in acronym.glossary_hits
    assert "空中固件更新" in acronym.rewritten_query

    # 3. Multi-turn coreference -> Deterministic resolution
    history = [{"role": "user", "content": "车辆 OTA 如何升级？"}]
    coref = rewriter.rewrite("它怎么操作？", history=history)
    assert coref.skipped is False
    assert "OTA" in coref.rewritten_query
    assert "deterministic_coreference_resolved" in coref.reasons

    # 4. Compound query -> Sub-query decomposition
    compound = rewriter.rewrite("如何重置密码，另外车辆 OTA 怎么升级？")
    assert compound.skipped is False
    assert len(compound.sub_queries) == 2


def test_multi_turn_rewrite_and_multi_query_rrf_lift(tmp_path: Path) -> None:
    settings = load_settings(app_env="dev")
    settings.app.artifacts_dir = str(tmp_path / "artifacts")
    settings.app.index_manifest_path = str(tmp_path / "artifacts" / "indexes" / "manifest.json")
    settings.postgres.url = f"sqlite+pysqlite:///{tmp_path / 'qa.db'}"

    container = ServiceContainer(settings, bootstrap_demo=True)
    try:
        history = [{"role": "user", "content": "车辆 OTA 如何升级？"}]
        rewritten = container.rewriter.rewrite("它怎么操作？", history=history)
        hits = container.retrieval_service.search(
            rewritten.rewritten_query,
            top_k=3,
            mode=SearchMode.HYBRID,
            use_cache=False,
        )
        assert hits["results"]
        assert hits["results"][0]["metadata"]["qa_group_id"] == "kb-legacy-001"

        multi = container.retrieval_service.search_multi_query(
            ["如何重置密码？", "车辆 OTA 如何升级？"],
            top_k=5,
            mode=SearchMode.HYBRID,
        )
        group_ids = {item["metadata"]["qa_group_id"] for item in multi["results"]}
        assert {"faq-100", "kb-legacy-001"} <= group_ids
    finally:
        container.close()


def test_normalizer_contextual_header_and_hype_switch() -> None:
    normalizer = KnowledgeNormalizer(contextual_header_enabled=True, hype_enabled=True)
    event = KnowledgeEvent(
        doc_id="faq-200",
        operation=EventOperation.UPSERT,
        payload={
            "id": "faq-200",
            "standard_question": "如何绑定手机号？",
            "answer": "在个人中心绑定。",
            "category": "account",
        },
        source="mysql_faq",
        source_id="faq-200",
    )
    normalized = normalizer.normalize_event(event)
    assert normalized
    doc_payload = normalized[0].payload
    assert str(doc_payload["content"]).startswith("[account] ")
    assert doc_payload["metadata"]["hypothetical_questions"]
