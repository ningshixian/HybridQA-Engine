from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from hybrid_qa_service.api.mcp_server import HybridQAMCPHandler
from hybrid_qa_service.core.config import load_settings
from hybrid_qa_service.core.tracing import TraceRecorder
from hybrid_qa_service.retrieval.semantic_cache import SemanticAnswerCache
from hybrid_qa_service.runtime import ServiceContainer


class _FakeEncoder:
    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self._vectors = vectors

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        return np.asarray([self._vectors.get(text, [0.0, 1.0]) for text in texts], dtype=np.float32)


def test_semantic_cache_hit_parity_acl_and_version_isolation() -> None:
    encoder = _FakeEncoder(
        {
            "如何退款": [1.0, 0.0],
            "怎么申请退款": [0.99, 0.14],  # cosine ~0.99
            "超过 7 天怎么退款": [0.99, 0.14],
            "7天内怎么退款": [0.99, 0.14],
            "15天内怎么退款": [0.99, 0.14],
        }
    )
    cache = SemanticAnswerCache(encoder, similarity_threshold=0.94, require_numeric_parity=True)
    payload: dict[str, Any] = {"answer": "退款规则说明", "confidence_level": "high", "escalated": False}

    # Eligible single-turn FAQ stored
    assert cache.store(
        "如何退款",
        payload,
        index_version="v1",
        tenant="demo",
        acl_groups=["public"],
        filters=None,
        route_name="faq_rag",
        history=[],
    )

    # Paraphrase hits
    hit, sim = cache.lookup(
        "怎么申请退款",
        index_version="v1",
        tenant="demo",
        acl_groups=["public"],
        filters=None,
        route_name="faq_rag",
        history=[],
    )
    assert hit is not None
    assert hit["answer"] == "退款规则说明"
    assert sim >= 0.94

    # Qualifier / numeric mismatch rejected even at cosine ~0.99
    miss_qual, _ = cache.lookup(
        "超过 7 天怎么退款",
        index_version="v1",
        tenant="demo",
        acl_groups=["public"],
        filters=None,
        route_name="faq_rag",
        history=[],
    )
    assert miss_qual is None

    # Numeric parity check between 7 and 15 days
    assert cache.store(
        "7天内怎么退款",
        {"answer": "7天规则", "confidence_level": "high"},
        index_version="v1",
        tenant="demo",
        acl_groups=["public"],
        filters=None,
        route_name="faq_rag",
        history=[],
    )
    miss_num, _ = cache.lookup(
        "15天内怎么退款",
        index_version="v1",
        tenant="demo",
        acl_groups=["public"],
        filters=None,
        route_name="faq_rag",
        history=[],
    )
    assert miss_num is None

    # Multi-turn history skipped
    miss_multi, _ = cache.lookup(
        "怎么申请退款",
        index_version="v1",
        tenant="demo",
        acl_groups=["public"],
        filters=None,
        route_name="faq_rag",
        history=[{"role": "user", "content": "hi"}],
    )
    assert miss_multi is None

    # Different ACL group isolated
    miss_acl, _ = cache.lookup(
        "怎么申请退款",
        index_version="v1",
        tenant="demo",
        acl_groups=["vip"],
        filters=None,
        route_name="faq_rag",
        history=[],
    )
    assert miss_acl is None

    # Different index version invalidated
    miss_ver, _ = cache.lookup(
        "怎么申请退款",
        index_version="v2",
        tenant="demo",
        acl_groups=["public"],
        filters=None,
        route_name="faq_rag",
        history=[],
    )
    assert miss_ver is None
    assert cache.stats()["hits"] == 1


def test_mcp_handler_and_trace_recorder(tmp_path: Path) -> None:
    settings = load_settings(app_env="dev")
    settings.app.artifacts_dir = str(tmp_path)
    settings.app.index_manifest_path = str(tmp_path / "indexes" / "manifest.json")
    settings.postgres.url = f"sqlite+pysqlite:///{tmp_path / 'mcp.db'}"
    settings.training.whitening_path = str(tmp_path / "models" / "whitening.npz")
    container = ServiceContainer(settings, bootstrap_demo=True)
    try:
        handler = HybridQAMCPHandler(container)
        init_res = handler.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        assert init_res is not None
        assert init_res["result"]["protocolVersion"] == "2024-11-05"

        list_res = handler.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        assert list_res is not None
        tool_names = {t["name"] for t in list_res["result"]["tools"]}
        assert tool_names == {"hybrid_search", "guarded_chat", "route_query", "index_status"}

        for tool_name, args in (
            ("hybrid_search", {"query": "如何重置密码？", "top_k": 3}),
            ("guarded_chat", {"query": "如何重置密码？", "session_id": "mcp-s1"}),
            ("route_query", {"query": "车辆 OTA 如何升级？"}),
            ("index_status", {}),
        ):
            call_res = handler.handle(
                {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": tool_name, "arguments": args}}
            )
            assert call_res is not None
            assert call_res["result"]["isError"] is False
            parsed = json.loads(call_res["result"]["content"][0]["text"])
            assert isinstance(parsed, dict)

        err_res = handler.handle(
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "nonexistent", "arguments": {}}}
        )
        assert err_res is not None
        assert err_res["result"]["isError"] is True

        recorder = TraceRecorder(enabled=True, max_traces=5)
        with recorder.start_trace("test.root") as rec:
            with recorder.span(rec, "retrieval", kind="RETRIEVER") as attrs:
                attrs["hits"] = 3
        traces = recorder.recent_traces(limit=5)
        assert len(traces) == 1
        assert traces[0]["trace_id"] == rec.trace_id
        assert traces[0]["spans"][0]["kind"] == "RETRIEVER"

        # Duplicate store replaces in place without growing entry count
        from hybrid_qa_service.retrieval.semantic_cache import SemanticAnswerCache

        sc = SemanticAnswerCache(container.registry.vector_processor, similarity_threshold=0.94)
        sc.store(
            "如何重置密码？",
            {"answer": "v1", "confidence_level": "high"},
            index_version="v1",
            tenant="demo",
            acl_groups=None,
            filters=None,
            route_name="faq_rag",
            history=[],
        )
        sc.store(
            "如何重置密码？",
            {"answer": "v2", "confidence_level": "high"},
            index_version="v1",
            tenant="demo",
            acl_groups=None,
            filters=None,
            route_name="faq_rag",
            history=[],
        )
        assert sc.stats()["entries"] == 1
        hit, _ = sc.lookup(
            "如何重置密码？",
            index_version="v1",
            tenant="demo",
            acl_groups=None,
            filters=None,
            route_name="faq_rag",
            history=[],
        )
        assert hit is not None and hit["answer"] == "v2"

        # Dynamic attributes are flushed to OTel span on exit
        class _FakeOtelSpan:
            def __init__(self) -> None:
                self.attrs: dict[str, Any] = {}

            def set_attribute(self, key: str, value: Any) -> None:
                self.attrs[key] = value

        class _FakeSpanCtx:
            def __init__(self, span: _FakeOtelSpan) -> None:
                self.span = span

            def __enter__(self) -> _FakeOtelSpan:
                return self.span

            def __exit__(self, *args: Any) -> None:
                return None

        fake_span = _FakeOtelSpan()

        class _FakeTracer:
            def start_as_current_span(self, name: str, attributes: dict[str, Any] | None = None) -> _FakeSpanCtx:
                return _FakeSpanCtx(fake_span)

        recorder._otel_tracer = _FakeTracer()
        with recorder.start_trace("otel.root") as rec2:
            with recorder.span(rec2, "retrieval", kind="RETRIEVER") as attrs:
                attrs["hybrid_qa.hit_count"] = 5
        assert fake_span.attrs["hybrid_qa.hit_count"] == 5

        # Invalid MCP args return isError=True
        bad_args = handler.handle(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "hybrid_search", "arguments": {"query": "   "}},
            }
        )
        assert bad_args is not None and bad_args["result"]["isError"] is True
        bad_acl = handler.handle(
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {"name": "hybrid_search", "arguments": {"query": "密码", "acl_groups": "vip"}},
            }
        )
        assert bad_acl is not None and bad_acl["result"]["isError"] is True
    finally:
        container.close()
