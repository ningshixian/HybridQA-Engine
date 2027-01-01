from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from hybrid_qa_service.core.models import Document, RouteDecision, SearchHit
from hybrid_qa_service.generation.faithfulness import GroundedFaithfulnessVerifier
from hybrid_qa_service.generation.generator import GroundedAnswerGenerator
from hybrid_qa_service.retrieval.rerankers import CrossEncoderReranker
from hybrid_qa_service.retrieval.vector_processor import VectorProcessor


def test_faithfulness_verifier_catches_hallucinated_number_and_passes_grounded() -> None:
    verifier = GroundedFaithfulnessVerifier(backend="heuristic_nli", min_score=0.6)
    contexts = [
        {
            "id": "faq-refund",
            "content": "配件商城订单 7 天无理由退货规则",
            "answer": "自签收起 7 天内且商品完好未拆封可申请无理由退货。",
        }
    ]
    good = verifier.verify("退货期限是多久？", "自签收起 7 天内且商品完好未拆封可申请无理由退货 [1]。", contexts)
    assert good.supported is True
    assert good.unsupported_spans == []
    assert good.score == 1.0

    bad = verifier.verify("退货期限是多久？", "自签收起 15 天内可申请无理由退货 [1]。", contexts)
    assert bad.supported is False
    assert len(bad.unsupported_spans) == 1

    generator = GroundedAnswerGenerator(
        min_confidence_score=0.1,
        llm_enabled=True,
        llm_base_url="http://llm.local/v1",
        llm_api_key="test-key",
        faithfulness_verifier=verifier,
        enforce_faithfulness=True,
    )
    route = RouteDecision(route_name="faq_rag", confidence=0.9, calibrated_prob=0.95, router_tier="tier1_semantic")
    with patch(
        "hybrid_qa_service.generation.generator.chat_completion",
        side_effect=[
            "自签收起 15 天内可无理由退货 [1]。",
            "自签收起 7 天内且商品完好未拆封可申请无理由退货 [1]。",
        ],
    ):
        repaired = generator.generate("退货期限是多久？", route, [{**contexts[0], "score": 0.9, "source": "mysql_faq"}])
    assert repaired.escalated is False
    assert "7 天" in repaired.answer
    assert repaired.faithfulness_score == 1.0


def test_faithfulness_verifier_blocks_when_unrepaired() -> None:
    verifier = GroundedFaithfulnessVerifier(backend="heuristic_nli", min_score=0.6)
    generator = GroundedAnswerGenerator(
        min_confidence_score=0.1,
        llm_enabled=False,
        faithfulness_verifier=verifier,
        enforce_faithfulness=True,
    )
    res = generator._verify_and_finalize(
        query="退货多久？",
        answer_text="自签收起 30 天内免费上门退款 [1]。",
        top_docs=[{"id": "d1", "content": "退货规则", "answer": "签收 7 天内退货。"}],
        citations=[],
        top_score=0.9,
        allow_retry=False,
    )
    assert res.escalated is True
    assert res.guardrail_triggered is True
    assert res.escalation_reason == "faithfulness_violation"


def _mock_httpx_client(json_payload: Any) -> MagicMock:
    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = json_payload
    client = MagicMock()
    client.post.return_value = resp
    client.__enter__.return_value = client
    client.__exit__.return_value = False
    return client


def test_remote_infinity_and_tei_embedding_and_rerank() -> None:
    inf_embed = _mock_httpx_client(
        {"data": [{"index": 1, "embedding": [0.0, 1.0]}, {"index": 0, "embedding": [1.0, 0.0]}]}
    )
    with patch("hybrid_qa_service.retrieval.vector_processor.httpx.Client", return_value=inf_embed) as cls:
        vp = VectorProcessor(
            "BAAI/bge-m3",
            backend="infinity",
            remote_base_url="http://infinity.local:7997",
            allow_hash_fallback=False,
        )
        vecs = vp.encode_raw(["q0", "q1"])
        assert cls.call_args.kwargs["trust_env"] is False
        assert vecs.shape == (2, 2)
        assert vecs[0, 0] == pytest.approx(1.0)
        assert vecs[1, 1] == pytest.approx(1.0)

    tei_embed = _mock_httpx_client([[0.2, 0.8]])
    with patch("hybrid_qa_service.retrieval.vector_processor.httpx.Client", return_value=tei_embed):
        vp_tei = VectorProcessor(
            "BAAI/bge-m3",
            backend="tei",
            remote_base_url="http://tei.local:8080",
            allow_hash_fallback=False,
        )
        vecs_tei = vp_tei.encode_raw(["hello"])
        assert vecs_tei.shape == (1, 2)

    hits = [
        SearchHit(document=Document(id="a", content="doc a", answer="ans a", topic="t"), fused_score=0.5),
        SearchHit(document=Document(id="b", content="doc b", answer="ans b", topic="t"), fused_score=0.5),
    ]
    inf_rerank = _mock_httpx_client(
        {"results": [{"index": 0, "relevance_score": 0.2}, {"index": 1, "relevance_score": 0.9}]}
    )
    with patch("hybrid_qa_service.retrieval.rerankers.httpx.Client", return_value=inf_rerank):
        rr = CrossEncoderReranker(
            "BAAI/bge-reranker-v2-m3",
            backend="infinity",
            remote_base_url="http://infinity.local:7997",
            allow_hash_fallback=False,
        )
        ranked = rr.rerank("query", hits)
        assert [h.document.id for h in ranked] == ["b", "a"]

    tei_rerank = _mock_httpx_client([{"index": 1, "score": 0.95}, {"index": 0, "score": 0.1}])
    with patch("hybrid_qa_service.retrieval.rerankers.httpx.Client", return_value=tei_rerank):
        rr_tei = CrossEncoderReranker(
            "BAAI/bge-reranker-v2-m3",
            backend="tei",
            remote_base_url="http://tei.local:8080",
            allow_hash_fallback=False,
        )
        ranked_tei = rr_tei.rerank("query", hits)
        assert [h.document.id for h in ranked_tei] == ["b", "a"]


def test_remote_embedding_fail_fast_and_fallback() -> None:
    vp_strict = VectorProcessor(
        "BAAI/bge-m3",
        backend="infinity",
        remote_base_url="",
        allow_hash_fallback=False,
    )
    with pytest.raises(RuntimeError):
        vp_strict.encode_raw(["test"])

    vp_fallback = VectorProcessor(
        "BAAI/bge-m3",
        backend="infinity",
        remote_base_url="",
        allow_hash_fallback=True,
    )
    arr = vp_fallback.encode_raw(["test"])
    assert arr.shape == (1, 384)
    assert vp_fallback.degraded is True
    assert vp_fallback.degraded_reason is not None
    assert "infinity" in json.dumps(vp_fallback.degraded_reason)


def test_faithfulness_boundary_safe_numeric_and_midstream_fallback() -> None:
    verifier = GroundedFaithfulnessVerifier(backend="heuristic_nli", min_score=0.6)
    ctx_degree = [{"id": "c1", "content": "充电额度", "answer": "VIP 每年享 1500 度免费超充额度。"}]
    assert verifier.verify("多少度？", "每年享 500 度免费超充额度。", ctx_degree).supported is False

    ctx_days = [{"id": "c2", "content": "退款时效", "answer": "质检通过后3个工作日退款。"}]
    assert verifier.verify("多久退款？", "质检通过后7个工作日退款。", ctx_days).supported is False
    assert verifier.verify("多久退款？", "质检通过后3个工作日退款。", ctx_days).supported is True

    def _broken_stream(**_kwargs: Any):
        yield "部分输出"
        raise RuntimeError("network reset")

    generator = GroundedAnswerGenerator(
        min_confidence_score=0.1,
        llm_enabled=True,
        llm_base_url="http://llm.local/v1",
        llm_api_key="test-key",
        faithfulness_verifier=verifier,
    )
    route = RouteDecision(route_name="faq_rag", confidence=0.9, calibrated_prob=0.95, router_tier="tier1_semantic")
    with patch("hybrid_qa_service.generation.generator.chat_completion_stream", side_effect=_broken_stream):
        events = list(
            generator.generate_stream(
                "多久退款？",
                route,
                [{"id": "c2", "content": "退款时效", "answer": "质检通过后3个工作日退款。", "score": 0.9}],
            )
        )
    final_result, override = events[-1][1]
    assert override is True
    assert "3个工作日" in final_result.answer
