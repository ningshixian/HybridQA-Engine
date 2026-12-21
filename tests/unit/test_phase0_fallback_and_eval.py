from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from eval.run_retrieval_eval import run_retrieval_evaluation
from eval.validate_dataset import validate_jsonl_dataset
from hybrid_qa_service.core.config import load_settings
from hybrid_qa_service.core.models import Document, SearchHit
from hybrid_qa_service.main import app
from hybrid_qa_service.retrieval.rerankers import CrossEncoderReranker
from hybrid_qa_service.retrieval.vector_processor import VectorProcessor


def test_prod_config_disables_hash_fallback() -> None:
    prod_settings = load_settings(app_env="prod")
    assert prod_settings.training.allow_hash_fallback is False
    assert prod_settings.rerank.allow_hash_fallback is False


def test_vector_processor_fail_fast_when_fallback_disabled() -> None:
    processor = VectorProcessor(
        "/nonexistent/local/model",
        allow_hash_fallback=False,
        local_files_only=True,
    )
    with pytest.raises(RuntimeError, match="does not exist"):
        processor.encode_raw(["测试问题"])


def test_reranker_fail_fast_when_fallback_disabled() -> None:
    reranker = CrossEncoderReranker(
        "/nonexistent/local/reranker",
        allow_hash_fallback=False,
        local_files_only=True,
    )
    doc = Document(id="d1", content="如何重置密码？", answer="去安全中心", topic="account")
    hit = SearchHit(document=doc, fused_score=0.5)
    with pytest.raises(RuntimeError, match="does not exist"):
        reranker.rerank("重置密码", [hit])


def test_health_and_search_expose_degradation_flags() -> None:
    with TestClient(app) as client:
        search_resp = client.post(
            "/v1/search",
            json={"query": "如何重置密码？", "top_k": 3, "mode": "hybrid", "use_cache": False},
        )
        assert search_resp.status_code == 200
        search_payload = search_resp.json()
        assert "degraded" in search_payload
        assert "degraded_reasons" in search_payload

        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health_payload = health_resp.json()
        assert health_payload["status"] == "ok"
        assert health_payload["degraded"] is True
        assert len(health_payload["degraded_reasons"]) >= 1


def test_golden_dataset_validation_and_offline_eval(tmp_path: Path) -> None:
    dataset_path = Path("eval/datasets/cs_golden_template.jsonl")
    records, errors = validate_jsonl_dataset(dataset_path)
    assert not errors
    assert len(records) >= 10

    output_file = tmp_path / "baseline_report.json"
    report = run_retrieval_evaluation(dataset_path, output_path=output_file)
    assert output_file.exists()
    metrics = report["metrics"]
    expected_keys = (
        "recall_at_5",
        "recall_at_10",
        "recall_at_50",
        "mrr_at_10",
        "ndcg_at_10",
        "latency_p50_ms",
        "latency_p95_ms",
    )
    for key in expected_keys:
        assert key in metrics
    assert metrics["recall_at_5"] > 0.0
