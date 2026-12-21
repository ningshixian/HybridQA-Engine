from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from hybrid_qa_service.api.app import create_app
from hybrid_qa_service.core.config import load_settings
from hybrid_qa_service.core.models import Document, SearchHit, SearchMode
from hybrid_qa_service.retrieval.rerankers import LLMRerankerAdapter
from hybrid_qa_service.retrieval.vector_processor import VectorProcessor
from hybrid_qa_service.runtime import ServiceContainer
from training.finetune_embedding import finetune_embedding
from training.finetune_reranker import finetune_reranker
from training.mine_hard_negatives import mine_hard_negatives


def test_mrl_truncation_and_l2_renormalization() -> None:
    processor = VectorProcessor(
        "BAAI/bge-m3",
        use_whitening=False,
        embedding_dim=64,
        normalize_vectors=True,
        allow_hash_fallback=True,
    )
    vectors = processor.encode_documents(["如何重置密码？", "车辆 OTA 如何升级？"])
    assert vectors.shape == (2, 64)
    norms = np.linalg.norm(vectors, axis=1)
    assert np.allclose(norms, np.ones_like(norms), atol=1e-5)


def test_llm_reranker_rejects_unconfigured_when_fallback_disabled() -> None:
    adapter = LLMRerankerAdapter("openai", allow_fallback=False)
    doc = Document(id="d1", content="如何重置密码？", answer="去安全中心", topic="account")
    hit = SearchHit(document=doc, fused_score=0.5)
    with pytest.raises(NotImplementedError):
        adapter.rerank("重置密码", [hit])


def test_dual_index_switch_and_shadow_mirror(tmp_path: Path) -> None:
    settings = load_settings(app_env="dev")
    settings.app.artifacts_dir = str(tmp_path / "artifacts")
    settings.app.index_manifest_path = str(tmp_path / "artifacts" / "indexes" / "manifest.json")
    settings.postgres.url = f"sqlite+pysqlite:///{tmp_path / 'qa.db'}"
    settings.retrieval.shadow_traffic_ratio = 1.0

    container = ServiceContainer(settings, bootstrap_demo=True)
    try:
        v1 = container.registry.current_version
        extra_doc = Document(id="doc-v2", content="发票申请流程是什么？", answer="在订单详情页开票。", topic="billing")
        v2 = container.registry.rebuild([extra_doc])
        assert v2 != v1
        assert v1 in container.registry.list_versions()
        assert v2 in container.registry.list_versions()

        app = create_app(container=container)
        with TestClient(app) as client:
            switch_resp = client.post(
                "/v1/admin/index/switch",
                json={"target_version": v1, "shadow_version": v2},
            )
            assert switch_resp.status_code == 200
            data = switch_resp.json()["data"]
            assert data["index_version"] == v1
            assert data["shadow_version"] == v2

            # Search runs on active v1 while mirroring shadow v2 without error
            res = container.retrieval_service.search("如何重置密码？", top_k=3, mode=SearchMode.HYBRID, use_cache=False)
            assert res["index_version"] == v1
            assert res["results"]
    finally:
        container.close()


def test_training_pipeline_mine_and_dry_run(tmp_path: Path) -> None:
    triplets_path = tmp_path / "triplets.jsonl"
    triplets = mine_hard_negatives(Path("eval/datasets/cs_golden_template.jsonl"), triplets_path)
    assert triplets_path.exists()
    assert len(triplets) >= 5

    rerank_summary = finetune_reranker(triplets_path, tmp_path / "reranker", dry_run=True)
    assert rerank_summary["num_pairs"] >= len(triplets)

    emb_summary = finetune_embedding(triplets_path, tmp_path / "embedding", dry_run=True)
    assert emb_summary["num_triplets"] == len(triplets)
    assert emb_summary["matryoshka_dims"] == [1024, 512, 256]
