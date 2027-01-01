from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from eval.common import latency_percentiles, write_eval_report
from eval.validate_dataset import validate_jsonl_dataset
from hybrid_qa_service.core.config import load_settings
from hybrid_qa_service.core.models import Document, SearchMode
from hybrid_qa_service.runtime import ServiceContainer


def _hit_ids(item: dict[str, Any]) -> set[str]:
    meta = item.get("metadata") or {}
    return {str(v) for v in (item.get("id"), meta.get("qa_group_id"), item.get("source_id")) if v}


def _recall_at_k(ranked: list[set[str]], rel: set[str], k: int) -> float:
    return len({i for s in ranked[:k] for i in (s & rel)}) / len(rel) if rel else 0.0


def _mrr_at_k(ranked: list[set[str]], rel: set[str], k: int) -> float:
    return next((1.0 / r for r, s in enumerate(ranked[:k], 1) if s & rel), 0.0)


def _ndcg_at_k(ranked: list[set[str]], rel: set[str], k: int) -> float:
    if not rel:
        return 0.0
    seen: set[str] = set()
    dcg = 0.0
    for r, s in enumerate(ranked[:k], 1):
        new_hits = (s & rel) - seen
        if new_hits:
            seen.update(new_hits)
            dcg += 1.0 / math.log2(r + 1)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(rel), k) + 1))
    return dcg / idcg if idcg > 0 else 0.0


def _build_eval_container(
    *,
    app_env: str,
    data_path: Path | None,
    tmp_dir: Path | None,
    extra_documents: list[Document] | None = None,
    time_decay_enabled: bool | None = None,
) -> ServiceContainer:
    settings = load_settings(app_env=app_env)
    if tmp_dir is not None:
        settings.app.artifacts_dir = str(tmp_dir)
        settings.app.index_manifest_path = str(tmp_dir / "indexes" / "manifest.json")
        settings.postgres.url = f"sqlite+pysqlite:///{tmp_dir / 'eval.db'}"
        settings.training.whitening_path = str(tmp_dir / "models" / "whitening.npz")
    if time_decay_enabled is not None and hasattr(settings.retrieval, "time_decay_enabled"):
        settings.retrieval.time_decay_enabled = time_decay_enabled
    if data_path is not None:
        settings.app.data_path = str(data_path.resolve())
        container = ServiceContainer(settings, bootstrap_demo=False)
        raw = json.loads(data_path.read_text(encoding="utf-8"))
        docs = container.converter.convert_many(raw)
        if extra_documents:
            docs.extend(extra_documents)
        container.registry.rebuild(docs)
        return container
    return ServiceContainer(settings, bootstrap_demo=True)


def run_retrieval_evaluation(
    dataset_path: Path,
    *,
    mode: SearchMode = SearchMode.HYBRID,
    use_rerank: bool = True,
    use_rewrite: bool = False,
    data_path: Path | None = None,
    extra_documents: list[Document] | None = None,
    time_decay_enabled: bool | None = None,
    output_path: Path | None = None,
    app_env: str = "dev",
    acl_groups: list[str] | None = None,
) -> dict[str, Any]:
    records, errors = validate_jsonl_dataset(dataset_path)
    if errors:
        raise ValueError(f"Invalid dataset {dataset_path}: {errors}")
    base_settings = load_settings(app_env=app_env)
    ctx = tempfile.TemporaryDirectory(prefix="hybridqa-eval-") if data_path is not None else None
    tmp_dir = Path(ctx.name) if ctx is not None else None
    container = _build_eval_container(
        app_env=app_env,
        data_path=data_path,
        tmp_dir=tmp_dir,
        extra_documents=extra_documents,
        time_decay_enabled=time_decay_enabled,
    )
    try:
        rows = [r for r in records if r.get("relevant_doc_ids")]
        latencies, r5s, r10s, r50s, mrrs, ndcgs = [], [], [], [], [], []
        per_tag: dict[str, dict[str, list[float]]] = {}
        details: list[dict[str, Any]] = []
        for row in rows:
            rel = {str(d) for d in row["relevant_doc_ids"]}
            t0 = time.perf_counter()
            query_text = row["query"]
            filters = row.get("expected_filters")
            if use_rewrite:
                rw = container.rewriter.rewrite(query_text, history=row.get("history"))
                merged_filters = dict(filters) if filters else None
                if rw.extracted_filters:
                    merged_filters = dict(merged_filters or {})
                    for k, v in rw.extracted_filters.items():
                        merged_filters.setdefault(k, v)
                if len(rw.sub_queries) >= 2:
                    resp = container.retrieval_service.search_multi_query(
                        rw.sub_queries,
                        top_k=50,
                        mode=mode,
                        filters=merged_filters,
                        acl_groups=acl_groups,
                        use_rerank=use_rerank,
                    )
                else:
                    resp = container.retrieval_service.search(
                        query=rw.rewritten_query,
                        top_k=50,
                        mode=mode,
                        filters=merged_filters,
                        acl_groups=acl_groups,
                        use_cache=False,
                        use_rerank=use_rerank,
                    )
            else:
                search_kwargs: dict[str, Any] = {
                    "query": query_text,
                    "top_k": 50,
                    "mode": mode,
                    "filters": filters,
                    "use_cache": False,
                    "use_rerank": use_rerank,
                }
                if acl_groups is not None:
                    search_kwargs["acl_groups"] = acl_groups
                resp = container.retrieval_service.search(**search_kwargs)
            ms = (time.perf_counter() - t0) * 1000.0
            ranked = [_hit_ids(item) for item in resp["results"]]
            r5, r10, r50 = _recall_at_k(ranked, rel, 5), _recall_at_k(ranked, rel, 10), _recall_at_k(ranked, rel, 50)
            mrr10, ndcg10 = _mrr_at_k(ranked, rel, 10), _ndcg_at_k(ranked, rel, 10)
            latencies.append(ms)
            r5s.append(r5)
            r10s.append(r10)
            r50s.append(r50)
            mrrs.append(mrr10)
            ndcgs.append(ndcg10)
            for tag in row.get("tags", []):
                b = per_tag.setdefault(str(tag), {"recall_at_10": [], "mrr_at_10": []})
                b["recall_at_10"].append(r10)
                b["mrr_at_10"].append(mrr10)
            details.append(
                {
                    "query_id": row["query_id"],
                    "query": row["query"],
                    "tags": row.get("tags", []),
                    "recall_at_5": round(r5, 4),
                    "recall_at_10": round(r10, 4),
                    "mrr_at_10": round(mrr10, 4),
                    "ndcg_at_10": round(ndcg10, 4),
                    "latency_ms": round(ms, 3),
                    "top_hit_id": resp["results"][0]["id"] if resp["results"] else None,
                }
            )
        deg = container.retrieval_service.degradation_status()
        report: dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "dataset": str(dataset_path),
            "mode": mode.value,
            "use_rerank": use_rerank,
            "evaluated_queries": len(rows),
            "total_dataset_queries": len(records),
            "degraded": deg["degraded"],
            "degraded_reasons": deg["degraded_reasons"],
            "metrics": {
                "recall_at_5": round(float(np.mean(r5s)) if r5s else 0.0, 4),
                "recall_at_10": round(float(np.mean(r10s)) if r10s else 0.0, 4),
                "recall_at_50": round(float(np.mean(r50s)) if r50s else 0.0, 4),
                "mrr_at_10": round(float(np.mean(mrrs)) if mrrs else 0.0, 4),
                "ndcg_at_10": round(float(np.mean(ndcgs)) if ndcgs else 0.0, 4),
                **latency_percentiles(latencies),
            },
            "by_tag": {
                tag: {
                    "count": len(v["recall_at_10"]),
                    "recall_at_10": round(float(np.mean(v["recall_at_10"])), 4),
                    "mrr_at_10": round(float(np.mean(v["mrr_at_10"])), 4),
                }
                for tag, v in sorted(per_tag.items())
            },
            "details": details,
        }
        return write_eval_report(
            report,
            artifacts_dir=base_settings.resolve_path(base_settings.app.artifacts_dir),
            prefix="retrieval",
            output_path=output_path,
        )
    finally:
        container.close()
        if ctx is not None:
            ctx.cleanup()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run offline retrieval evaluation.")
    parser.add_argument("--dataset", type=Path, default=Path("eval/datasets/cs_golden_template.jsonl"))
    parser.add_argument("--data-path", type=Path, default=None)
    parser.add_argument("--mode", choices=["semantic", "bm25", "hybrid"], default="hybrid")
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--use-rewrite", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    report = run_retrieval_evaluation(
        args.dataset,
        mode=SearchMode(args.mode),
        use_rerank=not args.no_rerank,
        use_rewrite=args.use_rewrite,
        data_path=args.data_path,
        output_path=args.output,
    )
    print(json.dumps(report["metrics"], ensure_ascii=False, indent=2))
    print(f"Report written to: {report['report_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
