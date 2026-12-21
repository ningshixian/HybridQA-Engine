from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from eval.common import latency_percentiles, write_eval_report
from eval.validate_dataset import validate_jsonl_dataset
from hybrid_qa_service.core.config import load_settings
from hybrid_qa_service.core.models import SearchMode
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


def run_retrieval_evaluation(
    dataset_path: Path,
    *,
    mode: SearchMode = SearchMode.HYBRID,
    use_rerank: bool = True,
    output_path: Path | None = None,
    app_env: str = "dev",
) -> dict[str, Any]:
    records, errors = validate_jsonl_dataset(dataset_path)
    if errors:
        raise ValueError(f"Invalid dataset {dataset_path}: {errors}")
    settings = load_settings(app_env=app_env)
    container = ServiceContainer(settings, bootstrap_demo=True)
    try:
        rows = [r for r in records if r.get("relevant_doc_ids")]
        latencies, r5s, r10s, r50s, mrrs, ndcgs = [], [], [], [], [], []
        per_tag: dict[str, dict[str, list[float]]] = {}
        details: list[dict[str, Any]] = []
        for row in rows:
            rel = {str(d) for d in row["relevant_doc_ids"]}
            t0 = time.perf_counter()
            resp = container.retrieval_service.search(
                query=row["query"],
                top_k=50,
                mode=mode,
                filters=row.get("expected_filters"),
                use_cache=False,
                use_rerank=use_rerank,
            )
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
            artifacts_dir=settings.resolve_path(settings.app.artifacts_dir),
            prefix="retrieval",
            output_path=output_path,
        )
    finally:
        container.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run offline retrieval evaluation.")
    parser.add_argument("--dataset", type=Path, default=Path("eval/datasets/cs_golden_template.jsonl"))
    parser.add_argument("--mode", choices=["semantic", "bm25", "hybrid"], default="hybrid")
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    report = run_retrieval_evaluation(
        args.dataset, mode=SearchMode(args.mode), use_rerank=not args.no_rerank, output_path=args.output
    )
    print(json.dumps(report["metrics"], ensure_ascii=False, indent=2))
    print(f"Report written to: {report['report_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
