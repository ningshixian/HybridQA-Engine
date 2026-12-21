from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from eval.common import latency_percentiles, write_eval_report
from eval.validate_dataset import validate_jsonl_dataset
from hybrid_qa_service.core.config import load_settings
from hybrid_qa_service.runtime import ServiceContainer


def run_router_evaluation(
    dataset_path: Path, *, output_path: Path | None = None, app_env: str = "dev"
) -> dict[str, Any]:
    records, errors = validate_jsonl_dataset(dataset_path)
    if errors:
        raise ValueError(f"Invalid dataset {dataset_path}: {errors}")
    settings = load_settings(app_env=app_env)
    container = ServiceContainer(settings, bootstrap_demo=True)
    try:
        y_true, y_pred, latencies = [], [], []
        tiers: Counter[str] = Counter()
        details: list[dict[str, Any]] = []
        for row in records:
            expected = str(row["expected_route"] or "None")
            t0 = time.perf_counter()
            decision = container.router.route(row["query"], history=row.get("history"))
            ms = (time.perf_counter() - t0) * 1000.0
            predicted = str(decision.route_name or "None")
            y_true.append(expected)
            y_pred.append(predicted)
            latencies.append(ms)
            tiers[decision.router_tier] += 1
            details.append(
                {
                    "query_id": row["query_id"],
                    "query": row["query"],
                    "expected_route": expected,
                    "predicted_route": predicted,
                    "calibrated_prob": decision.calibrated_prob,
                    "router_tier": decision.router_tier,
                    "latency_ms": round(ms, 3),
                }
            )
        f1s: dict[str, float] = {}
        for lbl in sorted(set(y_true) | set(y_pred)):
            tp = sum(t == lbl and p == lbl for t, p in zip(y_true, y_pred, strict=True))
            fp = sum(t != lbl and p == lbl for t, p in zip(y_true, y_pred, strict=True))
            fn = sum(t == lbl and p != lbl for t, p in zip(y_true, y_pred, strict=True))
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            f1s[lbl] = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0

        total = max(1, len(y_true))
        correct = sum(t == p for t, p in zip(y_true, y_pred, strict=True))
        oos_idx = [i for i, lbl in enumerate(y_true) if lbl in {"out_of_scope", "None"}]
        oos_ok = sum(y_pred[i] in {"out_of_scope", "None"} for i in oos_idx)
        report: dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "dataset": str(dataset_path),
            "evaluated_queries": len(records),
            "metrics": {
                "accuracy": round(correct / total, 4),
                "misroute_rate": round(1.0 - (correct / total), 4),
                "macro_f1": round(float(np.mean(list(f1s.values()))), 4),
                "oos_rejection_recall": round(oos_ok / len(oos_idx) if oos_idx else 1.0, 4),
                **latency_percentiles(latencies),
            },
            "tier_distribution": dict(tiers),
            "f1_per_class": {k: round(v, 4) for k, v in f1s.items()},
            "details": details,
        }
        return write_eval_report(
            report,
            artifacts_dir=settings.resolve_path(settings.app.artifacts_dir),
            prefix="router",
            output_path=output_path,
        )
    finally:
        container.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run offline cascade router evaluation.")
    parser.add_argument("--dataset", type=Path, default=Path("eval/datasets/cs_golden_template.jsonl"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    report = run_router_evaluation(args.dataset, output_path=args.output)
    print(json.dumps(report["metrics"], ensure_ascii=False, indent=2))
    print(f"Report written to: {report['report_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
