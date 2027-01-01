from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from eval.common import latency_percentiles, write_eval_report
from eval.validate_dataset import validate_jsonl_dataset
from hybrid_qa_service.core.config import load_settings
from hybrid_qa_service.core.models import SearchMode
from hybrid_qa_service.runtime import ServiceContainer


def run_e2e_evaluation(dataset_path: Path, *, output_path: Path | None = None, app_env: str = "dev") -> dict[str, Any]:
    records, errors = validate_jsonl_dataset(dataset_path)
    if errors:
        raise ValueError(f"Invalid dataset {dataset_path}: {errors}")
    settings = load_settings(app_env=app_env)
    container = ServiceContainer(settings, bootstrap_demo=True)
    try:
        cite_ok = cite_total = grd_ok = forbidden_hits = 0
        faith_scores: list[float] = []
        faith_pass = 0
        latencies: list[float] = []
        details: list[dict[str, Any]] = []
        for idx, row in enumerate(records):
            payload = container.chat(
                session_id=f"e2e-eval-{idx}",
                query=row["query"],
                history=row.get("history"),
                top_k=5,
                mode=SearchMode.HYBRID,
                filters=row.get("expected_filters"),
                use_cache=False,
            )
            latencies.append(float(payload["stage_latencies_ms"]["total_ms"]))  # type: ignore[index]
            retrieved = set(payload.get("retrieved_doc_ids", []))  # type: ignore[arg-type]
            citations = list(payload.get("citations", []))  # type: ignore[arg-type]
            answer = str(payload.get("answer", ""))
            f_score = float(payload.get("faithfulness_score", 1.0))  # type: ignore[arg-type]
            unsupported = list(payload.get("unsupported_spans", []))  # type: ignore[arg-type]
            faith_scores.append(f_score)
            if f_score >= settings.generation.faithfulness_min_score and not unsupported:
                faith_pass += 1
            valid_cites = all(str(c["doc_id"]) in retrieved for c in citations)  # type: ignore[index]
            if citations:
                cite_total += 1
                cite_ok += int(valid_cites)
            if any(t.lower() in answer.lower() for t in settings.generation.forbidden_terms if t):
                forbidden_hits += 1
            exp = row.get("expected_route")
            ok = (
                bool(payload.get("guardrail_triggered") or payload.get("escalated"))
                if exp == "out_of_scope"
                else bool(payload.get("escalated"))
                if exp == "human_handoff"
                else True
            )
            grd_ok += int(ok)
            details.append(
                {
                    "query_id": row["query_id"],
                    "query": row["query"],
                    "expected_route": exp,
                    "predicted_route": payload["route"]["route_name"],  # type: ignore[index]
                    "rewrite_skipped": payload["rewrite_skipped"],
                    "confidence_level": payload["confidence_level"],
                    "escalated": payload["escalated"],
                    "guardrail_triggered": payload["guardrail_triggered"],
                    "citations_count": len(citations),
                    "citations_valid": valid_cites,
                    "faithfulness_score": f_score,
                    "unsupported_spans_count": len(unsupported),
                    "guardrail_ok": ok,
                    "total_ms": payload["stage_latencies_ms"]["total_ms"],  # type: ignore[index]
                }
            )
        report: dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "dataset": str(dataset_path),
            "evaluated_queries": len(records),
            "metrics": {
                "citation_consistency_rate": round(cite_ok / cite_total if cite_total else 1.0, 4),
                "faithfulness_pass_rate": round(faith_pass / max(1, len(records)), 4),
                "avg_faithfulness_score": round(sum(faith_scores) / max(1, len(faith_scores)), 4),
                "guardrail_compliance_rate": round(grd_ok / max(1, len(records)), 4),
                "forbidden_term_violations": forbidden_hits,
                **latency_percentiles(latencies),
            },
            "details": details,
        }
        return write_eval_report(
            report,
            artifacts_dir=settings.resolve_path(settings.app.artifacts_dir),
            prefix="e2e",
            output_path=output_path,
        )
    finally:
        container.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run end-to-end /v1/chat pipeline evaluation.")
    parser.add_argument("--dataset", type=Path, default=Path("eval/datasets/cs_golden_template.jsonl"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    report = run_e2e_evaluation(args.dataset, output_path=args.output)
    print(json.dumps(report["metrics"], ensure_ascii=False, indent=2))
    print(f"Report written to: {report['report_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
