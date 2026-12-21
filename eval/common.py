from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def latency_percentiles(latencies_ms: list[float]) -> dict[str, float]:
    return {
        "latency_p50_ms": round(float(np.percentile(latencies_ms, 50)) if latencies_ms else 0.0, 3),
        "latency_p95_ms": round(float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0, 3),
    }


def write_eval_report(
    report: dict[str, Any],
    *,
    artifacts_dir: Path,
    prefix: str,
    output_path: Path | None = None,
) -> dict[str, Any]:
    if output_path is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        output_path = artifacts_dir / "eval" / f"{prefix}_{stamp}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    report["report_path"] = str(output_path)
    return report
