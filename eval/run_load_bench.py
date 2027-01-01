from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from eval.common import write_eval_report
from hybrid_qa_service.api.app import create_app
from hybrid_qa_service.core.config import load_settings
from hybrid_qa_service.runtime import ServiceContainer

_WORKLOAD_QUERIES = [
    "如何重置登录密码？",
    "忘记登录密码了怎么找回",
    "车辆 OTA 如何在线升级？",
    "日常充电 SOC 上限建议设为多少？",
    "订单 7 天无理由退货规则",
    "如何申请开具电子增值税发票？",
    "整车与三电系统质保期限是多少？",
    "BLE 低功耗蓝牙手机钥匙怎么激活？",
]


def _stats(latencies_ms: list[float], elapsed_s: float, errors: int, cache_hits: int) -> dict[str, Any]:
    total = len(latencies_ms) + errors
    arr = np.asarray(latencies_ms, dtype=np.float64) if latencies_ms else np.asarray([0.0], dtype=np.float64)
    return {
        "requests": total,
        "errors": errors,
        "error_rate": round(errors / max(1, total), 4),
        "cache_hit_rate": round(cache_hits / max(1, len(latencies_ms)), 4),
        "qps": round(len(latencies_ms) / max(elapsed_s, 1e-6), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
    }


async def _run_workload(
    client: httpx.AsyncClient,
    *,
    path: str,
    payloads: list[dict[str, Any]],
    concurrency: int,
) -> dict[str, Any]:
    sem = asyncio.Semaphore(max(1, concurrency))
    latencies: list[float] = []
    errors = 0
    cache_hits = 0

    async def _one(body: dict[str, Any]) -> None:
        nonlocal errors, cache_hits
        async with sem:
            t0 = time.perf_counter()
            try:
                resp = await client.post(path, json=body)
                if resp.status_code >= 400:
                    errors += 1
                    return
                data = resp.json()
                if data.get("cache_hit"):
                    cache_hits += 1
                latencies.append((time.perf_counter() - t0) * 1000.0)
            except Exception:
                errors += 1

    started = time.perf_counter()
    await asyncio.gather(*(_one(p) for p in payloads))
    return _stats(latencies, time.perf_counter() - started, errors, cache_hits)


async def _execute_load_bench(
    *,
    requests_per_workload: int,
    concurrency: int,
    base_url: str | None,
    corpus_path: Path | None,
) -> dict[str, Any]:
    search_cold = [
        {"query": _WORKLOAD_QUERIES[i % len(_WORKLOAD_QUERIES)], "top_k": 5, "mode": "hybrid", "use_cache": False}
        for i in range(requests_per_workload)
    ]
    search_warm = [
        {"query": _WORKLOAD_QUERIES[i % 4], "top_k": 5, "mode": "hybrid", "use_cache": True}
        for i in range(requests_per_workload)
    ]
    chat_warm = [
        {
            "session_id": f"bench-{i}",
            "query": _WORKLOAD_QUERIES[i % 4],
            "top_k": 5,
            "mode": "hybrid",
            "use_cache": True,
        }
        for i in range(requests_per_workload)
    ]

    if base_url:
        async with httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=15.0, trust_env=False) as client:
            workloads = {
                "search_cold": await _run_workload(
                    client, path="/v1/search", payloads=search_cold, concurrency=concurrency
                ),
                "search_warm": await _run_workload(
                    client, path="/v1/search", payloads=search_warm, concurrency=concurrency
                ),
                "chat_warm": await _run_workload(client, path="/v1/chat", payloads=chat_warm, concurrency=concurrency),
            }
        return workloads

    with tempfile.TemporaryDirectory(prefix="hybridqa-load-") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        settings = load_settings(app_env="dev")
        settings.app.artifacts_dir = str(tmp_dir)
        settings.app.index_manifest_path = str(tmp_dir / "indexes" / "manifest.json")
        settings.postgres.url = f"sqlite+pysqlite:///{tmp_dir / 'load.db'}"
        settings.training.whitening_path = str(tmp_dir / "models" / "whitening.npz")
        if corpus_path and corpus_path.exists():
            settings.app.data_path = str(corpus_path.resolve())
        container = ServiceContainer(settings, bootstrap_demo=True)
        try:
            app = create_app(container)
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver", trust_env=False) as client:
                workloads = {
                    "search_cold": await _run_workload(
                        client, path="/v1/search", payloads=search_cold, concurrency=concurrency
                    ),
                    "search_warm": await _run_workload(
                        client, path="/v1/search", payloads=search_warm, concurrency=concurrency
                    ),
                    "chat_warm": await _run_workload(
                        client, path="/v1/chat", payloads=chat_warm, concurrency=concurrency
                    ),
                }
            return workloads
        finally:
            container.close()


def run_load_bench(
    *,
    requests_per_workload: int = 80,
    concurrency: int = 8,
    base_url: str | None = None,
    corpus_path: Path | None = Path("data/cs_benchmark_corpus.json"),
    output_path: Path | None = None,
) -> dict[str, Any]:
    workloads = asyncio.run(
        _execute_load_bench(
            requests_per_workload=requests_per_workload,
            concurrency=concurrency,
            base_url=base_url,
            corpus_path=corpus_path,
        )
    )
    settings = load_settings(app_env="dev")
    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "requests_per_workload": requests_per_workload,
        "concurrency": concurrency,
        "target": base_url or "in-process-asgi",
        "workloads": workloads,
    }
    return write_eval_report(
        report,
        artifacts_dir=settings.resolve_path(settings.app.artifacts_dir),
        prefix="load_bench",
        output_path=output_path,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run concurrent load benchmark for /v1/search and /v1/chat.")
    parser.add_argument("--requests", type=int, default=80)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--corpus", type=Path, default=Path("data/cs_benchmark_corpus.json"))
    args = parser.parse_args()
    report = run_load_bench(
        requests_per_workload=args.requests,
        concurrency=args.concurrency,
        base_url=args.base_url,
        corpus_path=args.corpus,
    )
    print(json.dumps(report["workloads"], ensure_ascii=False, indent=2))
    print(f"Report written to: {report['report_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
