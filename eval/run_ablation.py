from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from eval.common import write_eval_report
from eval.run_retrieval_eval import run_retrieval_evaluation
from hybrid_qa_service.core.config import load_settings
from hybrid_qa_service.core.models import Document, SearchMode

ABLATION_CONFIGS: tuple[dict[str, Any], ...] = (
    {"name": "bm25_only", "mode": SearchMode.BM25, "use_rerank": False, "use_rewrite": False, "time_decay": False},
    {"name": "dense_only", "mode": SearchMode.SEMANTIC, "use_rerank": False, "use_rewrite": False, "time_decay": False},
    {"name": "hybrid_rrf", "mode": SearchMode.HYBRID, "use_rerank": False, "use_rewrite": False, "time_decay": False},
    {
        "name": "hybrid_rrf_rerank",
        "mode": SearchMode.HYBRID,
        "use_rerank": True,
        "use_rewrite": False,
        "time_decay": False,
    },
    {
        "name": "hybrid_rrf_rerank_rewrite",
        "mode": SearchMode.HYBRID,
        "use_rerank": True,
        "use_rewrite": True,
        "time_decay": False,
    },
    {
        "name": "hybrid_full_with_decay",
        "mode": SearchMode.HYBRID,
        "use_rerank": True,
        "use_rewrite": True,
        "time_decay": True,
    },
)


def _generate_noise_docs(count: int) -> list[Document]:
    if count <= 0:
        return []
    docs: list[Document] = []
    topics = ["archive.general", "archive.notice", "archive.faq", "archive.manual"]
    for i in range(count):
        topic = topics[i % len(topics)]
        docs.append(
            Document(
                id=f"noise-{i:05d}",
                content=f"归档历史通知条目编号 {i}：园区活动与常规办公日程公告说明。",
                answer=f"此为系统扩容压测归档文档 {i}，无特定客服政策变更。",
                topic=topic,
                source="mysql_knowledge",
                metadata={"acl_groups": ["public"], "priority": 10},
            )
        )
    return docs


def format_ablation_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# HybridQA-Engine Ablation Report ({report['timestamp_utc']})",
        "",
        f"- Corpus: `{report['corpus']}` (extra noise docs: `{report['extra_noise_docs']}`)",
        f"- Dataset: `{report['dataset']}`",
        f"- Degraded (fallback encoder/reranker): `{report['degraded']}`",
        "",
        "| Config | Recall@5 | Recall@10 | MRR@10 | NDCG@10 | P50 (ms) | P95 (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report["configs"]:
        m = row["metrics"]
        lines.append(
            f"| `{row['name']}` | {m['recall_at_5']:.4f} | {m['recall_at_10']:.4f} | "
            f"{m['mrr_at_10']:.4f} | {m['ndcg_at_10']:.4f} | {m['latency_p50_ms']:.3f} | {m['latency_p95_ms']:.3f} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_ablation(
    *,
    corpus_path: Path,
    dataset_path: Path,
    extra_noise_docs: int = 0,
    output_dir: Path | None = None,
    app_env: str = "dev",
) -> dict[str, Any]:
    settings = load_settings(app_env=app_env)
    noise_docs = _generate_noise_docs(extra_noise_docs)
    results: list[dict[str, Any]] = []
    any_degraded = False

    for cfg in ABLATION_CONFIGS:
        eval_report = run_retrieval_evaluation(
            dataset_path,
            mode=cfg["mode"],
            use_rerank=bool(cfg["use_rerank"]),
            use_rewrite=bool(cfg["use_rewrite"]),
            data_path=corpus_path,
            extra_documents=noise_docs,
            time_decay_enabled=bool(cfg["time_decay"]),
            output_path=None,
            app_env=app_env,
        )
        any_degraded = any_degraded or bool(eval_report["degraded"])
        results.append(
            {
                "name": cfg["name"],
                "mode": cfg["mode"].value,
                "use_rerank": cfg["use_rerank"],
                "use_rewrite": cfg["use_rewrite"],
                "time_decay": cfg["time_decay"],
                "degraded": eval_report["degraded"],
                "metrics": eval_report["metrics"],
                "by_tag": eval_report["by_tag"],
            }
        )

    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "corpus": str(corpus_path),
        "dataset": str(dataset_path),
        "extra_noise_docs": extra_noise_docs,
        "degraded": any_degraded,
        "configs": results,
    }
    target_dir = output_dir or settings.resolve_path(settings.app.artifacts_dir) / "eval"
    target_dir.mkdir(parents=True, exist_ok=True)
    saved = write_eval_report(
        report,
        artifacts_dir=settings.resolve_path(settings.app.artifacts_dir),
        prefix="ablation",
        output_path=target_dir / "ablation_latest.json",
    )
    md_path = target_dir / "ablation_latest.md"
    md_text = format_ablation_markdown(saved)
    md_path.write_text(md_text, encoding="utf-8")
    saved["markdown_path"] = str(md_path)
    saved["markdown"] = md_text
    return saved


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 6-way retrieval ablation benchmark.")
    parser.add_argument("--corpus", type=Path, default=Path("data/cs_benchmark_corpus.json"))
    parser.add_argument("--dataset", type=Path, default=Path("eval/datasets/cs_benchmark_200.jsonl"))
    parser.add_argument("--extra-noise-docs", type=int, default=0)
    args = parser.parse_args()
    report = run_ablation(
        corpus_path=args.corpus,
        dataset_path=args.dataset,
        extra_noise_docs=args.extra_noise_docs,
    )
    print(report["markdown"])
    print(f"JSON: {report['report_path']}")
    print(f"MD:   {report['markdown_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
