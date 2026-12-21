from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from eval.validate_dataset import validate_jsonl_dataset
from hybrid_qa_service.core.config import load_settings
from hybrid_qa_service.core.models import SearchMode
from hybrid_qa_service.runtime import ServiceContainer


def mine_hard_negatives(
    dataset_path: Path,
    output_path: Path,
    *,
    top_k: int = 50,
    max_negatives: int = 5,
    app_env: str = "dev",
) -> list[dict[str, Any]]:
    """Recall Top-K candidates via HybridIndexRegistry and mine high-scoring non-relevant hard negatives."""
    records, errors = validate_jsonl_dataset(dataset_path)
    if errors:
        raise ValueError(f"Invalid dataset {dataset_path}: {errors}")

    settings = load_settings(app_env=app_env)
    container = ServiceContainer(settings, bootstrap_demo=True)
    try:
        docs_by_group: dict[str, list[str]] = {}
        for doc in container.registry.all_documents():
            group_id = str(doc.source_id or doc.id)
            docs_by_group.setdefault(group_id, []).append(doc.content)

        triplets: list[dict[str, Any]] = []
        for row in records:
            relevant_ids = {str(item) for item in row.get("relevant_doc_ids", [])}
            if not relevant_ids:
                continue
            response = container.retrieval_service.search(
                query=row["query"],
                top_k=top_k,
                mode=SearchMode.HYBRID,
                filters=row.get("expected_filters"),
                use_cache=False,
                use_rerank=False,
                debug=False,
            )
            positives: list[str] = []
            hard_negatives: list[str] = []
            seen_neg: set[str] = set()
            for hit in response["results"]:
                hit_ids = {str(hit["id"]), str((hit.get("metadata") or {}).get("qa_group_id", ""))}
                content = str(hit["content"])
                if hit_ids & relevant_ids:
                    if content not in positives:
                        positives.append(content)
                elif content not in seen_neg and len(hard_negatives) < max_negatives:
                    seen_neg.add(content)
                    hard_negatives.append(content)

            if not positives:
                for rel_id in relevant_ids:
                    positives.extend(docs_by_group.get(rel_id, [])[:1])
            if positives:
                triplets.append(
                    {
                        "query_id": row["query_id"],
                        "query": row["query"],
                        "positive": positives[0],
                        "hard_negatives": hard_negatives,
                    }
                )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            "\n".join(json.dumps(item, ensure_ascii=False) for item in triplets) + ("\n" if triplets else ""),
            encoding="utf-8",
        )
        return triplets
    finally:
        container.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Mine hard negatives using HybridIndexRegistry.")
    parser.add_argument("--dataset", type=Path, default=Path("eval/datasets/cs_golden_template.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/training/hard_negatives.jsonl"))
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--max-negatives", type=int, default=5)
    args = parser.parse_args()

    triplets = mine_hard_negatives(
        args.dataset,
        args.output,
        top_k=args.top_k,
        max_negatives=args.max_negatives,
    )
    print(f"[OK] Mined {len(triplets)} hard-negative triplets -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
