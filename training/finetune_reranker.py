from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_reranker_pairs(triplets_path: Path) -> list[tuple[str, str, float]]:
    pairs: list[tuple[str, str, float]] = []
    for line in triplets_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row: dict[str, Any] = json.loads(line)
        q = str(row["query"])
        pairs.append((q, str(row["positive"]), 1.0))
        pairs.extend((q, str(neg), 0.0) for neg in row.get("hard_negatives", []))
    return pairs


def finetune_reranker(
    triplets_path: Path,
    output_dir: Path,
    *,
    base_model: str = "BAAI/bge-reranker-v2-m3",
    epochs: int = 2,
    batch_size: int = 8,
    learning_rate: float = 2e-5,
    dry_run: bool = False,
) -> dict[str, Any]:
    pairs = load_reranker_pairs(triplets_path)
    summary: dict[str, Any] = {
        "base_model": base_model,
        "output_dir": str(output_dir),
        "num_pairs": len(pairs),
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "dry_run": dry_run,
    }
    if not dry_run:
        from sentence_transformers import CrossEncoder, InputExample
        from torch.utils.data import DataLoader

        loader = DataLoader(
            [InputExample(texts=[q, d], label=lbl) for q, d, lbl in pairs], shuffle=True, batch_size=batch_size
        )
        model = CrossEncoder(base_model, num_labels=1)
        output_dir.mkdir(parents=True, exist_ok=True)
        model.fit(
            train_dataloader=loader,
            epochs=epochs,
            optimizer_params={"lr": learning_rate},
            output_path=str(output_dir),
            show_progress_bar=False,
        )
        model.save(str(output_dir))
    return summary


def main() -> int:
    p = argparse.ArgumentParser(description="Fine-tune CrossEncoder reranker.")
    p.add_argument("--triplets", type=Path, default=Path("artifacts/training/hard_negatives.jsonl"))
    p.add_argument("--output-dir", type=Path, default=Path("artifacts/models/domain-reranker"))
    p.add_argument("--base-model", default="BAAI/bge-reranker-v2-m3")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    print(
        json.dumps(
            finetune_reranker(
                a.triplets,
                a.output_dir,
                base_model=a.base_model,
                epochs=a.epochs,
                batch_size=a.batch_size,
                learning_rate=a.lr,
                dry_run=a.dry_run,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
