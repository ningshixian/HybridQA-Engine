from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def finetune_embedding(
    triplets_path: Path,
    output_dir: Path,
    *,
    base_model: str = "BAAI/bge-m3",
    matryoshka_dims: tuple[int, ...] = (1024, 512, 256),
    epochs: int = 3,
    batch_size: int = 16,
    learning_rate: float = 2e-5,
    dry_run: bool = False,
) -> dict[str, Any]:
    records = [json.loads(line) for line in triplets_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    summary: dict[str, Any] = {
        "base_model": base_model,
        "output_dir": str(output_dir),
        "num_triplets": len(records),
        "matryoshka_dims": list(matryoshka_dims),
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "dry_run": dry_run,
    }
    if not dry_run:
        from sentence_transformers import InputExample, SentenceTransformer, losses
        from torch.utils.data import DataLoader

        examples = [
            InputExample(texts=[str(r["query"]), str(r["positive"]), str(r["hard_negatives"][0])])
            if r.get("hard_negatives")
            else InputExample(texts=[str(r["query"]), str(r["positive"])])
            for r in records
        ]
        model = SentenceTransformer(base_model)
        loss = losses.MatryoshkaLoss(
            model, losses.MultipleNegativesRankingLoss(model), matryoshka_dims=list(matryoshka_dims)
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        model.fit(
            train_objectives=[(DataLoader(examples, shuffle=True, batch_size=batch_size), loss)],
            epochs=epochs,
            optimizer_params={"lr": learning_rate},
            output_path=str(output_dir),
            show_progress_bar=False,
        )
        model.save(str(output_dir))
    return summary


def main() -> int:
    p = argparse.ArgumentParser(description="Fine-tune domain embedding model with MRL.")
    p.add_argument("--triplets", type=Path, default=Path("artifacts/training/hard_negatives.jsonl"))
    p.add_argument("--output-dir", type=Path, default=Path("artifacts/models/domain-embedding"))
    p.add_argument("--base-model", default="BAAI/bge-m3")
    p.add_argument("--dims", type=int, nargs="+", default=[1024, 512, 256])
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    print(
        json.dumps(
            finetune_embedding(
                a.triplets,
                a.output_dir,
                base_model=a.base_model,
                matryoshka_dims=tuple(a.dims),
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
