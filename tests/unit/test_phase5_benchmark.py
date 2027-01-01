from __future__ import annotations

from pathlib import Path

from eval.run_ablation import format_ablation_markdown, run_ablation
from eval.run_load_bench import run_load_bench
from eval.validate_dataset import validate_jsonl_dataset

ROOT = Path(__file__).resolve().parents[2]


def test_benchmark_200_dataset_is_valid_and_stratified() -> None:
    dataset_path = ROOT / "eval" / "datasets" / "cs_benchmark_200.jsonl"
    records, errors = validate_jsonl_dataset(dataset_path)
    assert not errors
    assert len(records) == 200
    all_tags = {tag for row in records for tag in row["tags"]}
    for required_bucket in (
        "single_turn",
        "multi_turn_coref",
        "glossary_acronym",
        "filter_and_temporal",
        "guardrail_oos_handoff",
        "hard_negative_paraphrase",
    ):
        assert required_bucket in all_tags


def test_ablation_and_load_bench_outputs(tmp_path: Path) -> None:
    corpus_path = ROOT / "data" / "cs_benchmark_corpus.json"
    dataset_path = ROOT / "eval" / "datasets" / "cs_benchmark_200.jsonl"
    ablation = run_ablation(
        corpus_path=corpus_path,
        dataset_path=dataset_path,
        output_dir=tmp_path,
    )
    assert len(ablation["configs"]) == 6
    assert Path(ablation["markdown_path"]).exists()
    md = format_ablation_markdown(ablation)
    assert "hybrid_rrf_rerank_rewrite" in md

    load_report = run_load_bench(
        requests_per_workload=12,
        concurrency=3,
        corpus_path=corpus_path,
        output_path=tmp_path / "load.json",
    )
    assert set(load_report["workloads"].keys()) == {"search_cold", "search_warm", "chat_warm"}
    for metrics in load_report["workloads"].values():
        assert metrics["error_rate"] == 0.0
        assert metrics["qps"] > 0
