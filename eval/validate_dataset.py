from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

REQUIRED_FIELDS = {
    "query_id",
    "history",
    "query",
    "expected_route",
    "relevant_doc_ids",
    "expected_filters",
    "tags",
}
VALID_ROUTES = {"faq_rag", "chitchat", "structured_lookup", "human_handoff", "out_of_scope", None}


def validate_jsonl_dataset(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Validate a golden evaluation JSONL file and return (records, errors)."""
    records: list[dict[str, Any]] = []
    errors: list[str] = []
    seen_ids: set[str] = set()

    if not path.exists():
        return [], [f"Dataset file not found: {path}"]

    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"Line {line_no}: invalid JSON ({exc})")
            continue
        if not isinstance(row, dict):
            errors.append(f"Line {line_no}: expected JSON object")
            continue
        missing = REQUIRED_FIELDS - set(row.keys())
        if missing:
            errors.append(f"Line {line_no}: missing fields {sorted(missing)}")
            continue
        qid = str(row["query_id"])
        if qid in seen_ids:
            errors.append(f"Line {line_no}: duplicate query_id {qid!r}")
        seen_ids.add(qid)
        if not isinstance(row["history"], list):
            errors.append(f"Line {line_no}: history must be a list")
        if not isinstance(row["query"], str) or not row["query"].strip():
            errors.append(f"Line {line_no}: query must be a non-empty string")
        if row["expected_route"] not in VALID_ROUTES:
            errors.append(f"Line {line_no}: invalid expected_route {row['expected_route']!r}")
        if not isinstance(row["relevant_doc_ids"], list):
            errors.append(f"Line {line_no}: relevant_doc_ids must be a list")
        if row["expected_filters"] is not None and not isinstance(row["expected_filters"], dict):
            errors.append(f"Line {line_no}: expected_filters must be dict or null")
        if not isinstance(row["tags"], list):
            errors.append(f"Line {line_no}: tags must be a list")
        records.append(row)

    return records, errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate customer service golden JSONL dataset.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("eval/datasets/cs_golden_template.jsonl"),
        help="Path to JSONL evaluation dataset.",
    )
    args = parser.parse_args()
    records, errors = validate_jsonl_dataset(args.dataset)
    if errors:
        for err in errors:
            print(f"[ERROR] {err}")
        return 1
    print(f"[OK] Validated {len(records)} records in {args.dataset}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
