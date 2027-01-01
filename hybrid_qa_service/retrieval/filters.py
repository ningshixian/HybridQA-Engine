from __future__ import annotations

from datetime import datetime
from typing import Any

from hybrid_qa_service.core.models import Document, SearchHit, ensure_utc, utc_now


def _parse_date(value: Any) -> datetime | None:
    if value in {None, ""}:
        return None
    if isinstance(value, (int, float)):
        return None
    try:
        return ensure_utc(value)
    except ValueError:
        return None


def _field_value(document: Document, field: str) -> Any:
    if "." not in field:
        if hasattr(document, field):
            return getattr(document, field)
        return document.metadata.get(field)
    root, *rest = field.split(".")
    value: Any = document.metadata if root == "meta" else getattr(document, root, None)
    for part in rest:
        if isinstance(value, dict):
            value = value.get(part)
        else:
            return None
    return value


def _compare_ordered(left_raw: Any, operator: str, right_raw: Any) -> bool:
    if left_raw is None or right_raw is None:
        return False
    left_dt = _parse_date(left_raw)
    right_dt = _parse_date(right_raw)
    if left_dt is not None and right_dt is not None:
        left, right = left_dt, right_dt
    elif left_dt is not None or right_dt is not None:
        return False
    else:
        left, right = left_raw, right_raw
    try:
        if operator == ">":
            return bool(left > right)
        if operator == ">=":
            return bool(left >= right)
        if operator == "<":
            return bool(left < right)
        return bool(left <= right)
    except TypeError:
        return False


def _compare(document_value: Any, operator: str, filter_value: Any) -> bool:
    if operator == "==":
        return bool(document_value == filter_value)
    if operator == "!=":
        return bool(document_value != filter_value)
    if operator == "in":
        return document_value in filter_value if isinstance(filter_value, list) else False
    if operator == "not in":
        return document_value not in filter_value if isinstance(filter_value, list) else True
    if operator in {">", ">=", "<", "<="}:
        return _compare_ordered(document_value, operator, filter_value)
    raise ValueError(f"Unsupported operator: {operator}")


def matches_filter(hit: SearchHit, filters: dict[str, Any]) -> bool:
    if "field" in filters:
        value = _field_value(hit.document, filters["field"])
        return _compare(value, filters["operator"], filters["value"])
    operator = str(filters.get("operator", "AND")).upper()
    conditions = filters.get("conditions", [])
    if operator == "AND":
        return all(matches_filter(hit, condition) for condition in conditions)
    if operator == "OR":
        return any(matches_filter(hit, condition) for condition in conditions)
    if operator == "NOT":
        return not all(matches_filter(hit, condition) for condition in conditions)
    raise ValueError(f"Unsupported logical operator: {operator}")


def pre_filter(hits: list[SearchHit], filters: dict[str, Any] | None) -> list[SearchHit]:
    if not filters:
        return hits
    return [hit for hit in hits if matches_filter(hit, filters)]


def validity_filter(hits: list[SearchHit]) -> list[SearchHit]:
    now = utc_now()
    valid_hits: list[SearchHit] = []
    for hit in hits:
        if not hit.document.is_active:
            continue
        if hit.document.metadata.get("status", 1) != 1:
            continue
        valid_from = _parse_date(hit.document.metadata.get("valid_from"))
        valid_to = _parse_date(hit.document.metadata.get("valid_to"))
        if valid_from and valid_from > now:
            continue
        if valid_to and valid_to < now:
            continue
        valid_hits.append(hit)
    return valid_hits


def acl_filter(hits: list[SearchHit], acl_groups: list[str] | None) -> list[SearchHit]:
    """Fail-closed pre-filter enforcing document-level ACL groups before rerank or LLM context."""
    allowed = set(acl_groups or ())
    output: list[SearchHit] = []
    for hit in hits:
        doc_groups_raw = hit.document.metadata.get("acl_groups")
        if not doc_groups_raw:
            output.append(hit)
            continue
        doc_groups = (
            [str(g) for g in doc_groups_raw]
            if isinstance(doc_groups_raw, (list, tuple, set))
            else [str(doc_groups_raw)]
        )
        if "public" in doc_groups or (allowed and (set(doc_groups) & allowed)):
            output.append(hit)
    return output


def priority_rule_filter(hits: list[SearchHit], source_priority: dict[str, int]) -> list[SearchHit]:
    """Apply scale-invariant priority nudge so business priority breaks ties without drowning RRF scores."""
    if not hits:
        return []
    score_scale = max((abs(hit.fused_score) for hit in hits), default=0.0)
    if score_scale <= 0.0:
        score_scale = 1.0
    boosted: list[SearchHit] = []
    for hit in hits:
        priority = int(hit.document.metadata.get("priority", 0))
        source_boost = int(source_priority.get(hit.document.source, 0))
        raw_factor = (priority + source_boost) / 1000.0
        boosted.append(hit.copy_with(fused_score=hit.fused_score + score_scale * 0.10 * raw_factor))
    return sorted(boosted, key=lambda item: item.fused_score, reverse=True)


def time_decay_filter(
    hits: list[SearchHit],
    *,
    half_life_days: float = 180.0,
    weight: float = 0.08,
    now: datetime | None = None,
) -> list[SearchHit]:
    """Apply scale-invariant exponential recency boost favoring newer policy documents."""
    if not hits or weight <= 0.0:
        return hits
    ref_now = ensure_utc(now) if now is not None else utc_now()
    assert ref_now is not None
    score_scale = max((abs(hit.fused_score) for hit in hits), default=0.0)
    if score_scale <= 0.0:
        score_scale = 1.0
    half_life = max(half_life_days, 1.0)
    boosted: list[SearchHit] = []
    for hit in hits:
        age_days = max(0.0, (ref_now - hit.document.updated_at).total_seconds() / 86400.0)
        decay = 0.5 ** (age_days / half_life)
        reasons = list(hit.reasons)
        if "time_decay" not in reasons:
            reasons.append("time_decay")
        boosted.append(hit.copy_with(fused_score=hit.fused_score + score_scale * weight * decay, reasons=reasons))
    return sorted(boosted, key=lambda item: item.fused_score, reverse=True)
