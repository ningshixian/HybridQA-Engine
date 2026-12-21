from __future__ import annotations

import hashlib
import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import yaml

from hybrid_qa_service.core.interfaces import TextEncoder
from hybrid_qa_service.core.llm import chat_completion
from hybrid_qa_service.core.models import RouteDecision
from hybrid_qa_service.core.text import normalize_query, tokenize_text

logger = logging.getLogger(__name__)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))


class _HashEncoder:
    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            for token in tokenize_text(text):
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                for idx, byte in enumerate(digest[:8]):
                    matrix[row_idx, (byte + idx) % self.dim] += 1.0
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return (matrix / np.where(norms == 0, 1.0, norms)).astype(np.float32)


@dataclass
class RouteDefinition:
    name: str
    utterances: list[str]
    keywords: list[str] = field(default_factory=list)
    description: str = ""


class IndexedCascadeRouter:
    """Two-tier cascade semantic router with Platt/temperature calibration and explicit None rejection."""

    def __init__(
        self,
        routes: list[RouteDefinition],
        *,
        encoder: TextEncoder | None = None,
        guardrail_patterns: list[str] | None = None,
        low_threshold: float = 0.35,
        high_threshold: float = 0.65,
        dense_weight: float = 0.45,
        sparse_weight: float = 0.55,
        calibration_scale: float = 6.0,
        calibration_bias: float = -1.6,
        tier2_classifier: Callable[[str, list[str], dict[str, float]], str | None] | None = None,
        tier2_enabled: bool = False,
        tier2_base_url: str = "",
        tier2_api_key: str = "",
        tier2_model: str = "",
        tier2_timeout_seconds: float = 3.0,
    ) -> None:
        self.routes = routes
        self.encoder: TextEncoder = encoder or _HashEncoder()
        self.guardrail_patterns = [p.lower() for p in (guardrail_patterns or [])]
        self.low_threshold, self.high_threshold = low_threshold, high_threshold
        self.dense_weight, self.sparse_weight = dense_weight, sparse_weight
        self.calibration_scale, self.calibration_bias = calibration_scale, calibration_bias
        self.tier2_classifier = tier2_classifier
        self.tier2_enabled = tier2_enabled
        self.tier2_base_url = tier2_base_url.rstrip("/")
        self.tier2_api_key = tier2_api_key
        self.tier2_model = tier2_model or "gpt-4o-mini"
        self.tier2_timeout_seconds = tier2_timeout_seconds
        self._route_vectors: dict[str, np.ndarray] = {}
        self._route_tokens: dict[str, list[set[str]]] = {}
        self._route_keywords: dict[str, list[str]] = {}
        for route in self.routes:
            if route.utterances:
                vecs = np.asarray(self.encoder.encode_documents(route.utterances), dtype=np.float32)
                norms = np.linalg.norm(vecs, axis=1, keepdims=True)
                self._route_vectors[route.name] = vecs / np.where(norms == 0, 1.0, norms)
                self._route_tokens[route.name] = [set(tokenize_text(u)) for u in route.utterances]
            else:
                self._route_vectors[route.name] = np.zeros((0, 1), dtype=np.float32)
                self._route_tokens[route.name] = []
            self._route_keywords[route.name] = [kw.lower() for kw in route.keywords]

    def _raw_route_scores(self, query: str) -> dict[str, float]:
        norm = normalize_query(query)
        q_tokens = set(tokenize_text(norm))
        q_vec = np.asarray(self.encoder.encode_documents([norm]), dtype=np.float32)
        q_norm = np.linalg.norm(q_vec, axis=1, keepdims=True)
        q_unit = (q_vec / np.where(q_norm == 0, 1.0, q_norm))[0]
        scores: dict[str, float] = {}
        for route in self.routes:
            vecs = self._route_vectors[route.name]
            dense = float(np.max(vecs @ q_unit)) if vecs.size > 0 and vecs.shape[1] == q_unit.shape[0] else 0.0
            overlap = max(
                (len(q_tokens & u) / len(q_tokens | u) for u in self._route_tokens[route.name] if q_tokens and u),
                default=0.0,
            )
            kw_hits = sum(1 for kw in self._route_keywords[route.name] if kw and kw in norm)
            sparse = max(overlap, min(1.0, 0.55 * kw_hits) if kw_hits else 0.0)
            scores[route.name] = round(float(self.dense_weight * max(0.0, dense) + self.sparse_weight * sparse), 6)
        return scores

    def calibrate_score(self, raw_score: float) -> float:
        return round(_sigmoid(self.calibration_scale * raw_score + self.calibration_bias), 6)

    def fit(
        self, queries: list[str], labels: list[str | None], *, epochs: int = 200, lr: float = 0.2
    ) -> dict[str, float]:
        if len(queries) != len(labels) or not queries:
            raise ValueError("queries and labels must be non-empty lists of equal length")
        pairs: list[tuple[float, float]] = []
        for query, expected in zip(queries, labels, strict=True):
            scores = self._raw_route_scores(query)
            if scores:
                best_route, best_score = max(scores.items(), key=lambda item: item[1])
                pairs.append((best_score, 1.0 if expected is not None and best_route == expected else 0.0))
        scale, bias, n = self.calibration_scale, self.calibration_bias, max(1, len(pairs))
        for _ in range(epochs):
            errs = [(_sigmoid(scale * x + bias) - y, x) for x, y in pairs]
            scale -= lr * sum(e * x for e, x in errs) / n
            bias -= lr * sum(e for e, _ in errs) / n
        self.calibration_scale, self.calibration_bias = round(scale, 6), round(bias, 6)
        return {"scale": self.calibration_scale, "bias": self.calibration_bias}

    def save_calibration(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "scale": self.calibration_scale,
            "bias": self.calibration_bias,
            "low_threshold": self.low_threshold,
            "high_threshold": self.high_threshold,
        }
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def load_calibration(self, path: str | Path) -> bool:
        target = Path(path)
        if not target.exists():
            return False
        payload = json.loads(target.read_text(encoding="utf-8"))
        self.calibration_scale = float(payload.get("scale", self.calibration_scale))
        self.calibration_bias = float(payload.get("bias", self.calibration_bias))
        return True

    def _call_tier2(self, query: str, scores: dict[str, float]) -> str | None:
        route_names = [r.name for r in self.routes]
        if self.tier2_classifier is not None:
            return self.tier2_classifier(query, route_names, scores)
        if self.tier2_enabled and self.tier2_base_url and self.tier2_api_key:
            try:
                choice = chat_completion(
                    base_url=self.tier2_base_url,
                    api_key=self.tier2_api_key,
                    model=self.tier2_model,
                    timeout_seconds=self.tier2_timeout_seconds,
                    messages=[
                        {
                            "role": "system",
                            "content": f"Classify into {route_names + ['None']}. Return route name only.",
                        },
                        {"role": "user", "content": query},
                    ],
                )
                return choice if choice in route_names else None
            except Exception as exc:
                logger.warning("Tier 2 router call failed: %s", exc)
        ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        return ordered[0][0] if len(ordered) >= 2 and (ordered[0][1] - ordered[1][1]) >= 0.05 else None

    def route(self, query: str, history: list[dict[str, str]] | None = None) -> RouteDecision:
        norm = normalize_query(query)
        for pattern in self.guardrail_patterns:
            if pattern and pattern in norm:
                return RouteDecision(
                    "out_of_scope", 1.0, 0.99, "guardrail", f"guardrail_pattern:{pattern}", {"out_of_scope": 1.0}
                )

        effective = query
        if history and len(norm) <= 12:
            prev_users = [t["content"] for t in history if t.get("role") == "user" and t.get("content")]
            if prev_users:
                effective = f"{prev_users[-1]} {query}"

        scores = self._raw_route_scores(effective)
        if not scores:
            return RouteDecision(None, 0.0, 0.0, "none", "no_routes_configured", {})
        best_route, best_score = max(scores.items(), key=lambda item: item[1])
        calibrated = self.calibrate_score(best_score)
        if calibrated >= self.high_threshold:
            return RouteDecision(best_route, best_score, calibrated, "tier1_semantic", None, scores)
        if calibrated < self.low_threshold:
            return RouteDecision(None, best_score, calibrated, "none", "below_low_threshold", scores)
        tier2 = self._call_tier2(effective, scores)
        return RouteDecision(
            tier2, best_score, calibrated, "tier2_grayzone", None if tier2 else "tier2_rejected", scores
        )

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        *,
        encoder: TextEncoder | None = None,
        calibration_path: str | Path | None = None,
        **kwargs: object,
    ) -> IndexedCascadeRouter:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        routes = [
            RouteDefinition(
                name=str(item["name"]),
                utterances=[str(u) for u in item.get("utterances", [])],
                keywords=[str(k) for k in item.get("keywords", [])],
                description=str(item.get("description", "")),
            )
            for item in raw.get("routes", [])
        ]
        calib = raw.get("calibration") or {}
        router = cls(
            routes=routes,
            encoder=encoder,
            guardrail_patterns=[str(p) for p in raw.get("guardrail_patterns", [])],
            calibration_scale=float(calib.get("scale", 6.0)),
            calibration_bias=float(calib.get("bias", -1.6)),
            **kwargs,  # type: ignore[arg-type]
        )
        if calibration_path is not None:
            router.load_calibration(calibration_path)
        return router
