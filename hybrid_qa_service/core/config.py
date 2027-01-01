from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

_LIST_ENV_KEYS = {"bootstrap_servers", "cors_origins"}
_SQLITE_PREFIXES = ("sqlite+pysqlite:///", "sqlite:///")


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _parse_env_overrides(prefix: str = "HYBRID_QA_") -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, raw_value in os.environ.items():
        if not key.startswith(prefix):
            continue
        path = key[len(prefix) :].lower().split("__")
        cursor = result
        for segment in path[:-1]:
            cursor = cursor.setdefault(segment, {})
        value: Any = raw_value
        if raw_value.lower() in {"true", "false"}:
            value = raw_value.lower() == "true"
        elif path[-1] in _LIST_ENV_KEYS:
            value = [item.strip() for item in raw_value.split(",") if item.strip()]
        cursor[path[-1]] = value
    return result


class AppSection(BaseModel):
    name: str
    version: str
    environment: str
    data_path: str
    artifacts_dir: str
    index_manifest_path: str


class ApiSection(BaseModel):
    host: str
    port: int
    cors_origins: list[str]


class MySQLSection(BaseModel):
    url: str
    source_table: str
    batch_size: int = 100


class PostgresSection(BaseModel):
    url: str


class KafkaSection(BaseModel):
    backend: Literal["auto", "memory", "kafka"] = "auto"
    bootstrap_servers: list[str]
    raw_topic: str
    normalized_topic: str
    group_id: str


class RedisSection(BaseModel):
    url: str
    ttl_seconds: int = 300


class PathwaySection(BaseModel):
    enabled: bool = False


class RetrievalSection(BaseModel):
    default_mode: str = "hybrid"
    default_top_k: int = 5
    dense_candidates: int = 50
    bm25_candidates: int = 50
    fused_candidates: int = 40
    rerank_candidates: int = 20
    fusion_strategy: Literal["rrf", "relative_score", "weighted_sum"] = "rrf"
    rrf_k: int = 60
    fusion_weights: dict[str, float]
    final_score_weights: dict[str, float]
    bm25_rebuild_interval_seconds: int = 30
    bm25_rebuild_event_threshold: int = 200
    dense_index_type: Literal["flat_ip", "sq8", "pq"] = "flat_ip"
    quantized_oversample_factor: int = 3
    shadow_version: str | None = None
    shadow_traffic_ratio: float = 0.0
    time_decay_enabled: bool = False
    time_decay_half_life_days: float = 180.0
    time_decay_weight: float = 0.08
    enforce_acl: bool = True


class RerankSection(BaseModel):
    cross_encoder_model: str
    backend: Literal["local", "infinity", "tei"] = "local"
    remote_base_url: str = ""
    remote_api_key: str = ""
    remote_timeout_seconds: float = 5.0
    allow_hash_fallback: bool = True
    local_files_only: bool = True
    enable_llm: bool = False
    llm_provider: str = ""
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    llm_timeout_seconds: float = 5.0


class ETLSection(BaseModel):
    full_sync_cron: str
    incremental_poll_seconds: int = 30
    checkpoint_key: str


class TrainingSection(BaseModel):
    encoder_model_name: str
    backend: Literal["local", "infinity", "tei"] = "local"
    remote_base_url: str = ""
    remote_api_key: str = ""
    remote_timeout_seconds: float = 5.0
    allow_hash_fallback: bool = True
    local_files_only: bool = True
    use_whitening: bool = False
    embedding_dim: int | None = None
    whitening_dim: int = 128
    normalize_vectors: bool = True
    whitening_path: str


class RulesSection(BaseModel):
    source_priority: dict[str, int] = Field(default_factory=dict)
    default_language: str = "zh"
    default_tenant: str = "default"


class RoutingSection(BaseModel):
    enabled: bool = True
    routes_config_path: str = "./configs/routes.yaml"
    calibration_path: str = "./artifacts/models/router_calibration.json"
    low_threshold: float = 0.35
    high_threshold: float = 0.65
    dense_weight: float = 0.45
    sparse_weight: float = 0.55
    tier2_enabled: bool = False
    tier2_base_url: str = ""
    tier2_api_key: str = ""
    tier2_model: str = ""
    tier2_timeout_seconds: float = 3.0


class ConversationSection(BaseModel):
    max_turns: int = 6
    ttl_seconds: int = 1800
    local_cache_size: int = 256
    redact_pii: bool = True


class RewritingSection(BaseModel):
    enabled: bool = True
    glossary_path: str = "./configs/glossary.yaml"
    enable_self_query: bool = True
    enable_sub_queries: bool = True
    llm_enabled: bool = False
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    llm_timeout_seconds: float = 3.0
    max_output_tokens: int = 64


class GenerationSection(BaseModel):
    min_confidence_score: float = 0.20
    high_confidence_score: float = 0.55
    llm_enabled: bool = False
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    llm_timeout_seconds: float = 8.0
    forbidden_terms: list[str] = Field(default_factory=list)
    faithfulness_enabled: bool = True
    faithfulness_backend: Literal["heuristic_nli", "lettucedetect", "llm_judge"] = "heuristic_nli"
    faithfulness_min_score: float = 0.60
    enforce_faithfulness: bool = True
    lettucedetect_model: str = "KRLabsOrg/lettucedect-base-modernbert-en-v1"
    allow_verifier_fallback: bool = True


class SemanticCacheSection(BaseModel):
    enabled: bool = True
    similarity_threshold: float = 0.94
    max_entries: int = 512
    ttl_seconds: int = 300
    require_numeric_parity: bool = True


class ObservabilitySection(BaseModel):
    tracing_enabled: bool = True
    otel_enabled: bool = False
    otlp_endpoint: str = ""
    service_name: str = "hybrid-qa-engine"
    in_memory_max_traces: int = 200


class Settings(BaseModel):
    app: AppSection
    api: ApiSection
    mysql: MySQLSection
    postgres: PostgresSection
    kafka: KafkaSection
    redis: RedisSection
    pathway: PathwaySection
    retrieval: RetrievalSection
    rerank: RerankSection
    etl: ETLSection
    training: TrainingSection
    rules: RulesSection
    routing: RoutingSection = Field(default_factory=RoutingSection)
    conversation: ConversationSection = Field(default_factory=ConversationSection)
    rewriting: RewritingSection = Field(default_factory=RewritingSection)
    generation: GenerationSection = Field(default_factory=GenerationSection)
    semantic_cache: SemanticCacheSection = Field(default_factory=SemanticCacheSection)
    observability: ObservabilitySection = Field(default_factory=ObservabilitySection)

    @property
    def root_dir(self) -> Path:
        return Path(__file__).resolve().parents[2]

    def resolve_path(self, value: str | Path) -> Path:
        path = Path(value)
        if path.is_absolute():
            return path
        return (self.root_dir / path).resolve()

    def resolve_database_url(self, url: str) -> str:
        """Resolve relative SQLite paths against root_dir so behavior does not depend on CWD."""
        for prefix in _SQLITE_PREFIXES:
            if url.startswith(prefix):
                raw_path = url[len(prefix) :]
                if raw_path == ":memory:" or raw_path.startswith("/"):
                    return url
                resolved = self.resolve_path(raw_path)
                return f"{prefix}{resolved}"
        return url

    @property
    def resolved_postgres_url(self) -> str:
        return self.resolve_database_url(self.postgres.url)


def load_settings(config_dir: Path | None = None, app_env: str | None = None) -> Settings:
    default_dir = Path(__file__).resolve().parents[2] / "configs"
    resolved_dir = config_dir or Path(os.getenv("HYBRID_QA_CONFIG_DIR", default_dir))
    resolved_env = app_env or os.getenv("APP_ENV", "dev")
    merged = _deep_merge(_load_yaml(resolved_dir / "base.yaml"), _load_yaml(resolved_dir / f"{resolved_env}.yaml"))
    merged = _deep_merge(merged, _parse_env_overrides())
    return Settings.model_validate(merged)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()


def reset_settings_cache() -> None:
    get_settings.cache_clear()
