from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class RebuildRequest(BaseModel):
    items: list[dict[str, Any]] | None = None


class RebuildResponse(BaseModel):
    status: str = Field(default="ok")
    index_version: str
    document_count: int


class IndexStatusData(BaseModel):
    index_version: str
    shadow_version: str | None = None
    available_versions: list[str] = Field(default_factory=list)
    document_count: int
    manifest_path: str


class IndexStatusResponse(BaseModel):
    status: str = Field(default="ok")
    data: IndexStatusData


class SwitchIndexRequest(BaseModel):
    target_version: str
    shadow_version: str | None = None


class SwitchIndexResponse(BaseModel):
    status: str = Field(default="ok")
    data: IndexStatusData
