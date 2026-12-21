from __future__ import annotations

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = Field(default="ok")
    service: str
    version: str
    index_version: str
    degraded: bool = False
    degraded_reasons: list[str] = Field(default_factory=list)
