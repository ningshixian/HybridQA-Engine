from __future__ import annotations

import json
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException

from hybrid_qa_service.api.dependencies import get_app_container
from hybrid_qa_service.api.schemas import (
    IndexStatusData,
    IndexStatusResponse,
    RebuildRequest,
    RebuildResponse,
    SwitchIndexRequest,
    SwitchIndexResponse,
)
from hybrid_qa_service.runtime import ServiceContainer

router = APIRouter(prefix="/v1/admin", tags=["admin"])


@router.post("/rebuild", response_model=RebuildResponse)
def rebuild_index(
    request: RebuildRequest,
    container: Annotated[ServiceContainer, Depends(get_app_container)],
) -> RebuildResponse:
    if request.items is not None:
        documents = container.converter.convert_many(request.items)
    else:
        data_path = container.settings.resolve_path(container.settings.app.data_path)
        payload = json.loads(data_path.read_text(encoding="utf-8"))
        documents = container.converter.convert_many(payload)
    result = container.retrieval_service.rebuild(documents)
    return RebuildResponse.model_validate(result)


@router.get("/index/status", response_model=IndexStatusResponse)
def index_status(
    container: Annotated[ServiceContainer, Depends(get_app_container)],
) -> IndexStatusResponse:
    return IndexStatusResponse(
        status="ok",
        data=IndexStatusData.model_validate(container.registry.status()),
    )


@router.post("/index/switch", response_model=SwitchIndexResponse)
def switch_index(
    request: SwitchIndexRequest,
    container: Annotated[ServiceContainer, Depends(get_app_container)],
) -> SwitchIndexResponse:
    try:
        status_payload = container.registry.switch_version(request.target_version)
        if request.shadow_version is not None:
            container.registry.load_shadow(request.shadow_version or None)
            status_payload = container.registry.status()
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return SwitchIndexResponse(
        status="ok",
        data=IndexStatusData.model_validate(status_payload),
    )
