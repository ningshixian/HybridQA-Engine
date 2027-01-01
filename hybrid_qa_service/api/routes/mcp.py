from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Response

from hybrid_qa_service.api.dependencies import get_app_container
from hybrid_qa_service.api.mcp_server import HybridQAMCPHandler
from hybrid_qa_service.runtime import ServiceContainer

router = APIRouter(tags=["mcp"])


@router.post("/mcp")
def mcp_endpoint(
    request: dict[str, Any],
    container: Annotated[ServiceContainer, Depends(get_app_container)],
) -> Any:
    handler = HybridQAMCPHandler(container)
    result = handler.handle(request)
    if result is None:
        return Response(status_code=204)
    return result
