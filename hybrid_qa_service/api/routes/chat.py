from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from hybrid_qa_service.api.dependencies import get_app_container
from hybrid_qa_service.api.schemas import ChatRequest, ChatResponse
from hybrid_qa_service.core.models import SearchMode
from hybrid_qa_service.runtime import ServiceContainer

router = APIRouter(prefix="/v1", tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
def chat(
    request: ChatRequest,
    container: Annotated[ServiceContainer, Depends(get_app_container)],
) -> ChatResponse:
    payload = container.chat(
        session_id=request.session_id,
        query=request.query,
        history=request.history,
        top_k=request.top_k,
        mode=SearchMode(request.mode),
        filters=request.filters,
        use_cache=request.use_cache,
        use_rerank=request.use_rerank,
    )
    return ChatResponse.model_validate(payload)
