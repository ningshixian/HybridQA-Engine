from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, Depends, Response
from fastapi.responses import StreamingResponse

from hybrid_qa_service.api.dependencies import get_app_container
from hybrid_qa_service.api.schemas import ChatRequest, ChatResponse
from hybrid_qa_service.core.models import SearchMode
from hybrid_qa_service.runtime import ServiceContainer

router = APIRouter(prefix="/v1", tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
def chat(
    request: ChatRequest,
    response: Response,
    container: Annotated[ServiceContainer, Depends(get_app_container)],
) -> ChatResponse:
    payload = container.chat(
        session_id=request.session_id,
        query=request.query,
        history=request.history,
        top_k=request.top_k,
        mode=SearchMode(request.mode),
        filters=request.filters,
        acl_groups=request.acl_groups,
        use_cache=request.use_cache,
        use_rerank=request.use_rerank,
    )
    trace_id = payload.get("trace_id")
    if trace_id:
        response.headers["X-Trace-Id"] = str(trace_id)
    return ChatResponse.model_validate(payload)


@router.post("/chat/stream")
def chat_stream(
    request: ChatRequest,
    container: Annotated[ServiceContainer, Depends(get_app_container)],
) -> StreamingResponse:
    trace_id = uuid4().hex

    def _event_generator() -> Iterator[str]:
        for item in container.chat_stream(
            session_id=request.session_id,
            query=request.query,
            history=request.history,
            top_k=request.top_k,
            mode=SearchMode(request.mode),
            filters=request.filters,
            acl_groups=request.acl_groups,
            use_cache=request.use_cache,
            use_rerank=request.use_rerank,
            trace_id=trace_id,
        ):
            event_name = str(item["event"])
            data_json = json.dumps(item["data"], ensure_ascii=False)
            yield f"event: {event_name}\ndata: {data_json}\n\n"

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "X-Trace-Id": trace_id},
    )
