from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Iterator, Protocol

from hybrid_qa_service.core.models import (
    ConversationState,
    Document,
    FaithfulnessResult,
    RewriteResult,
    RouteDecision,
    SearchHit,
)


class EventBus(Protocol):
    """Transport contract for publishing and consuming domain events."""

    def publish(self, topic: str, event: Any) -> None: ...

    def consume(self, topic: str, group_id: str | None = None) -> Iterator[Any]: ...


class TextEncoder(Protocol):
    """Minimal text encoding contract shared across retrieval and routing layers."""

    def encode_documents(self, texts: list[str]) -> Any: ...


class QueryRouter(Protocol):
    """Contract for cascade semantic/intent routing."""

    def route(
        self,
        query: str,
        history: list[dict[str, str]] | None = None,
    ) -> RouteDecision: ...


class ConversationManager(Protocol):
    """Contract for managing multi-turn session state."""

    def get_state(self, session_id: str) -> ConversationState: ...

    def append_turn(self, session_id: str, role: str, content: str) -> ConversationState: ...

    def clear(self, session_id: str) -> None: ...


class QueryRewriter(Protocol):
    """Contract for conditional multi-turn / glossary / self-query rewriting."""

    def rewrite(
        self,
        query: str,
        history: list[dict[str, str]] | None = None,
    ) -> RewriteResult: ...


class FaithfulnessVerifier(Protocol):
    """Contract for span/claim-level grounding verification against retrieved context."""

    def verify(
        self,
        query: str,
        answer: str,
        contexts: list[dict[str, Any]],
    ) -> FaithfulnessResult: ...


class ExternalRetriever(Protocol):
    """Extension hook for plugging in long-doc tree or graph retrievers per route."""

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchHit]: ...


class BaseReranker(ABC):
    @abstractmethod
    def rerank(
        self,
        query: str,
        candidates: list[SearchHit],
        context: dict[str, Any] | None = None,
    ) -> list[SearchHit]:
        raise NotImplementedError


class BaseDenseIndex(ABC):
    @abstractmethod
    def rebuild(self, documents: list[Document]) -> None:
        raise NotImplementedError

    @abstractmethod
    def upsert(self, documents: list[Document]) -> None:
        raise NotImplementedError

    @abstractmethod
    def delete(self, document_ids: list[str]) -> None:
        raise NotImplementedError

    @abstractmethod
    def search(self, query: str, top_k: int) -> list[SearchHit]:
        raise NotImplementedError


class BaseSparseIndex(ABC):
    @abstractmethod
    def rebuild(self, documents: list[Document]) -> None:
        raise NotImplementedError

    @abstractmethod
    def queue_documents(self, documents: list[Document]) -> None:
        raise NotImplementedError

    @abstractmethod
    def queue_deletes(self, document_ids: list[str]) -> None:
        raise NotImplementedError

    @abstractmethod
    def search(self, query: str, top_k: int) -> list[SearchHit]:
        raise NotImplementedError
