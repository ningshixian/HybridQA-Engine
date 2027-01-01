from __future__ import annotations

import logging
import sys
import threading
import time
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Any
from uuid import uuid4

from hybrid_qa_service.core.models import utc_now

logger = logging.getLogger(__name__)


@dataclass
class SpanRecord:
    name: str
    kind: str
    duration_ms: float
    status: str = "ok"
    attributes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TraceRecord:
    trace_id: str
    root_span: str
    started_at: str
    total_ms: float = 0.0
    status: str = "ok"
    attributes: dict[str, Any] = field(default_factory=dict)
    spans: list[SpanRecord] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "root_span": self.root_span,
            "started_at": self.started_at,
            "total_ms": round(self.total_ms, 3),
            "status": self.status,
            "attributes": dict(self.attributes),
            "spans": [span.to_dict() for span in self.spans],
        }


class TraceRecorder:
    """Thread-safe trace recorder with OpenInference span kinds and optional OTel mirroring."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        otel_enabled: bool = False,
        otlp_endpoint: str = "",
        service_name: str = "hybrid-qa-engine",
        max_traces: int = 200,
    ) -> None:
        self.enabled = enabled
        self.otel_enabled = otel_enabled
        self.otlp_endpoint = otlp_endpoint
        self.service_name = service_name
        self._lock = threading.Lock()
        self._traces: deque[TraceRecord] = deque(maxlen=max(1, max_traces))
        self._otel_tracer: Any = None
        if self.otel_enabled:
            self._init_otel()

    def _init_otel(self) -> None:
        try:
            from opentelemetry import trace  # type: ignore[import-not-found]
            from opentelemetry.sdk.resources import Resource  # type: ignore[import-not-found]
            from opentelemetry.sdk.trace import TracerProvider  # type: ignore[import-not-found]

            provider = TracerProvider(resource=Resource.create({"service.name": self.service_name}))
            if self.otlp_endpoint:
                from opentelemetry.exporter.otlp.proto.http.trace_exporter import (  # type: ignore[import-not-found]
                    OTLPSpanExporter,
                )
                from opentelemetry.sdk.trace.export import BatchSpanProcessor  # type: ignore[import-not-found]

                provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=self.otlp_endpoint)))
            trace.set_tracer_provider(provider)
            self._otel_tracer = trace.get_tracer(self.service_name)
        except Exception as exc:
            logger.warning("OpenTelemetry SDK unavailable; continuing with in-memory tracing: %s", exc)
            self._otel_tracer = None

    @staticmethod
    def _flush_otel_attrs(otel_span: Any, attrs: dict[str, Any]) -> None:
        if otel_span is None or not hasattr(otel_span, "set_attribute"):
            return
        for key, value in attrs.items():
            if isinstance(value, (str, bool, int, float)):
                otel_span.set_attribute(key, value)
            elif isinstance(value, list) and all(isinstance(v, (str, bool, int, float)) for v in value):
                otel_span.set_attribute(key, value)

    @contextmanager
    def start_trace(
        self,
        name: str,
        *,
        trace_id: str | None = None,
        attributes: dict[str, Any] | None = None,
    ) -> Iterator[TraceRecord]:
        record = TraceRecord(
            trace_id=trace_id or uuid4().hex,
            root_span=name,
            started_at=utc_now().isoformat(),
            attributes={"openinference.span.kind": "CHAIN", **(attributes or {})},
        )
        t0 = time.perf_counter()
        otel_ctx = (
            self._otel_tracer.start_as_current_span(name, attributes=record.attributes)
            if self._otel_tracer is not None
            else None
        )
        otel_span = otel_ctx.__enter__() if otel_ctx is not None else None
        exc_info: tuple[Any, Any, Any] = (None, None, None)
        try:
            yield record
        except BaseException:
            record.status = "error"
            exc_info = sys.exc_info()
            raise
        finally:
            record.total_ms = (time.perf_counter() - t0) * 1000.0
            if otel_ctx is not None:
                self._flush_otel_attrs(otel_span, record.attributes)
                otel_ctx.__exit__(*exc_info)
            if self.enabled:
                with self._lock:
                    self._traces.append(record)

    @contextmanager
    def span(
        self,
        trace_record: TraceRecord | None,
        name: str,
        *,
        kind: str = "CHAIN",
        attributes: dict[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        span_attrs: dict[str, Any] = {"openinference.span.kind": kind, **(attributes or {})}
        t0 = time.perf_counter()
        status = "ok"
        otel_ctx = (
            self._otel_tracer.start_as_current_span(name, attributes=span_attrs)
            if self._otel_tracer is not None
            else None
        )
        otel_span = otel_ctx.__enter__() if otel_ctx is not None else None
        exc_info: tuple[Any, Any, Any] = (None, None, None)
        try:
            yield span_attrs
        except BaseException:
            status = "error"
            exc_info = sys.exc_info()
            raise
        finally:
            duration_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            if otel_ctx is not None:
                self._flush_otel_attrs(otel_span, span_attrs)
                otel_ctx.__exit__(*exc_info)
            if trace_record is not None:
                trace_record.spans.append(
                    SpanRecord(name=name, kind=kind, duration_ms=duration_ms, status=status, attributes=span_attrs)
                )

    def recent_traces(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._traces)[-max(1, limit) :]
        return [item.to_dict() for item in reversed(items)]

    def clear(self) -> None:
        with self._lock:
            self._traces.clear()
