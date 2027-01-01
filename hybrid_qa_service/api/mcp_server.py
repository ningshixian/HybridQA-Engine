from __future__ import annotations

import json
import sys
from typing import Any

from hybrid_qa_service.core.models import SearchMode
from hybrid_qa_service.runtime import ServiceContainer, get_container

MCP_PROTOCOL_VERSION = "2024-11-05"

_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "hybrid_search",
        "description": "Run hybrid dense+BM25 retrieval with optional metadata filters, ACL groups, and reranking.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "top_k": {"type": "integer", "default": 5},
                "mode": {"type": "string", "enum": ["semantic", "bm25", "hybrid"], "default": "hybrid"},
                "filters": {"type": "object"},
                "acl_groups": {"type": "array", "items": {"type": "string"}},
                "use_rerank": {"type": "boolean", "default": True},
            },
            "required": ["query"],
        },
    },
    {
        "name": "guarded_chat",
        "description": "Run guarded customer-support QA pipeline with routing, rewriting, citations, and verifier.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string", "default": "mcp-session"},
                "query": {"type": "string"},
                "top_k": {"type": "integer", "default": 5},
                "mode": {"type": "string", "enum": ["semantic", "bm25", "hybrid"], "default": "hybrid"},
                "filters": {"type": "object"},
                "acl_groups": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["query"],
        },
    },
    {
        "name": "route_query",
        "description": "Classify query intent via the calibrated cascade semantic router.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "history": {"type": "array", "items": {"type": "object"}},
            },
            "required": ["query"],
        },
    },
    {
        "name": "index_status",
        "description": "Inspect active index version, shadow version, rollback candidates, and degradation status.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


class HybridQAMCPHandler:
    """Protocol-compliant MCP JSON-RPC 2.0 handler over ServiceContainer."""

    def __init__(self, container: ServiceContainer) -> None:
        self.container = container

    def handle(self, request: dict[str, Any]) -> dict[str, Any] | None:
        method = str(request.get("method", ""))
        req_id = request.get("id")
        params = request.get("params") or {}

        if method == "notifications/initialized":
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {
                        "name": self.container.settings.app.name,
                        "version": self.container.settings.app.version,
                    },
                },
            }

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": _TOOL_SCHEMAS},
            }

        if method == "tools/call":
            tool_name = str(params.get("name", ""))
            args = params.get("arguments") or {}
            try:
                output = self._dispatch_tool(tool_name, args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(output, ensure_ascii=False)}],
                        "structuredContent": output,
                        "isError": False,
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": str(exc)}],
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    @staticmethod
    def _require_query(args: dict[str, Any]) -> str:
        query = args.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Argument 'query' must be a non-empty string")
        return query

    @staticmethod
    def _validate_acl_groups(args: dict[str, Any]) -> list[str] | None:
        raw = args.get("acl_groups")
        if raw is None:
            return None
        if not isinstance(raw, list) or not all(isinstance(item, str) for item in raw):
            raise ValueError("Argument 'acl_groups' must be a list of strings")
        return list(raw)

    def _dispatch_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "hybrid_search":
            return self.container.retrieval_service.search(
                query=self._require_query(args),
                top_k=int(args.get("top_k", 5)),
                mode=SearchMode(str(args.get("mode", "hybrid"))),
                filters=args.get("filters"),
                acl_groups=self._validate_acl_groups(args),
                use_rerank=bool(args.get("use_rerank", True)),
            )
        if name == "guarded_chat":
            return self.container.chat(
                session_id=str(args.get("session_id", "mcp-session")),
                query=self._require_query(args),
                top_k=int(args.get("top_k", 5)),
                mode=SearchMode(str(args.get("mode", "hybrid"))),
                filters=args.get("filters"),
                acl_groups=self._validate_acl_groups(args),
            )
        if name == "route_query":
            decision = self.container.router.route(self._require_query(args), history=args.get("history"))
            return decision.to_dict()
        if name == "index_status":
            return {
                **self.container.registry.status(),
                **self.container.degradation_status(),
                "semantic_cache": self.container.semantic_cache.stats(),
            }
        raise ValueError(f"Unknown MCP tool: {name}")


def run_stdio_server(container: ServiceContainer | None = None) -> None:
    """Run newline-delimited JSON-RPC 2.0 MCP server over stdin/stdout."""
    handler = HybridQAMCPHandler(container or get_container())
    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            response: dict[str, Any] | None = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": "Parse error"},
            }
        else:
            response = handler.handle(payload)
        if response is not None:
            sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    run_stdio_server()
