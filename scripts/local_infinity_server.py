from __future__ import annotations

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer


def _select_device() -> tuple[torch.device, torch.dtype]:
    if torch.backends.mps.is_available():
        return torch.device("mps"), torch.float16
    if torch.cuda.is_available():
        return torch.device("cuda"), torch.float16
    return torch.device("cpu"), torch.float32


class InferenceState:
    """Thread-safe holder for embedding and cross-encoder reranker models."""

    def __init__(self, embed_model: str, rerank_model: str, *, max_length: int = 512, batch_size: int = 32) -> None:
        self.device, self.dtype = _select_device()
        self.embed_model_name = embed_model
        self.rerank_model_name = rerank_model
        self.max_length = max_length
        self.batch_size = batch_size
        self._lock = threading.Lock()

        print(f"[infinity-mps] Loading embed model {embed_model} on {self.device} ({self.dtype})...", flush=True)
        self.embed_tokenizer = AutoTokenizer.from_pretrained(embed_model)
        self.embed_model = AutoModel.from_pretrained(embed_model, torch_dtype=self.dtype).to(self.device)
        self.embed_model.eval()

        print(f"[infinity-mps] Loading rerank model {rerank_model} on {self.device} ({self.dtype})...", flush=True)
        self.rerank_tokenizer = AutoTokenizer.from_pretrained(rerank_model)
        self.rerank_model = AutoModelForSequenceClassification.from_pretrained(rerank_model, torch_dtype=self.dtype).to(
            self.device
        )
        self.rerank_model.eval()
        print("[infinity-mps] Models ready.", flush=True)

    def encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        outputs: list[list[float]] = []
        with self._lock, torch.inference_mode():
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start : start + self.batch_size]
                encoded = self.embed_tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(self.device)
                model_out = self.embed_model(**encoded)
                cls_vec = model_out.last_hidden_state[:, 0]
                norm_vec = F.normalize(cls_vec.float(), p=2, dim=1)
                outputs.extend(norm_vec.cpu().tolist())
        return outputs

    def rerank(self, query: str, documents: list[str]) -> list[dict[str, Any]]:
        if not documents:
            return []
        scores: list[float] = []
        with self._lock, torch.inference_mode():
            for start in range(0, len(documents), self.batch_size):
                batch_docs = documents[start : start + self.batch_size]
                pairs = [(query, doc) for doc in batch_docs]
                encoded = self.rerank_tokenizer(
                    pairs,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(self.device)
                logits = self.rerank_model(**encoded).logits.view(-1).float()
                probs = torch.sigmoid(logits)
                scores.extend(probs.cpu().tolist())
        results = [{"index": idx, "relevance_score": float(score)} for idx, score in enumerate(scores)]
        return sorted(results, key=lambda item: item["relevance_score"], reverse=True)


def _make_handler(state: InferenceState) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path.rstrip("/") == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "device": str(state.device),
                        "embed_model": state.embed_model_name,
                        "rerank_model": state.rerank_model_name,
                    },
                )
                return
            self._send_json(404, {"error": f"Unknown path: {self.path}"})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                data = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                self._send_json(400, {"error": "Invalid JSON body"})
                return

            path = self.path.rstrip("/")
            if path == "/embeddings":
                raw_input = data.get("input", [])
                texts = [raw_input] if isinstance(raw_input, str) else [str(item) for item in raw_input]
                vectors = state.encode(texts)
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "model": str(data.get("model", state.embed_model_name)),
                        "data": [
                            {"object": "embedding", "index": idx, "embedding": vec} for idx, vec in enumerate(vectors)
                        ],
                    },
                )
                return

            if path == "/rerank":
                query = str(data.get("query", ""))
                documents = [str(item) for item in data.get("documents", [])]
                results = state.rerank(query, documents)
                self._send_json(
                    200,
                    {
                        "model": str(data.get("model", state.rerank_model_name)),
                        "results": results,
                    },
                )
                return

            self._send_json(404, {"error": f"Unknown path: {self.path}"})

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description="Infinity-compatible local MPS/CUDA/CPU inference server.")
    parser.add_argument("--embed-model", default="BAAI/bge-m3")
    parser.add_argument("--rerank-model", default="BAAI/bge-reranker-v2-m3")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7997)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    state = InferenceState(
        args.embed_model,
        args.rerank_model,
        max_length=args.max_length,
        batch_size=args.batch_size,
    )
    server = ThreadingHTTPServer((args.host, args.port), _make_handler(state))
    print(f"[infinity-mps] Listening on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
