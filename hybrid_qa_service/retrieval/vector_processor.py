from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from hybrid_qa_service.core.text import is_local_model_path, tokenize_text

logger = logging.getLogger(__name__)


class VectorProcessor:
    """Encodes text into normalized dense vectors with optional PCA whitening."""

    def __init__(
        self,
        model_name: str,
        whitening_dim: int = 128,
        normalize_vectors: bool = True,
        *,
        allow_hash_fallback: bool = True,
        local_files_only: bool = True,
        use_whitening: bool = False,
        embedding_dim: int | None = None,
        backend: str = "local",
        remote_base_url: str = "",
        remote_api_key: str = "",
        remote_timeout_seconds: float = 5.0,
    ) -> None:
        self.model_name = model_name
        self.whitening_dim = whitening_dim
        self.normalize_vectors = normalize_vectors
        self.allow_hash_fallback = allow_hash_fallback
        self.local_files_only = local_files_only
        self.use_whitening = use_whitening
        self.embedding_dim = embedding_dim
        self.backend = backend
        self.remote_base_url = remote_base_url.rstrip("/")
        self.remote_api_key = remote_api_key
        self.remote_timeout_seconds = remote_timeout_seconds
        self._model: Any = None
        self.kernel: np.ndarray | None = None
        self.bias: np.ndarray | None = None
        self.degraded: bool = False
        self.degraded_reason: str | None = None

    def _encode_remote(self, texts: list[str]) -> np.ndarray:
        if not self.remote_base_url:
            raise ValueError(f"Remote embedding backend '{self.backend}' requires remote_base_url")
        headers = {"Authorization": f"Bearer {self.remote_api_key}"} if self.remote_api_key else {}
        with httpx.Client(timeout=self.remote_timeout_seconds, trust_env=False) as client:
            if self.backend == "infinity":
                resp = client.post(
                    f"{self.remote_base_url}/embeddings",
                    headers=headers,
                    json={"model": self.model_name, "input": texts},
                )
                resp.raise_for_status()
                items = sorted(resp.json()["data"], key=lambda row: int(row.get("index", 0)))
                return np.asarray([row["embedding"] for row in items], dtype=np.float32)
            if self.backend == "tei":
                resp = client.post(
                    f"{self.remote_base_url}/embed",
                    headers=headers,
                    json={"inputs": texts},
                )
                resp.raise_for_status()
                return np.asarray(resp.json(), dtype=np.float32)
        raise ValueError(f"Unsupported embedding backend: {self.backend}")

    def _mark_degraded(self, reason: str) -> None:
        if not self.degraded:
            logger.warning("VectorProcessor degraded: %s", reason)
        self.degraded = True
        self.degraded_reason = reason

    def encode_raw(self, texts: list[str]) -> np.ndarray:
        """Encode texts into raw dense vectors prior to whitening or normalization."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        if self.backend in {"infinity", "tei"}:
            try:
                return self._encode_remote(texts)
            except Exception as exc:
                reason = f"embedding_remote_failed:{self.backend}:{type(exc).__name__}"
                if not self.allow_hash_fallback:
                    raise RuntimeError(f"Remote embedding call ({self.backend}) failed: {exc}") from exc
                self._mark_degraded(reason)
                return np.vstack([self._fallback_embedding(text) for text in texts])
        is_local = is_local_model_path(self.model_name)
        model_path = Path(self.model_name).expanduser()
        if is_local and not model_path.exists():
            reason = f"embedding_local_path_missing:{self.model_name}"
            if not self.allow_hash_fallback:
                raise RuntimeError(f"Embedding model local path does not exist: {self.model_name}")
            self._mark_degraded(reason)
            return np.vstack([self._fallback_embedding(text) for text in texts])
        try:
            from sentence_transformers import SentenceTransformer

            if self._model is None:
                load_target = str(model_path) if is_local else self.model_name
                self._model = SentenceTransformer(load_target, local_files_only=self.local_files_only)
            model = self._model
            vectors = model.encode(texts, show_progress_bar=False)
            return np.asarray(vectors, dtype=np.float32)
        except Exception as exc:
            reason = f"embedding_load_failed:{self.model_name}:{type(exc).__name__}"
            if not self.allow_hash_fallback:
                raise RuntimeError(f"Failed to load embedding model '{self.model_name}': {exc}") from exc
            self._mark_degraded(reason)
            return np.vstack([self._fallback_embedding(text) for text in texts])

    def transform_and_normalize(self, raw_vectors: np.ndarray) -> np.ndarray:
        """Apply optional whitening, Matryoshka (MRL) truncation, and L2 normalization."""
        if raw_vectors.size == 0:
            return np.zeros((0, 0), dtype=np.float32)
        vectors = raw_vectors
        if self.kernel is not None and self.bias is not None:
            vectors = self.transform_whitening(vectors)
        if self.embedding_dim is not None and 0 < self.embedding_dim < vectors.shape[1]:
            vectors = vectors[:, : self.embedding_dim]
        if self.normalize_vectors:
            vectors = self.normalize(vectors)
        return vectors.astype(np.float32)

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        return self.transform_and_normalize(self.encode_raw(texts))

    def encode_query(self, text: str) -> np.ndarray:
        return self.encode_documents([text])[0]

    def fit_whitening(self, vectors: np.ndarray) -> None:
        if vectors.shape[0] < 2:
            self.kernel = None
            self.bias = None
            return
        original_dim = vectors.shape[1]
        components = min(self.whitening_dim, original_dim)
        mu = vectors.mean(axis=0, keepdims=True)
        cov = np.atleast_2d(np.cov(vectors.T))
        u, s, _ = np.linalg.svd(cov)
        kernel = np.dot(u, np.diag(1 / np.sqrt(s + 1e-12)))
        self.kernel = kernel[:, :components].astype(np.float32)
        self.bias = (-mu).astype(np.float32)

    def transform_whitening(self, vectors: np.ndarray) -> np.ndarray:
        if self.kernel is None or self.bias is None:
            return vectors
        if vectors.shape[1] != self.kernel.shape[0]:
            return vectors
        return (vectors + self.bias).dot(self.kernel)

    @staticmethod
    def normalize(vectors: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        return vectors / norms

    def save_whitening(self, path: str | Path) -> None:
        """Persist whitening parameters using pickle-free NPZ format."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        kernel = self.kernel.astype(np.float32) if self.kernel is not None else np.zeros((0, 0), dtype=np.float32)
        bias = self.bias.astype(np.float32) if self.bias is not None else np.zeros((0, 0), dtype=np.float32)
        with target.open("wb") as handle:
            np.savez(handle, kernel=kernel, bias=bias)

    def load_whitening(self, path: str | Path) -> None:
        """Load whitening parameters from pickle-free NPZ format."""
        with np.load(Path(path), allow_pickle=False) as payload:
            kernel = payload["kernel"]
            bias = payload["bias"]
        if kernel.size == 0 or bias.size == 0:
            self.kernel = None
            self.bias = None
        else:
            self.kernel = kernel
            self.bias = bias

    @staticmethod
    def _fallback_embedding(text: str, dim: int = 384) -> np.ndarray:
        vector = np.zeros(dim, dtype=np.float32)
        if not text:
            return vector
        for token in tokenize_text(text):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            for idx, byte in enumerate(digest[:16]):
                vector[(byte + idx) % dim] += 1.0
        for idx, char in enumerate(text):
            vector[(ord(char) + idx) % dim] += 0.25
        return vector
