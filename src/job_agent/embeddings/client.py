"""HTTP client for OpenAI-compatible /v1/embeddings backends.

Targets HuggingFace TEI by default but works with Infinity, vLLM, or the
OpenAI API itself — anything that exposes a POST /v1/embeddings with a
`{model, input}` body and `{data: [{embedding: [...]} ]}` shape.

We always L2-normalise the returned vectors so cosine similarity reduces to
a dot product.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

from ..config import EmbeddingsCfg


class EmbedClient(ABC):
    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class TEIClient(EmbedClient):
    """OpenAI-compatible HTTP client. Default target: TEI sidecar."""

    def __init__(self, cfg: EmbeddingsCfg, *, timeout: float = 120.0):
        self.cfg = cfg
        self.timeout = timeout

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            import httpx
        except ImportError as e:
            raise RuntimeError("httpx is required for the TEI backend") from e
        out: list[list[float]] = []
        batch = max(1, int(self.cfg.batch_size or 32))
        with httpx.Client(timeout=self.timeout) as client:
            for i in range(0, len(texts), batch):
                payload = {"model": self.cfg.model, "input": texts[i : i + batch]}
                try:
                    r = client.post(self.cfg.base_url, json=payload)
                    r.raise_for_status()
                except Exception as e:
                    raise RuntimeError(
                        f"embeddings backend unreachable at {self.cfg.base_url}: {e}"
                    ) from e
                data = r.json().get("data") or []
                for row in data:
                    vec = row.get("embedding") or []
                    out.append(_l2_normalize(list(vec)))
        return out


class StubClient(EmbedClient):
    """Deterministic test client — returns hashed vectors with the right dim.

    Useful for tests and CI runs where we don't want to spin up TEI but still
    need stable vectors. NOT meaningful for similarity — use a real backend
    (TEI or local) for any actual scoring.
    """

    def __init__(self, cfg: EmbeddingsCfg):
        self.cfg = cfg

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        dim = max(1, int(self.cfg.dim or 1024))
        for t in texts:
            out.append(_hashed_vector(t, dim))
        return out


def _hashed_vector(text: str, dim: int) -> list[float]:
    import hashlib
    digest = hashlib.sha256(text.encode("utf-8", errors="ignore")).digest()
    # Expand the 32-byte digest into `dim` floats in [-1, 1].
    out: list[float] = []
    i = 0
    while len(out) < dim:
        b = digest[i % len(digest)]
        out.append((b - 128) / 128.0)
        i += 1
    return _l2_normalize(out[:dim])


def _l2_normalize(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def build_client(cfg: EmbeddingsCfg) -> EmbedClient:
    """Pick a client based on `cfg.embeddings.backend`."""
    backend = (cfg.backend or "tei").lower()
    if backend == "tei":
        return TEIClient(cfg)
    if backend == "stub":
        return StubClient(cfg)
    if backend == "local":
        # Lazy import — avoids pulling sentence-transformers when not needed.
        from .local import LocalClient
        return LocalClient(cfg)
    raise ValueError(f"unknown embeddings backend: {backend!r}")
