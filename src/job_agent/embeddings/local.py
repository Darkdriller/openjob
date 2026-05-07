"""Local sentence-transformers embedding client (dev-only).

Behind the `[scoring]` extra. Useful in CI / on a laptop without docker —
slower than TEI but identical numerical output for `BAAI/bge-m3`.
"""

from __future__ import annotations

from .client import EmbedClient, _l2_normalize
from ..config import EmbeddingsCfg


class LocalClient(EmbedClient):
    def __init__(self, cfg: EmbeddingsCfg):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise RuntimeError(
                "Local embeddings backend requires `sentence-transformers`.\n"
                "    pip install sentence-transformers"
            ) from e
        self.cfg = cfg
        self.model = SentenceTransformer(cfg.model)

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vecs = self.model.encode(
            texts,
            batch_size=max(1, int(self.cfg.batch_size or 32)),
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [_l2_normalize(list(map(float, v))) for v in vecs]
