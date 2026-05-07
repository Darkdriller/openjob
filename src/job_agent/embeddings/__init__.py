"""Embedding pipeline (handoff #006).

This package wraps three concerns:

  - `corpus.py`   builds the per-fact embedding units from `facts.yaml`.
  - `chunker.py`  splits a JD into requirement-shaped chunks.
  - `client.py`   small HTTP client for OpenAI-compatible /v1/embeddings.
  - `local.py`    (optional) sentence-transformers fallback for dev.

The runner consumes them via `filtering/embedding.py:embedding_score`.
"""

from .client import EmbedClient, build_client
from .corpus import FactUnit, build_fact_corpus, fact_corpus_sha
from .chunker import jd_text_sha, split_requirements
