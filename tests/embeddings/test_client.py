"""Embedding client — stub determinism + httpx mock for TEI."""

from __future__ import annotations

import math

import pytest

from job_agent.config import EmbeddingsCfg
from job_agent.embeddings.client import StubClient, TEIClient, build_client


def test_stub_client_returns_normalized_vectors():
    cfg = EmbeddingsCfg(backend="stub", dim=64)
    c = StubClient(cfg)
    out = c.embed(["hello", "world"])
    assert len(out) == 2
    for v in out:
        assert len(v) == 64
        norm = math.sqrt(sum(x * x for x in v))
        assert abs(norm - 1.0) < 1e-6


def test_stub_client_is_deterministic():
    cfg = EmbeddingsCfg(backend="stub", dim=32)
    c = StubClient(cfg)
    a = c.embed(["one"])
    b = c.embed(["one"])
    assert a == b


def test_stub_client_handles_empty_input():
    cfg = EmbeddingsCfg(backend="stub", dim=32)
    c = StubClient(cfg)
    assert c.embed([]) == []


def test_build_client_dispatches():
    assert isinstance(build_client(EmbeddingsCfg(backend="stub")), StubClient)
    assert isinstance(build_client(EmbeddingsCfg(backend="tei")), TEIClient)


def test_build_client_unknown_backend_raises():
    with pytest.raises(ValueError):
        build_client(EmbeddingsCfg(backend="nope"))


def test_tei_client_batches_and_normalizes(monkeypatch):
    """TEI client should POST in `batch_size` chunks and L2-normalise output."""
    captured: list[dict] = []

    class _FakeResp:
        def __init__(self, payload):
            self.payload = payload

        def raise_for_status(self):
            return None

        def json(self):
            return self.payload

    class _FakeClient:
        def __init__(self, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def post(self, url, json):
            captured.append(json)
            return _FakeResp(
                {"data": [{"embedding": [3.0, 0.0, 0.0, 4.0]} for _ in json["input"]]}
            )

    import httpx
    monkeypatch.setattr(httpx, "Client", _FakeClient)

    cfg = EmbeddingsCfg(backend="tei", batch_size=2, model="test-model",
                        base_url="http://x/v1/embeddings")
    c = TEIClient(cfg)
    out = c.embed(["a", "b", "c"])
    assert len(captured) == 2  # 2 + 1
    assert all(set(b.keys()) == {"model", "input"} for b in captured)
    for v in out:
        norm = math.sqrt(sum(x * x for x in v))
        assert abs(norm - 1.0) < 1e-6
