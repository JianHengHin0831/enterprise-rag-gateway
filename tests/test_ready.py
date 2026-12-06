"""/ready reports Qdrant (reachable + collection present), Redis and the model warm-up, with fakes
only."""

import httpx
import pytest
from fakeredis import FakeAsyncRedis
from fastapi.testclient import TestClient
from qdrant_client import AsyncQdrantClient

from app.config import get_settings
from app.main import _warm_up, app
from app.rag.embeddings import FakeEmbedder
from app.rag.reranker import FakeReranker
from app.rag.store import ensure_collection
from tests.conftest import TEST_COLLECTION


class BrokenRedis:
    async def ping(self):
        raise ConnectionError("down")

    async def aclose(self):
        pass


@pytest.fixture
def client(settings):
    app.dependency_overrides[get_settings] = lambda: settings
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


class MissingExtraEmbedder:
    """What BgeM3Embedder does in an image built without the `embed` extra."""

    dense_dim = 1024

    async def embed(self, texts):
        raise RuntimeError('bge-m3 needs the optional extra: pip install -e ".[embed]"')


MODELS_OK = {"embedder": "ok", "reranker": "ok"}


def _wire(
    client, *, qdrant_status: int | None, qdrant, redis, models: dict[str, str] = MODELS_OK
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if qdrant_status is None:
            raise httpx.ConnectError("refused", request=request)
        return httpx.Response(qdrant_status)

    client.app.state.http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client.app.state.qdrant = qdrant
    client.app.state.redis = redis
    # Set explicitly: the real warm-up task races the request (tested on its own below).
    client.app.state.model_checks = dict(models)


def test_ready_when_everything_is_up(client):
    qdrant = AsyncQdrantClient(location=":memory:")
    client.portal.call(ensure_collection, qdrant, TEST_COLLECTION, 8)
    _wire(client, qdrant_status=200, qdrant=qdrant, redis=FakeAsyncRedis())
    r = client.get("/ready")
    assert r.status_code == 200
    assert r.json() == {
        "status": "ready",
        "checks": {
            "qdrant": "ok",
            "collection": "ok",
            "redis": "ok",
            "embedder": "ok",
            "reranker": "ok",
        },
    }


def test_not_ready_before_ingest(client):
    _wire(
        client,
        qdrant_status=200,
        qdrant=AsyncQdrantClient(location=":memory:"),
        redis=FakeAsyncRedis(),
    )
    r = client.get("/ready")
    assert r.status_code == 503
    assert r.json()["checks"]["collection"] == "missing"


def test_not_ready_when_qdrant_down(client):
    _wire(
        client,
        qdrant_status=None,
        qdrant=AsyncQdrantClient(location=":memory:"),
        redis=FakeAsyncRedis(),
    )
    r = client.get("/ready")
    assert r.status_code == 503
    assert r.json()["checks"]["qdrant"] == "ConnectError"
    assert "collection" not in r.json()["checks"]


def test_not_ready_when_redis_down(client):
    qdrant = AsyncQdrantClient(location=":memory:")
    client.portal.call(ensure_collection, qdrant, TEST_COLLECTION, 8)
    _wire(client, qdrant_status=200, qdrant=qdrant, redis=BrokenRedis())
    r = client.get("/ready")
    assert r.status_code == 503
    assert r.json()["checks"]["redis"] == "ConnectionError"


def _indexed_qdrant(client) -> AsyncQdrantClient:
    qdrant = AsyncQdrantClient(location=":memory:")
    client.portal.call(ensure_collection, qdrant, TEST_COLLECTION, 8)
    return qdrant


def test_not_ready_while_models_load(client):
    _wire(
        client,
        qdrant_status=200,
        qdrant=_indexed_qdrant(client),
        redis=FakeAsyncRedis(),
        models={"embedder": "loading", "reranker": "loading"},
    )
    r = client.get("/ready")
    assert r.status_code == 503
    assert r.json()["checks"]["embedder"] == "loading"


def test_not_ready_when_embedder_failed_to_load(client):
    """An image without the `embed` extra must not look ready (it would 500 on every query)."""
    _wire(
        client,
        qdrant_status=200,
        qdrant=_indexed_qdrant(client),
        redis=FakeAsyncRedis(),
        models={"embedder": "RuntimeError", "reranker": "ok"},
    )
    r = client.get("/ready")
    assert r.status_code == 503
    assert r.json()["status"] == "not_ready"


async def test_warm_up_records_success():
    checks = {"embedder": "loading", "reranker": "loading"}
    await _warm_up(FakeEmbedder(dense_dim=8), FakeReranker(), checks)
    assert checks == {"embedder": "ok", "reranker": "ok"}


async def test_warm_up_records_failure_by_type():
    checks = {"embedder": "loading", "reranker": "loading"}
    await _warm_up(MissingExtraEmbedder(), FakeReranker(), checks)
    assert checks == {"embedder": "RuntimeError", "reranker": "ok"}


def test_lifespan_wires_model_checks_for_ready(settings):
    """The startup lifespan creates the warm-up state that /ready reads."""
    app.dependency_overrides[get_settings] = lambda: settings
    try:
        with TestClient(app) as c:
            assert set(c.app.state.model_checks) == {"embedder", "reranker"}
    finally:
        app.dependency_overrides.clear()
