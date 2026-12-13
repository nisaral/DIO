"""/v1/embeddings passthrough and the Prometheus /metrics endpoint."""

from __future__ import annotations

import json

import httpx
import pytest

from dio.backends import Backend
from dio.gateway import DIOGateway


def _gateway(handler, **options):
    gw = DIOGateway(
        backends=[
            Backend(id="a", base_url="http://a.test"),
            Backend(id="b", base_url="http://b.test", model="embed-model"),
        ],
        **options,
    )
    upstream = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    gw._http = lambda: upstream
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=gw.app), base_url="http://dio.test")
    return gw, client


def _ok(request: httpx.Request) -> httpx.Response:
    sent = json.loads(request.content)
    return httpx.Response(200, json={"data": [{"embedding": [0.1]}], "model": sent.get("model")})


@pytest.mark.asyncio
async def test_embeddings_are_forwarded_and_spread_without_training_the_router():
    gw, client = _gateway(_ok)
    async with client:
        replies = [await client.post("/v1/embeddings", json={"input": "hi"}) for _ in range(4)]
    assert [r.status_code for r in replies] == [200] * 4
    assert sorted(r.headers["x-dio-backend"] for r in replies) == ["a", "a", "b", "b"]
    assert {r.json()["model"] for r in replies} == {None, "embed-model"}
    assert all(p.update_count == 0 for p in gw.scheduler.predictors.values())


@pytest.mark.asyncio
async def test_embeddings_move_on_when_an_engine_is_down():
    def handler(request):
        if request.url.host == "a.test":
            raise httpx.ConnectError("refused", request=request)
        return _ok(request)

    _, client = _gateway(handler)
    async with client:
        r = await client.post("/v1/embeddings", json={"input": "hi"})
    assert (r.status_code, r.headers["x-dio-backend"]) == (200, "b")


@pytest.mark.asyncio
async def test_embeddings_need_input():
    _, client = _gateway(_ok)
    async with client:
        r = await client.post("/v1/embeddings", json={})
    assert r.status_code == 400


@pytest.mark.asyncio
async def test_metrics_are_prometheus_text_and_need_the_key_when_one_is_set():
    _, client = _gateway(_ok)
    async with client:
        r = await client.get("/metrics")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain")
    assert 'dio_backend_healthy{backend="a"} 1' in r.text
    assert "dio_requests_completed_total 0" in r.text

    _, keyed = _gateway(_ok, api_key="secret")
    async with keyed:
        assert (await keyed.get("/metrics")).status_code == 401
        ok = await keyed.get("/metrics", headers={"Authorization": "Bearer secret"})
    assert ok.status_code == 200
