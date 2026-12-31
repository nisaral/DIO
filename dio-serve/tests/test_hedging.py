"""A slow backend is raced by a duplicate on another one; the loser is cancelled and its slot freed."""
import asyncio
import time

import httpx
import pytest

from dio.backends import Backend
from dio.gateway import DIOGateway

OK = {"id": "x", "object": "chat.completion", "model": "m",
      "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
      "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}}
BODY = {"model": "m", "messages": [{"role": "user", "content": "hello"}]}


def make(delays, hedge_after_ms=50.0, statuses=None):
    calls = []

    async def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        calls.append(host)
        await asyncio.sleep(delays[host])
        st = (statuses or {}).get(host, 200)
        return httpx.Response(st, json=OK if st == 200 else {"error": {"message": "bad"}})

    gw = DIOGateway(backends=[Backend(id=h.split(".")[0], base_url=f"http://{h}", tier="small") for h in delays],
                    admission_off=True, hedge_after_ms=hedge_after_ms, max_retries=0)
    gw._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return gw, httpx.AsyncClient(transport=httpx.ASGITransport(app=gw.app), base_url="http://t", timeout=10), calls


@pytest.mark.asyncio
async def test_slow_first_backend_is_beaten_by_the_hedge():
    gw, client, _calls = make({"a.test": 1.5, "b.test": 0.01})
    t0 = time.perf_counter()
    r = await client.post("/v1/chat/completions", json=BODY)
    elapsed = time.perf_counter() - t0
    assert r.status_code == 200
    assert elapsed < 1.0, elapsed
    adm = gw.scheduler.metrics()["admission"]
    assert adm["hedges"] == 1 and adm["hedge_wins"] == 1
    assert all(p.pending == 0 for p in gw.scheduler.predictors.values())   # the loser's slot was freed
    assert "dio_hedges_total 1" in (await client.get("/metrics")).text


@pytest.mark.asyncio
async def test_fast_backend_never_triggers_a_hedge():
    gw, client, calls = make({"a.test": 0.0, "b.test": 0.0}, hedge_after_ms=500)
    for _ in range(5):
        assert (await client.post("/v1/chat/completions", json=BODY)).status_code == 200
    assert gw.scheduler.metrics()["admission"]["hedges"] == 0 and len(calls) == 5


@pytest.mark.asyncio
async def test_off_by_default():
    _gw, client, calls = make({"a.test": 0.2, "b.test": 0.2}, hedge_after_ms=0)
    assert (await client.post("/v1/chat/completions", json=BODY)).status_code == 200
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_failed_hedge_does_not_replace_a_good_original():
    gw, client, _calls = make({"a.test": 0.4, "b.test": 0.01}, statuses={"b.test": 503})
    r = await client.post("/v1/chat/completions", json=BODY)
    assert r.status_code == 200
    assert gw.scheduler.metrics()["admission"]["hedge_wins"] == 0
