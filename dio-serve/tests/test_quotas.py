"""Client keys, rate limits and priority shedding."""
import httpx
import pytest

from dio.backends import Backend
from dio.gateway import DIOGateway
from dio.quotas import QuotaManager, parse_clients

OK = {"id": "x", "object": "chat.completion", "model": "m",
      "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
      "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}}
BODY = {"model": "m", "messages": [{"role": "user", "content": "hello"}]}


def mgr(max_inflight=0):
    return QuotaManager(parse_clients([
        {"name": "ui", "key": "k-ui", "priority": "high"},
        {"name": "app", "key": "k-app", "priority": "normal", "requests_per_minute": 2},
        {"name": "batch", "key": "k-batch", "priority": "low", "max_concurrent": 1},
    ]), max_inflight)


def test_bad_client_config_is_rejected():
    for bad in ([{"name": "a"}], [{"key": "k", "priority": "vip"}],
                [{"name": "a", "key": "1"}, {"name": "a", "key": "2"}]):
        with pytest.raises(ValueError):
            parse_clients(bad)


def test_identify_is_exact():
    m = mgr()
    assert m.identify("k-ui").name == "ui"
    assert m.identify("k-u") is None and m.identify("") is None and m.identify(None) is None


def test_rate_limit_window_and_concurrency():
    m = mgr()
    app, batch = m.identify("k-app"), m.identify("k-batch")
    assert m.acquire(app, now=0)[0] and m.acquire(app, now=1)[0]
    ok, status, _msg, retry = m.acquire(app, now=2)
    assert not ok and status == 429 and 1 <= retry <= 60
    assert m.acquire(app, now=61)[0]                       # the window moved on
    assert m.acquire(batch)[0]
    assert m.acquire(batch)[1] == 429                      # second concurrent request
    m.release(batch)
    assert m.acquire(batch)[0]


def test_low_priority_is_shed_first_when_the_gateway_fills():
    m = mgr(max_inflight=10)
    ui, batch = m.identify("k-ui"), m.identify("k-batch")
    batch.max_concurrent = 0
    for _ in range(5):
        assert m.acquire(batch)[0]
    assert m.acquire(batch)[1] == 503                      # low priority stops at 50%
    for _ in range(5):
        assert m.acquire(ui)[0]                            # high priority still gets in
    assert m.acquire(ui)[1] == 503                         # until the gateway is full
    assert "k-ui" not in str(m.snapshot())


def gateway():
    gw = DIOGateway(backends=[Backend(id="a", base_url="http://a.test", tier="small")], admission_off=True,
                    clients=[{"name": "app", "key": "k-app", "requests_per_minute": 2}], sse_keepalive_s=0)

    def handler(request):
        if b'"stream":true' in request.read().replace(b" ", b""):
            return httpx.Response(200, content=b"data: [DONE]\n\n", headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json=OK)

    gw._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return gw, httpx.AsyncClient(transport=httpx.ASGITransport(app=gw.app), base_url="http://t", timeout=10)


@pytest.mark.asyncio
async def test_gateway_requires_a_client_key_and_limits_it():
    gw, client = gateway()
    assert (await client.post("/v1/chat/completions", json=BODY)).status_code == 401
    bad = await client.post("/v1/chat/completions", json=BODY, headers={"Authorization": "Bearer nope"})
    assert bad.status_code == 401
    auth = {"Authorization": "Bearer k-app"}
    assert (await client.post("/v1/chat/completions", json=BODY, headers=auth)).status_code == 200
    streamed = await client.post("/v1/chat/completions", json={**BODY, "stream": True}, headers=auth)
    assert streamed.status_code == 200 and "[DONE]" in streamed.text
    limited = await client.post("/v1/chat/completions", json=BODY, headers=auth)
    assert limited.status_code == 429 and int(limited.headers["retry-after"]) >= 1
    assert limited.json()["error"]["type"] == "rate_limit_error"
    snap = gw.quotas.snapshot()
    assert snap["in_flight"] == 0                          # slots are released, streams included
    assert snap["clients"][0]["served"] == 2 and snap["clients"][0]["rate_limited"] == 1


@pytest.mark.asyncio
async def test_no_clients_means_nothing_changes():
    gw = DIOGateway(backends=[Backend(id="a", base_url="http://a.test", tier="small")], admission_off=True)
    gw._client = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=OK)))
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=gw.app), base_url="http://t", timeout=10)
    assert (await client.post("/v1/chat/completions", json=BODY)).status_code == 200
