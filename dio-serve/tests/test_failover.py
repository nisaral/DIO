"""A failed backend is retried on another one; DIO's own rejections and good responses are not."""
import httpx
import pytest

from dio.backends import Backend
from dio.gateway import DIOGateway

OK = {"id": "x", "object": "chat.completion", "model": "m",
      "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
      "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}}
BODY = {"model": "m", "messages": [{"role": "user", "content": "hello"}]}


def make(statuses, retries=1):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        calls.append(host)
        st = statuses[host]
        if st == "boom":
            raise httpx.ConnectError("refused")
        if request.url.path.endswith("/chat/completions") and st == 200:
            if request.read() and b'"stream":true' in request.read().replace(b" ", b""):
                return httpx.Response(200, content=b'data: {"choices":[]}\n\ndata: [DONE]\n\n',
                                      headers={"content-type": "text/event-stream"})
            return httpx.Response(200, json=OK)
        return httpx.Response(st if isinstance(st, int) else 500, json={"error": {"message": "bad"}})

    gw = DIOGateway(backends=[Backend(id=h.split(".")[0], base_url=f"http://{h}", tier="small") for h in statuses],
                    admission_off=True, max_retries=retries, sse_keepalive_s=0)
    gw._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=gw.app), base_url="http://t", timeout=10)
    return gw, client, calls


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [503, 502, 504, 429, "boom"])
async def test_failed_backend_is_retried_on_the_other(bad):
    _gw, client, _calls = make({"a.test": bad, "b.test": 200})
    for _ in range(3):
        r = await client.post("/v1/chat/completions", json=BODY)
        assert r.status_code == 200, r.text
        assert r.headers["x-dio-backend"] == "b"


@pytest.mark.asyncio
async def test_no_retry_when_disabled_or_response_is_good():
    _gw, client, calls = make({"a.test": 503, "b.test": 503}, retries=0)
    r = await client.post("/v1/chat/completions", json=BODY)
    assert r.status_code == 503 and len(calls) == 1
    _gw, client, calls = make({"a.test": 200, "b.test": 200})
    assert (await client.post("/v1/chat/completions", json=BODY)).status_code == 200
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_all_backends_failing_returns_the_failure_after_one_try_each():
    _gw, client, calls = make({"a.test": 503, "b.test": 503}, retries=3)
    r = await client.post("/v1/chat/completions", json=BODY)
    assert r.status_code == 503
    assert sorted(calls) == ["a.test", "b.test"]


@pytest.mark.asyncio
async def test_client_errors_are_not_retried():
    _gw, client, calls = make({"a.test": 400, "b.test": 200})
    for _ in range(4):
        n = len(calls)
        r = await client.post("/v1/chat/completions", json=BODY)
        assert len(calls) == n + 1  # exactly one backend tried
        assert r.status_code == (400 if calls[-1] == "a.test" else 200)


@pytest.mark.asyncio
async def test_stream_that_fails_to_open_is_retried():
    _gw, client, _calls = make({"a.test": 503, "b.test": 200})
    r = await client.post("/v1/chat/completions", json={**BODY, "stream": True})
    assert r.status_code == 200 and "[DONE]" in r.text


@pytest.mark.asyncio
async def test_failovers_and_goodput_are_exported():
    gw, client, _calls = make({"a.test": 503, "b.test": 200})
    for _ in range(6):
        assert (await client.post("/v1/chat/completions", json=BODY)).status_code == 200
    text = (await client.get("/metrics")).text
    assert "dio_goodput_ratio" in text and "dio_requests_under_slo_total" in text
    assert "dio_failovers_total" in text
    assert gw.scheduler.metrics()["admission"]["failovers"] >= 0
